"""Detect this PC's GPU/VRAM and RAM, and recommend the largest Qwen model that fits.

Rule of thumb (Q4_K_M GGUF, as served by Ollama):
    weights_GB ~= parameters_B x 0.6          (about 4.8 bits per weight)
    KV_cache_GB ~= 2 x layers x kv_heads x head_dim x num_ctx x bytes_per_value / 1e9
    runtime_GB ~= weights_GB + KV_cache_GB + ~0.5 GB compute buffers
A model is only fully GPU-resident when runtime_GB < VRAM. If it does not fit, Ollama
splits layers between GPU and CPU and generation slows 3-10x, so each tier picks
the best model that still fits completely.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import List

# Profiles, largest first. A profile is used when the GPU has at least `min_vram` GB.
# chat   = model that answers questions (fast, non-thinking instruct variants preferred)
# vision = model used for OCR / handwriting / photos ("" = chat model already sees images)
# Runtime estimates assume Q4_K_M weights, flash attention and a q8_0 KV cache.
PROFILES = [
    # Bigger tiers (qwen3.5:9b at 10 GB+, qwen3:30b-a3b at 21 GB+) are available through
    # "SETUP.bat -ChatModel qwen3.5:9b" or BENCHMARK.bat; the default keeps one 3.4 GB download.
    {"min_vram": 10.0, "chat": "qwen3.5:4b", "vision": "", "num_ctx": 16384, "runtime_gb": 4.8,
     "why": "Qwen3.5-4B answers and reads images in one 3.4 GB model; with this much VRAM it also gets a "
            "16k-token context. Qwen3.5-9B also fits here: install it with SETUP.bat -ChatModel qwen3.5:9b."},
    {"min_vram": 3.5, "chat": "qwen3.5:4b", "vision": "", "num_ctx": 8192, "runtime_gb": 4.3,
     "why": "Qwen3.5-4B answers and reads images/handwriting in one 3.4 GB model, so a single download covers "
            "everything and it stays fully on the GPU. (Qwen3-4B-Instruct-2507 is the faster text-only alternative: "
            "compare them with BENCHMARK.bat.)"},
    {"min_vram": 1.5, "chat": "qwen3.5:4b", "vision": "", "num_ctx": 4096, "runtime_gb": 3.2,
     "embed_device": "cpu", "gpu_layers": 0,
     "why": "Qwen3.5-4B does not fit entirely in a 2 GB GPU, so Ollama splits it: about half the layers on "
            "the GPU and the rest on the CPU. That is ~3x slower than Qwen3-1.7B (which fits 100%), but the "
            "1.7B model picked wrong table rows and wrote broken Arabic. Correct answers matter more than "
            "speed, and the same model also reads images and handwriting. Search embeddings run on the CPU."},
]
CPU_PROFILE = {"chat": "qwen3.5:4b", "vision": "", "num_ctx": 4096,
               "why": "No usable dedicated GPU was detected, so the model runs on the CPU. Qwen3.5-4B "
                      "answers and reads images in one model; an NVIDIA GPU with 6 GB+ is recommended."}
# Models the benchmark compares against the default on each tier (Qwen3 vs Qwen3.5)
BENCHMARK_CANDIDATES = ["qwen3:4b-instruct-2507-q4_K_M", "qwen3.5:4b", "qwen3:8b", "qwen3.5:9b",
                        "qwen3:30b-a3b-instruct-2507-q4_K_M", "qwen3.5:27b", "qwen3.5:2b", "qwen3:1.7b"]
MODEL_SIZE_GB = {"qwen3:4b-instruct-2507-q4_K_M": 2.5, "qwen3.5:4b": 3.4, "qwen3:8b": 5.2, "qwen3.5:9b": 6.6,
                 "qwen3:30b-a3b-instruct-2507-q4_K_M": 19.0, "qwen3.5:27b": 17.0, "qwen3.5:2b": 2.7,
                 "qwen3:1.7b": 1.4, "qwen3.5:0.8b": 1.2, "qwen3-embedding:0.6b": 0.64, "qwen3-vl:4b": 3.3,
                 "qwen3-vl:2b": 1.9}
# Used only if the installed Ollama is too old for qwen3.5 (images then go to Qwen3-VL)
VISION_FALLBACK = {"qwen3.5:9b": "qwen3-vl:8b", "qwen3.5:4b": "qwen3-vl:4b", "qwen3.5:2b": "qwen3-vl:2b"}
EMBED_MODEL = "qwen3-embedding:0.6b"
EMBED_VRAM_GB = 0.9


@dataclass
class GPU:
    name: str
    vendor: str
    vram_gb: float
    free_gb: float | None = None


@dataclass
class Hardware:
    os: str
    cpu: str
    ram_gb: float
    gpus: List[GPU] = field(default_factory=list)

    @property
    def best_gpu(self) -> GPU | None:
        usable = [g for g in self.gpus if g.vendor in ("nvidia", "amd", "apple", "intel") and g.vram_gb >= 1.5]
        return max(usable, key=lambda g: g.vram_gb, default=None)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["best_gpu"] = asdict(self.best_gpu) if self.best_gpu else None
        return data


def _run(cmd: list[str], timeout: int = 15) -> str:
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              creationflags=flags).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _ram_gb() -> float:
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return round(status.ullTotalPhys / 1024 ** 3, 1)
        if platform.system() == "Darwin":
            return round(int(_run(["sysctl", "-n", "hw.memsize"]).strip() or 0) / 1024 ** 3, 1)
        with open("/proc/meminfo") as handle:
            kb = int(re.search(r"MemTotal:\s+(\d+)", handle.read()).group(1))
        return round(kb / 1024 ** 2, 1)
    except Exception:
        return 0.0


def _nvidia() -> List[GPU]:
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        candidate = r"C:\Windows\System32\nvidia-smi.exe"
        exe = candidate if os.path.exists(candidate) else None
    if not exe:
        return []
    out = _run([exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[1].replace(".", "").isdigit():
            gpus.append(GPU(parts[0], "nvidia", round(float(parts[1]) / 1024, 1),
                            round(float(parts[2]) / 1024, 1) if parts[2].replace(".", "").isdigit() else None))
    return gpus


def _windows_registry_gpus() -> List[GPU]:
    """Accurate VRAM for AMD/Intel/NVIDIA on Windows (WMI AdapterRAM caps at 4 GB)."""
    gpus: List[GPU] = []
    try:
        import winreg
        base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            for i in range(32):
                try:
                    with winreg.OpenKey(root, f"{i:04d}") as key:
                        try:
                            name = winreg.QueryValueEx(key, "DriverDesc")[0]
                        except OSError:
                            continue
                        vram = 0
                        for value in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                raw = winreg.QueryValueEx(key, value)[0]
                                vram = int.from_bytes(raw, "little") if isinstance(raw, bytes) else int(raw)
                                if vram:
                                    break
                            except OSError:
                                pass
                        lower = name.lower()
                        vendor = ("nvidia" if "nvidia" in lower or "geforce" in lower or "rtx" in lower else
                                  "amd" if "amd" in lower or "radeon" in lower else
                                  "intel" if "intel" in lower else "other")
                        gpus.append(GPU(name, vendor, round(vram / 1024 ** 3, 1)))
                except OSError:
                    continue
    except ImportError:
        pass
    return gpus


def detect() -> Hardware:
    system = platform.system()
    hw = Hardware(os=f"{system} {platform.release()}", cpu=platform.processor() or platform.machine(),
                  ram_gb=_ram_gb())
    hw.gpus = _nvidia()
    if system == "Windows":
        seen = {g.name for g in hw.gpus}
        hw.gpus += [g for g in _windows_registry_gpus() if g.name not in seen and g.vendor != "other"]
    elif system == "Darwin" and platform.machine() == "arm64":
        # Apple Silicon: Metal can use ~70 % of unified memory
        hw.gpus.append(GPU("Apple Silicon (unified memory)", "apple", round(hw.ram_gb * 0.7, 1)))
    elif system == "Linux" and not hw.gpus:
        out = _run(["rocm-smi", "--showmeminfo", "vram", "--json"])
        if out.strip().startswith("{"):
            for card, info in json.loads(out).items():
                total = next((v for k, v in info.items() if "Total" in k and "Used" not in k), 0)
                hw.gpus.append(GPU(card, "amd", round(int(total) / 1024 ** 3, 1)))
    return hw


def recommend(hw: Hardware) -> dict:
    gpu = hw.best_gpu
    # Intel integrated GPUs share system RAM; Ollama treats them as CPU unless Vulkan is enabled.
    on_gpu = gpu is not None and not (gpu.vendor == "intel" and "arc" not in gpu.name.lower())
    vram = gpu.vram_gb if (gpu and on_gpu) else 0.0
    profile = next((p for p in PROFILES if on_gpu and vram >= p["min_vram"]), None)
    gpu_profile = profile is not None
    if profile:
        why = (f"{profile['why']} It needs about {profile['runtime_gb']:.1f} GB and the {gpu.name} has "
               f"{vram:.1f} GB, leaving room for the embedding model and the context window.")
    else:
        profile = dict(CPU_PROFILE)
        if hw.ram_gb < 12:
            profile["chat"] = "qwen3.5:2b"
        why = profile["why"]
    return {"chat_model": profile["chat"], "vision_model": profile["vision"], "embed_model": EMBED_MODEL,
            "embed_device": profile.get("embed_device", "cpu" if vram < 6 else "gpu"),
            "gpu_layers": profile.get("gpu_layers", 0),
            "num_ctx": profile["num_ctx"],
            "whisper_model": "base", "whisper_device": "auto",
            "reason": why, "gpu": gpu.name if gpu else None, "gpu_vendor": gpu.vendor if gpu else None,
            "vram_gb": vram, "ram_gb": hw.ram_gb, "runs_on": "GPU" if gpu_profile else "CPU",
            "benchmark_candidates": [m for m in BENCHMARK_CANDIDATES
                                     if MODEL_SIZE_GB.get(m, 99) * 1.25 + 0.8 <= max(vram, 4.5 if not on_gpu else 0)]}


if __name__ == "__main__":
    detected = detect()
    print(json.dumps({"hardware": detected.to_dict(), "recommendation": recommend(detected)}, indent=2))
