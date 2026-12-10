"""Check everything SecureCorp needs and say exactly how to fix what is missing.

    DOCTOR.bat        (or: .venv\\Scripts\\python scripts\\doctor.py)
"""
from __future__ import annotations

import importlib
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROBLEMS = []


def ok(msg, fix=""):
    print(f"  [ OK ] {msg}")


def bad(msg, fix):
    print(f"  [FAIL] {msg}\n         fix: {fix}")
    PROBLEMS.append(msg)


def warn(msg, fix=""):
    print(f"  [WARN] {msg}" + (f"\n         tip: {fix}" if fix else ""))


def main() -> int:
    print("\nSecureCorp doctor\n=================")
    v = sys.version_info
    (ok if (3, 10) <= v[:2] <= (3, 13) else bad)(f"Python {v.major}.{v.minor}.{v.micro} at {sys.executable}",
                                                 "install Python 3.12 (SETUP.bat does this with winget)")
    missing = []
    for mod in ("fastapi", "uvicorn", "multipart", "numpy", "openpyxl", "docx", "pptx", "pypdfium2", "PIL",
                "cryptography", "faster_whisper"):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    (ok("Python packages installed") if not missing else
     bad("missing Python packages: " + ", ".join(missing), r".venv\Scripts\python -m pip install -r requirements.txt"))

    from securecorp import hardware, ollama_client as llm
    from securecorp.settings import CONFIG_DIR, MODELS_DIR, SECRETS_DIR, load_models
    for f in ("auth.key", "audit.key", "storage.key"):
        if not (SECRETS_DIR / f).exists():
            bad(f"secret {f} missing", r".venv\Scripts\python scripts\create_users.py")
    (ok("user accounts configured") if (CONFIG_DIR / "users.json").exists() else
     bad("no user accounts", r".venv\Scripts\python scripts\create_users.py"))

    hw = hardware.detect()
    gpu = hw.best_gpu
    if gpu:
        ok(f"GPU {gpu.name}: {gpu.vram_gb} GB VRAM ({gpu.vendor})")
        if gpu.vendor == "intel":
            warn("Intel GPUs are used by Ollama only through the experimental Vulkan backend",
                 "set OLLAMA_VULKAN=1 before starting Ollama, or use a PC with an NVIDIA/AMD GPU")
    else:
        warn("no dedicated GPU detected: models will run on the CPU (slower)",
             "on NVIDIA laptops install the latest GeForce/Studio driver so nvidia-smi works")
    cfg = load_models()
    try:
        ok(f"Ollama {llm.version()} is running")
    except llm.OllamaError as exc:
        bad(str(exc), "run START.bat, or install Ollama from https://ollama.com/download")
        return finish()
    names = llm.installed_models()
    for key in ("chat_model", "embed_model", "vision_model"):
        model = cfg.get(key)
        if not model:
            continue
        (ok(f"{key.replace('_', ' ')}: {model}") if llm.is_installed(model, names) else
         bad(f"{key.replace('_', ' ')} {model} is not downloaded", f"ollama pull {model}   (or run SETUP.bat again)"))
    if not cfg.get("vision_model") and "vision" not in llm.capabilities(cfg["chat_model"]):
        warn("the chat model cannot read images and no vision model is set", "ollama pull qwen3.5:4b")

    if llm.is_installed(cfg["chat_model"], names):
        print("  ...  speed test (loads the model into the GPU)")
        stats = {}
        t0 = time.time()
        try:
            first = None
            for piece in llm.chat_stream(cfg["chat_model"], [{"role": "user", "content":
                                         "Write three short sentences about data privacy."}],
                                         num_ctx=cfg["num_ctx"], max_tokens=120, stats=stats):
                first = first or time.time()
            rows = {r["name"]: r for r in llm.running()}
            row = rows.get(cfg["chat_model"]) or rows.get(cfg["chat_model"] + ":latest") or {}
            tps = stats.get("tokens_per_s") or 0
            msg = (f"{cfg['chat_model']}: {tps} tokens/s, first token after {first - t0:.1f}s, "
                   f"{row.get('gpu_percent', 0)}% of the model on the GPU ({row.get('vram_gb', 0)} GB VRAM)")
            if row.get("gpu_percent", 0) >= 90:
                ok(msg)
            elif gpu:
                warn(msg, "model does not fit fully in VRAM: close other GPU apps or choose a smaller model "
                          "(BENCHMARK.bat compares them)")
            else:
                warn(msg)
        except llm.OllamaError as exc:
            bad(f"generation failed: {exc}", "update Ollama (winget upgrade Ollama.Ollama) and re-run SETUP.bat")

    wdir = MODELS_DIR / f"whisper-{cfg.get('whisper_model', 'small')}"
    (ok(f"Whisper speech model at {wdir.name}") if (wdir / "model.bin").exists() else
     bad("Whisper speech model missing (meeting minutes, voice input)", r".venv\Scripts\python scripts\setup_models.py"))

    from securecorp.crypto import Vault
    from securecorp.knowledge import KnowledgeBase
    try:
        kb = KnowledgeBase(Vault.from_file(SECRETS_DIR / "storage.key", create=False), cfg["embed_model"], lambda: "")
        kb.load(progress=lambda m: None)
        s = kb.stats()
        (ok if s["documents"] else warn)(f"knowledge base: {s['documents']} documents, {s['pages']:,} pages, "
                                         f"{s['passages']:,} passages, search: {s['search']}",
                                         r".venv\Scripts\python scripts\load_sample_data.py")
    except Exception as exc:
        warn(f"knowledge base not readable yet ({exc})")

    with socket.socket() as sock:
        busy = sock.connect_ex(("127.0.0.1", 8000)) == 0
    (ok("SecureCorp server is running on http://127.0.0.1:8000") if busy else
     warn("SecureCorp server is not running", "start it with START.bat"))
    return finish()


def finish() -> int:
    print("\n" + ("All checks passed." if not PROBLEMS else f"{len(PROBLEMS)} problem(s) found - see the fixes above."))
    return 1 if PROBLEMS else 0


if __name__ == "__main__":
    sys.exit(main())
