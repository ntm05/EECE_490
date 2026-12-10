"""Minimal client for the local Ollama server (http://127.0.0.1:11434 only).

Ollama runs the GGUF model with llama.cpp on the GPU (CUDA on NVIDIA, ROCm on AMD,
Metal on Apple). Nothing here talks to the internet.
"""
from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request
from typing import Dict, Iterator, List, Optional, Sequence

from .settings import OLLAMA_HOST

KEEP_ALIVE = "60m"      # keep weights in VRAM between questions -> no reload delay


class OllamaError(RuntimeError):
    pass


def _request(path: str, body: Optional[dict] = None, timeout: float = 600, method: str | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(OLLAMA_HOST + path, data=data, method=method or ("POST" if data else "GET"),
                                 headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        raise OllamaError(f"Ollama {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaError("Ollama is not running at " + OLLAMA_HOST +
                          ". Start it with START.bat (or run 'ollama serve').") from exc


def get_json(path: str, body: Optional[dict] = None, timeout: float = 30) -> dict:
    with _request(path, body, timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def version() -> str:
    return get_json("/api/version", timeout=5).get("version", "?")


def installed_models() -> List[str]:
    return [m["name"] for m in get_json("/api/tags", timeout=10).get("models", [])]


def is_installed(model: str, names: Sequence[str] | None = None) -> bool:
    names = names if names is not None else installed_models()
    return model in names or f"{model}:latest" in names


_CAPS: Dict[str, List[str]] = {}


def capabilities(model: str) -> List[str]:
    if model not in _CAPS:
        try:
            info = get_json("/api/show", {"model": model}, timeout=20)
            caps = info.get("capabilities") or []
            if not caps:  # older Ollama: guess from the projector
                caps = ["completion"] + (["vision"] if info.get("projector_info") else [])
            _CAPS[model] = caps
        except OllamaError:
            _CAPS[model] = []
    return _CAPS[model]


def running() -> List[dict]:
    """Loaded models with GPU residency (size_vram / size = fraction on the GPU)."""
    rows = []
    for m in get_json("/api/ps", timeout=5).get("models", []):
        size, vram = m.get("size", 0) or 0, m.get("size_vram", 0) or 0
        rows.append({"name": m.get("name"), "size_gb": round(size / 1e9, 2), "vram_gb": round(vram / 1e9, 2),
                     "gpu_percent": round(100 * vram / size) if size else 0,
                     "context": m.get("context_length")})
    return rows


def pull(model: str) -> Iterator[dict]:
    with _request("/api/pull", {"model": model, "stream": True}, timeout=24 * 3600) as response:
        for line in response:
            if line.strip():
                yield json.loads(line)


def image_b64(data: bytes, max_side: int = 1600) -> str:
    """Downscale large photos (faster vision encoding) and return base64 JPEG/PNG."""
    try:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side))
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=90)
            data = out.getvalue()
    except Exception:
        pass
    return base64.b64encode(data).decode("ascii")


class _ThinkFilter:
    """Removes <think>...</think> blocks from a token stream (older chat templates)."""

    def __init__(self):
        self.buffer, self.inside = "", False

    def feed(self, text: str) -> str:
        self.buffer += text
        out = []
        while self.buffer:
            if self.inside:
                end = self.buffer.find("</think>")
                if end < 0:
                    self.buffer = self.buffer[-8:]
                    return "".join(out)
                self.buffer, self.inside = self.buffer[end + 8:], False
            else:
                start = self.buffer.find("<think>")
                if start < 0:
                    keep = 7 if "<" in self.buffer[-7:] else 0
                    out.append(self.buffer[:len(self.buffer) - keep])
                    self.buffer = self.buffer[len(self.buffer) - keep:]
                    return "".join(out)
                out.append(self.buffer[:start])
                self.buffer, self.inside = self.buffer[start + 7:], True
        return "".join(out)

    def flush(self) -> str:
        rest, self.buffer = ("" if self.inside else self.buffer), ""
        return rest


_NO_THINK_SUPPORT: set = set()
GPU_LAYERS = 0          # >0: ask Ollama to put this many layers on the GPU (99 = all); 0 = Ollama decides
_GPU_FORCE_FAILED: set = set()
MODEL_LAYERS: dict = {}  # model -> GPU layer count found by probe_gpu_layers() (for models bigger than the GPU)


def chat_stream(model: str, messages: List[dict], *, num_ctx: int = 8192, temperature: float = 0.3,
                max_tokens: int = 2048, think: bool = False, fmt: Optional[str] = None,
                stats: Optional[dict] = None, gpu_layers: Optional[int] = None) -> Iterator[str]:
    """Yield answer text as it is generated. Thinking is off by default (much faster).
    gpu_layers: None = use GPU_LAYERS; 0 = run this model on the CPU (keeps the small GPU free)."""
    body = {"model": model, "messages": messages, "stream": True, "keep_alive": KEEP_ALIVE,
            "options": {"num_ctx": num_ctx, "temperature": temperature, "num_predict": max_tokens,
                        "top_p": 0.9, "repeat_penalty": 1.05}}
    if fmt:
        body["format"] = fmt
    if model not in _NO_THINK_SUPPORT:
        body["think"] = bool(think)
    if gpu_layers is None and model in MODEL_LAYERS:
        gpu_layers = MODEL_LAYERS[model]
    if gpu_layers is not None:
        body["options"]["num_gpu"] = int(gpu_layers)
    elif GPU_LAYERS and model not in _GPU_FORCE_FAILED and not any(m.get("images") for m in messages):
        body["options"]["num_gpu"] = GPU_LAYERS
    for _attempt in range(3):
        try:
            response = _request("/api/chat", body, timeout=900)
            break
        except OllamaError as exc:
            text = str(exc).lower()
            if "think" in text and "think" in body:
                _NO_THINK_SUPPORT.add(model)
                body.pop("think")
            elif body["options"].get("num_gpu"):        # did not fit in VRAM -> let Ollama split it
                _GPU_FORCE_FAILED.add(model)
                body["options"].pop("num_gpu")
            else:
                raise
    else:
        raise OllamaError("Ollama could not answer this request.")
    filt = _ThinkFilter()
    with response:
        for line in response:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("error"):
                raise OllamaError(event["error"])
            piece = event.get("message", {}).get("content", "")
            if piece:
                piece = filt.feed(piece)
                if piece:
                    yield piece
            if event.get("done"):
                if stats is not None:
                    for key in ("eval_count", "eval_duration", "prompt_eval_count", "prompt_eval_duration",
                                "load_duration", "total_duration"):
                        stats[key] = event.get(key)
                    if event.get("eval_duration"):
                        stats["tokens_per_s"] = round(event["eval_count"] * 1e9 / event["eval_duration"], 1)
                break
    tail = filt.flush()
    if tail:
        yield tail


def chat(model: str, messages: List[dict], **kwargs) -> str:
    return "".join(chat_stream(model, messages, **kwargs)).strip()


def chat_json(model: str, messages: List[dict], **kwargs) -> dict:
    text = chat(model, messages, fmt="json", temperature=0, **kwargs)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0) if match else text)
    except (ValueError, AttributeError):
        return {}


EMBED_ON_CPU = False   # set from config: keeps a small GPU free for the chat model


def embed(model: str, texts: Sequence[str], batch: int = 16, progress=None) -> List[List[float]]:
    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch):
        part = [t[:4000] for t in texts[i:i + batch]]
        # small fixed context: passages are ~250 words; the default 32k context wastes GBs and pushes
        # the model off a 2 GB GPU
        bulk = len(texts) > 4
        body = {"model": model, "input": part, "truncate": True,
                # after bulk indexing, free the GPU within seconds so the chat model gets all of it
                "keep_alive": "15s" if bulk else KEEP_ALIVE,
                "options": {"num_ctx": 2048}}
        if EMBED_ON_CPU and not bulk:
            # single search queries run on the CPU so the chat model keeps the small GPU;
            # bulk indexing (hundreds of passages) uses the GPU, much faster
            body["options"]["num_gpu"] = 0
        result = get_json("/api/embed", body, timeout=600)
        vectors.extend(result["embeddings"])
        if progress:
            progress(min(i + batch, len(texts)), len(texts))
    return vectors


def unload_others(keep: str) -> None:
    """Free VRAM held by any other model (e.g. the embedding model after indexing)."""
    try:
        for m in get_json("/api/ps", timeout=5).get("models", []):
            name = m.get("name") or m.get("model")
            if name and name != keep and m.get("size_vram"):
                get_json("/api/generate", {"model": name, "keep_alive": 0}, timeout=60)
    except OllamaError:
        pass


def probe_gpu_layers(model: str, num_ctx: int, candidates=(99, 28, 24, 20, 16, 12, 8),
                     progress=None) -> Optional[int]:
    """Find the GPU layer count that gives the fastest generation for a model larger than VRAM.
    Ollama's automatic split is very conservative on small GPUs (it left 89% of Qwen3.5-4B on the CPU of a
    2 GB MX450). Too many layers is also bad: Windows may spill VRAM into system RAM, or loading fails.
    So each candidate is loaded and timed on a short generation; the fastest one wins."""
    best, best_tps = None, 0.0
    for layers in candidates:
        try:
            get_json("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)   # unload first
            out = get_json("/api/generate", {"model": model, "prompt": "Count from 1 to 30:", "stream": False,
                                             "keep_alive": KEEP_ALIVE, "think": False,
                                             "options": {"num_ctx": num_ctx, "num_gpu": layers,
                                                         "num_predict": 24, "temperature": 0}}, timeout=600)
            tps = out.get("eval_count", 0) * 1e9 / max(out.get("eval_duration", 1), 1)
        except OllamaError:
            tps = 0.0
        if progress:
            progress(f"{model}: {layers} GPU layers -> {tps:.1f} tokens/s")
        if tps > best_tps * 1.03:
            best, best_tps = layers, tps
        elif best is not None and tps < best_tps * 0.8:
            break                       # past the peak: fewer layers only gets slower
    if best is not None:
        MODEL_LAYERS[model] = best
        get_json("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        warm(model, num_ctx)
    return best


def warm(model: str, num_ctx: int) -> None:
    """Load weights into VRAM ahead of the first question (same options as chat, so no reload)."""
    options = {"num_ctx": num_ctx}
    if model in MODEL_LAYERS:
        options["num_gpu"] = MODEL_LAYERS[model]
    elif GPU_LAYERS and model not in _GPU_FORCE_FAILED:
        options["num_gpu"] = GPU_LAYERS
    try:
        get_json("/api/generate", {"model": model, "prompt": "", "keep_alive": KEEP_ALIVE, "options": options},
                 timeout=600)
    except OllamaError:
        if "num_gpu" not in options:
            raise
        _GPU_FORCE_FAILED.add(model)
        get_json("/api/generate", {"model": model, "prompt": "", "keep_alive": KEEP_ALIVE,
                                   "options": {"num_ctx": num_ctx}}, timeout=600)
