"""Paths and runtime configuration.

Model choices are written once by ``scripts/setup_models.py`` into
``config/models.json`` after measuring this PC's GPU. Environment variables
override the file (useful for comparing models).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("SECURECORP_ROOT", Path(__file__).resolve().parents[1]))
CONFIG_DIR = ROOT / "config"
SECRETS_DIR = ROOT / "secrets"
STORAGE_DIR = ROOT / "storage"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
SAMPLE_DIR = ROOT / "sample_data"

CLEARANCE_LEVELS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}
COMPANY = os.environ.get("SECURECORP_COMPANY", "Cedrus Analytics")

DEFAULT_MODELS = {
    "chat_model": "qwen3.5:4b",
    "vision_model": "",          # empty = use chat_model when it supports images
    "embed_model": "qwen3-embedding:0.6b",
    "num_ctx": 8192,
    "whisper_model": "small",
    "whisper_device": "auto",
    "embed_device": "gpu",       # "cpu" on GPUs with < 6 GB so the chat model keeps the whole GPU
}


def load_models() -> dict:
    data = dict(DEFAULT_MODELS)
    path = CONFIG_DIR / "models.json"
    if path.exists():
        try:
            data.update(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    env = {"chat_model": "SECURECORP_CHAT_MODEL", "vision_model": "SECURECORP_VISION_MODEL",
           "embed_model": "SECURECORP_EMBED_MODEL", "num_ctx": "SECURECORP_NUM_CTX",
           "whisper_model": "SECURECORP_WHISPER_MODEL", "whisper_device": "SECURECORP_WHISPER_DEVICE"}
    for key, var in env.items():
        if os.environ.get(var):
            data[key] = int(os.environ[var]) if key == "num_ctx" else os.environ[var]
    data["num_ctx"] = int(data.get("num_ctx") or 8192)
    from . import ollama_client
    ollama_client.EMBED_ON_CPU = str(data.get("embed_device", "gpu")).lower() == "cpu"
    ollama_client.GPU_LAYERS = int(data.get("gpu_layers") or 0)
    return data


def save_models(data: dict) -> Path:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / "models.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _ollama_host() -> str:
    from urllib.parse import urlparse
    raw = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip() or "127.0.0.1:11434"
    parsed = urlparse(raw if "://" in raw else "http://" + raw)
    host = parsed.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    return f"{parsed.scheme or 'http'}://{host}:{parsed.port or 11434}"


OLLAMA_HOST = _ollama_host()

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(200 * 1024 * 1024)))
