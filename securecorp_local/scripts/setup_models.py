"""Detect this PC's GPU, choose the Qwen models that fit, and download them (one time, online).

    python scripts/setup_models.py            # detect + pull recommended models + Whisper
    python scripts/setup_models.py --chat qwen3.5:9b   # force a specific chat model
After this step the app never needs the internet again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from securecorp import hardware, ollama_client as llm  # noqa: E402
from securecorp.settings import CONFIG_DIR, MODELS_DIR, save_models  # noqa: E402


def pull(model: str) -> bool:
    if llm.is_installed(model):
        print(f"   {model}: already installed")
        return True
    print(f"   downloading {model} (~{hardware.MODEL_SIZE_GB.get(model, '?')} GB) ...")
    last, shown = time.time(), ""
    try:
        for event in llm.pull(model):
            if event.get("error"):
                print("   error:", event["error"])
                return False
            total, done = event.get("total"), event.get("completed")
            line = event.get("status", "")
            if total and done:
                line = f"{line} {100 * done / total:5.1f}% of {total / 1e9:.2f} GB"
            if line != shown and time.time() - last > 1.5:
                print("     " + line, flush=True)
                shown, last = line, time.time()
        ok = llm.is_installed(model)
        print(f"   {model}: {'ready' if ok else 'FAILED'}")
        return ok
    except llm.OllamaError as exc:
        print("   error:", exc)
        return False


def whisper(size: str) -> None:
    target = MODELS_DIR / f"whisper-{size}"
    if (target / "model.bin").exists():
        print(f"   Whisper {size}: already downloaded")
        return
    try:
        from faster_whisper import download_model
        print(f"   downloading Whisper {size} for meeting transcription ...")
        download_model(size, output_dir=str(target))
        print(f"   Whisper {size}: ready")
    except Exception as exc:
        print(f"   Whisper download failed ({exc}). Meeting minutes will not work until this succeeds.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat")
    parser.add_argument("--vision")
    parser.add_argument("--skip-whisper", action="store_true")
    args = parser.parse_args()

    print("==> Detecting hardware")
    hw = hardware.detect()
    rec = hardware.recommend(hw)
    for g in hw.gpus:
        print(f"   GPU: {g.name} ({g.vendor}) {g.vram_gb} GB VRAM")
    if not hw.gpus:
        print("   GPU: none detected")
    print(f"   RAM: {hw.ram_gb} GB")
    if args.chat:
        rec["chat_model"] = args.chat
        rec["reason"] = f"{args.chat} was chosen manually."
    if args.vision is not None:
        rec["vision_model"] = args.vision
    print(f"   -> chat model:   {rec['chat_model']}")
    print(f"   -> vision model: {rec['vision_model'] or rec['chat_model'] + ' (built-in vision)'}")
    print(f"   -> embeddings:   {rec['embed_model']}")
    print(f"   -> runs on:      {rec['runs_on']}   context window: {rec['num_ctx']} tokens")
    print("   Why:", rec["reason"])

    try:
        print("==> Ollama", llm.version())
    except llm.OllamaError as exc:
        print("ERROR:", exc)
        return 1

    print("==> Downloading models (one time)")
    ok_chat = pull(rec["chat_model"])
    if not ok_chat and rec["chat_model"].startswith("qwen3.5"):
        fallback = rec["chat_model"].replace("qwen3.5:9b", "qwen3:8b").replace("qwen3.5:27b", "qwen3:30b-a3b-instruct-2507-q4_K_M")
        fallback = fallback if fallback != rec["chat_model"] else "qwen3:4b-instruct-2507-q4_K_M"
        print(f"   {rec['chat_model']} is not available on this Ollama version; using {fallback}")
        rec["chat_model"], ok_chat = fallback, pull(fallback)
        if not rec["vision_model"]:
            rec["vision_model"] = "qwen3-vl:8b" if "8b" in fallback else "qwen3-vl:4b"
    ok_embed = pull(rec["embed_model"])
    if not ok_embed:
        for alt in ("bge-m3", "nomic-embed-text"):
            if pull(alt):
                rec["embed_model"], ok_embed = alt, True
                break
    if not args.skip_whisper:
        whisper(rec["whisper_model"])
    # Image reading is downloaded last: the app answers questions without it, and an
    # interrupted download resumes where it stopped the next time setup runs.
    if rec["vision_model"]:
        if not pull(rec["vision_model"]):
            alt = hardware.VISION_FALLBACK.get(rec["vision_model"], "qwen3-vl:2b")
            print(f"   trying {alt} for image reading")
            rec["vision_model"] = alt if pull(alt) else ""

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIG_DIR / "hardware.json").write_text(json.dumps({"hardware": hw.to_dict(), "recommendation": rec}, indent=2),
                                             encoding="utf-8")
    save_models({k: rec[k] for k in ("chat_model", "vision_model", "embed_model", "embed_device", "gpu_layers",
                                     "num_ctx", "whisper_model", "whisper_device") if k in rec})
    print("==> Loading the chat model into GPU memory")
    try:
        llm.warm(rec["chat_model"], rec["num_ctx"])
        for row in llm.running():
            print(f"   {row['name']}: {row['gpu_percent']}% on GPU ({row['vram_gb']} of {row['size_gb']} GB)")
    except llm.OllamaError as exc:
        print("   warm-up failed:", exc)
    return 0 if ok_chat and ok_embed else 2


if __name__ == "__main__":
    sys.exit(main())
