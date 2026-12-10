"""Repair step: make sure the search (embedding) model and the Whisper speech model are installed,
then rebuild the search index. Safe to run any time:   FINISH_SETUP.bat"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from securecorp import ollama_client as llm  # noqa: E402
from securecorp.settings import MODELS_DIR, load_models, save_models  # noqa: E402


def main() -> int:
    cfg = load_models()
    names = llm.installed_models()
    print("Installed Ollama models:", ", ".join(names) or "none")
    if not llm.is_installed(cfg["embed_model"], names):
        for candidate in (cfg["embed_model"], "qwen3-embedding:0.6b", "nomic-embed-text", "bge-m3"):
            print(f"Downloading search model {candidate} ...")
            try:
                for event in llm.pull(candidate):
                    if event.get("error"):
                        raise llm.OllamaError(event["error"])
                if llm.is_installed(candidate):
                    cfg["embed_model"] = candidate
                    print("  ok")
                    break
            except llm.OllamaError as exc:
                print("  failed:", exc)
    size = cfg.get("whisper_model", "base")
    target = MODELS_DIR / f"whisper-{size}"
    if not (target / "model.bin").exists():
        print(f"Downloading Whisper {size} (speech recognition) ...")
        try:
            from faster_whisper import download_model
            download_model(size, output_dir=str(target))
            print("  ok")
        except Exception:
            traceback.print_exc()
    else:
        print(f"Whisper {size}: ok")
    save_models(cfg)
    print("Rebuilding the search index (embeddings) ...")
    from securecorp.crypto import Vault
    from securecorp.knowledge import KnowledgeBase
    from securecorp.settings import SECRETS_DIR
    kb = KnowledgeBase(Vault.from_file(SECRETS_DIR / "storage.key"), cfg["embed_model"], lambda: "")
    kb.load(progress=lambda m: print("  ", m, flush=True))
    print("Search mode:", kb.stats()["search"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
