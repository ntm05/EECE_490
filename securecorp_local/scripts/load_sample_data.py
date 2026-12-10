"""Load the demo company knowledge base (sample_data/, ~470 pages) into SecureCorp.

    python scripts/load_sample_data.py            # skips files already loaded
    python scripts/load_sample_data.py --folder D:\\CompanyDocs --clearance internal --department All
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from securecorp.assistant import Models  # noqa: E402
from securecorp.crypto import Vault  # noqa: E402
from securecorp.extract import SUPPORTED, ExtractionError  # noqa: E402
from securecorp.knowledge import KnowledgeBase  # noqa: E402
from securecorp.settings import SAMPLE_DIR, SECRETS_DIR, STORAGE_DIR, load_models  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=str(SAMPLE_DIR))
    parser.add_argument("--clearance", default="internal", help="used for files not listed in manifest.json")
    parser.add_argument("--department", default="All")
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    folder = Path(args.folder)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    models = Models(load_models())
    kb = KnowledgeBase(Vault.from_file(SECRETS_DIR / "storage.key"), models.embed, models.vision, STORAGE_DIR)
    print("Checking the search index (first run embeds every passage) ...", flush=True)
    kb.load(progress=lambda m: print("  ", m, flush=True))
    files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED
             and p.name not in ("manifest.json", "test_questions.json")]
    print(f"Loading {len(files)} files from {folder}")
    t0, failures = time.time(), 0
    for path in files:
        rule = manifest.get(path.name, {})
        clearance, department = rule.get("clearance", args.clearance), rule.get("department", args.department)
        start = time.time()
        try:
            meta = kb.ingest(path, path.name, clearance, department, "setup", ocr=not args.no_ocr,
                             progress=lambda m: print(f"   {m}", flush=True))
            tag = "already loaded" if meta.get("duplicate") else f"{meta['pages']} pages, {meta['words']:,} words"
            print(f" + {path.name:45} {clearance:12} {department:12} {tag}  ({time.time() - start:.1f}s)")
        except (ExtractionError, OSError, ValueError, RuntimeError) as exc:
            failures += 1
            print(f" ! {path.name}: {exc}")
    s = kb.stats()
    print(f"\nKnowledge base: {s['documents']} documents, {s['pages']:,} pages, {s['words']:,} words, "
          f"{s['passages']:,} passages, {s['tables']} tables, search mode: {s['search']} "
          f"({time.time() - t0:.0f}s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
