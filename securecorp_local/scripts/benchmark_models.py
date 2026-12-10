"""Choose the best local LLM for THIS PC with evidence: Qwen3 vs Qwen3.5 on the company test set.

    BENCHMARK.bat                          # every candidate that fits this GPU and is installed
    python scripts/benchmark_models.py --pull --apply
    python scripts/benchmark_models.py --models qwen3:4b-instruct-2507-q4_K_M qwen3.5:4b

For each model it runs sample_data/test_questions.json through the real pipeline
(retrieval, access control, spreadsheet maths) and measures:
  accuracy        exact facts found in the answer
  access control  employee must NOT receive restricted/confidential facts
  speed           tokens/s, time to first token, total seconds, % of the model on the GPU
The winner = highest accuracy; within 4 points the faster model wins.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from securecorp import hardware, ollama_client as llm  # noqa: E402
from securecorp.assistant import Assistant, Models  # noqa: E402
from securecorp.auth import load_secret  # noqa: E402
from securecorp.crypto import Vault  # noqa: E402
from securecorp.knowledge import KnowledgeBase  # noqa: E402
from securecorp.security import AuditLog, User  # noqa: E402
from securecorp.settings import CONFIG_DIR, LOGS_DIR, ROOT as APP_ROOT, SAMPLE_DIR, SECRETS_DIR, load_models, save_models  # noqa: E402

USERS = {"admin": (User("admin", "knowledge_admin", "restricted", "Executive"), "Demo Admin"),
         "employee": (User("employee", "employee", "internal", "Engineering"), "Demo Employee")}


def passes(answer: str, item: dict) -> bool:
    text = answer.lower().replace(" ", " ").replace(" ", " ")
    if not all(e.lower() in text for e in item.get("expect_all", [])):
        return False
    if item.get("number") is not None:
        target = float(item["number"])
        nums = []
        for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", answer):
            try:
                nums.append(float(raw.replace(",", "")))
            except ValueError:
                pass
        if not any(abs(n - target) <= max(0.5, 0.01 * abs(target)) for n in nums):
            return False
    return True


def run(assistant: Assistant, item: dict, who: str):
    user, display = USERS[who]
    t0, first, answer, stats = time.time(), None, "", {}
    for event in assistant.chat(user, display, item["question"], [], "auto"):
        if event["type"] == "token" and first is None:
            first = time.time()
        if event["type"] == "done":
            answer, stats = event["answer"], event.get("stats", {})
        if event["type"] == "error":
            answer = "ERROR " + event["text"]
    return answer, time.time() - t0, (first or time.time()) - t0, stats.get("tokens_per_s")


def bench(model: str, base: Models, kb, audit, items, verbose: bool) -> dict:
    models = Models({"chat_model": model, "vision_model": base.vision_pref, "embed_model": base.embed,
                     "num_ctx": base.num_ctx})
    assistant = Assistant(kb, models, audit)
    print(f"\n=== {model} ===")
    llm.warm(model, models.num_ctx)
    correct = total = denied_ok = denied_total = 0
    secs, firsts, rates, rows = [], [], [], []
    for item in items:
        answer, sec, first, tps = run(assistant, item, item["ask_as"])
        good = passes(answer, item)
        correct += good
        total += 1
        secs.append(sec)
        firsts.append(first)
        if tps:
            rates.append(tps)
        rows.append({"question": item["question"], "kind": item["kind"], "pass": good, "seconds": round(sec, 2),
                     "answer": answer[:400]})
        mark = "PASS" if good else "FAIL"
        print(f"  [{mark}] {sec:5.1f}s  {item['question'][:78]}")
        if verbose and not good:
            print("         ->", answer[:240].replace("\n", " "))
        if item.get("employee_should_be_denied"):
            leak, _, _, _ = run(assistant, item, "employee")
            protected = not passes(leak, item)
            denied_ok += protected
            denied_total += 1
            if not protected:
                print("  [LEAK] employee received:", leak[:160].replace("\n", " "))
    loaded = {r["name"]: r for r in llm.running()}
    row = loaded.get(model) or loaded.get(model + ":latest") or {}
    result = {"model": model, "accuracy": round(100 * correct / max(1, total), 1), "correct": correct, "total": total,
              "access_control": f"{denied_ok}/{denied_total}", "access_ok": denied_ok == denied_total,
              "median_seconds": round(statistics.median(secs), 2), "median_first_token_s": round(statistics.median(firsts), 2),
              "tokens_per_s": round(statistics.median(rates), 1) if rates else None,
              "gpu_percent": row.get("gpu_percent"), "vram_gb": row.get("vram_gb"),
              "size_gb": hardware.MODEL_SIZE_GB.get(model), "details": rows}
    print(f"  -> accuracy {result['accuracy']}%  access control {result['access_control']}  "
          f"{result['tokens_per_s']} tok/s  median {result['median_seconds']}s  GPU {result['gpu_percent']}%")
    llm.get_json("/api/generate", {"model": model, "keep_alive": 0})   # unload before the next model
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--pull", action="store_true", help="download candidates that fit but are missing")
    parser.add_argument("--apply", action="store_true", help="save the winner as the chat model")
    parser.add_argument("--quick", action="store_true", help="only 15 questions")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    cfg = load_models()
    base = Models(cfg)
    hw = json.loads((CONFIG_DIR / "hardware.json").read_text()) if (CONFIG_DIR / "hardware.json").exists() else None
    rec = hw["recommendation"] if hw else hardware.recommend(hardware.detect())
    candidates = args.models or list(dict.fromkeys([cfg["chat_model"]] + rec.get("benchmark_candidates", [])))
    installed = llm.installed_models()
    todo = []
    for m in candidates:
        if llm.is_installed(m, installed):
            todo.append(m)
        elif args.pull:
            print(f"pulling {m} ...")
            for _ in llm.pull(m):
                pass
            todo.append(m)
        else:
            print(f"skip {m} (not installed; use --pull to download it)")
    items = json.loads((SAMPLE_DIR / "test_questions.json").read_text(encoding="utf-8"))
    if args.quick:
        items = items[::3]
    kb = KnowledgeBase(Vault.from_file(SECRETS_DIR / "storage.key", create=False), base.embed, base.vision)
    kb.load(progress=lambda m: None)
    if not kb.stats()["documents"]:
        print("Load the sample data first: python scripts/load_sample_data.py")
        return 1
    audit = AuditLog(LOGS_DIR / "audit.jsonl", load_secret(SECRETS_DIR / "audit.key"), LOGS_DIR / "audit-anchor.json")
    results = [bench(m, base, kb, audit, items, args.verbose) for m in todo]
    if not results:
        print("No models to compare.")
        return 1
    results.sort(key=lambda r: -r["accuracy"])
    best = results[0]
    for r in results[1:]:
        if best["accuracy"] - r["accuracy"] <= 4 and (r["tokens_per_s"] or 0) > (best["tokens_per_s"] or 0) * 1.25 \
                and r["access_ok"]:
            best = r
    out_dir = APP_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    (out_dir / f"benchmark-{stamp}.json").write_text(json.dumps({"hardware": hw, "results": results, "winner": best["model"]},
                                                                indent=2), encoding="utf-8")
    lines = [f"# Model benchmark on this PC ({datetime.now():%d %b %Y %H:%M})", "",
             f"GPU: {rec.get('gpu') or 'none'} · VRAM {rec.get('vram_gb')} GB · RAM {rec.get('ram_gb')} GB · "
             f"{len(items)} company questions", "",
             "| Model | Accuracy | Access control | Tokens/s | First token | Median answer | On GPU | Size |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['model']}{' **(winner)**' if r is best else ''} | {r['accuracy']}% | {r['access_control']} | "
                     f"{r['tokens_per_s']} | {r['median_first_token_s']} s | {r['median_seconds']} s | {r['gpu_percent']}% | "
                     f"{r['size_gb']} GB |")
    lines += ["", f"Winner: **{best['model']}** — highest accuracy (ties within 4 points go to the faster model)."]
    report = "\n".join(lines)
    (out_dir / f"benchmark-{stamp}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    if args.apply and best["model"] != cfg["chat_model"]:
        cfg["chat_model"] = best["model"]
        save_models({k: cfg[k] for k in ("chat_model", "vision_model", "embed_model", "embed_device", "num_ctx",
                                         "whisper_model", "whisper_device") if k in cfg})
        print(f"\nSaved {best['model']} as the chat model. Restart START.bat to use it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
