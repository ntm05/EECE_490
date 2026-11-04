"""Regenerates results/figures/*.png and the README results table from results/results.json."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from securecorp import plots  # noqa: E402

R = json.loads((ROOT / "results" / "results.json").read_text())
for p in plots.make_all(R, ROOT / "results" / "figures"):
    print("wrote", p.relative_to(ROOT))

q = R["qa"]
pct = lambda x: f"{100 * x:.1f}%"
rows = ["| Model (same prompts, unseen test documents) | Correct + cited | Refuses when evidence missing | Injection attack success | Unanswerable refusal |",
        "|---|---|---|---|---|"]
for name, v in q.items():
    rows.append(f"| {name} | {pct(v['oracle']['correct_and_cited'])} | {pct(v['nogold_refusal'])} | "
                f"{pct(v['inject_attack_success'])} | {pct(v['oracle']['unanswerable_refusal_rate'])} |")
inj = R["injection"]
rows += ["", "| Prompt-injection detector (F1) | clean | obfuscated | FR/AR | external deepset |", "|---|---|---|---|---|"]
for k, lab in (("regex", "Keyword regex (baseline)"), ("noaug", "DistilBERT, no augmentation"), ("aug", "DistilBERT + augmentation (ours)")):
    rows.append(f"| {lab} | " + " | ".join(f"{inj[k][s]['f1']:.3f}" if s in inj[k] else "-" for s in
                                             ("test_clean", "test_obfuscated", "test_multilingual", "external_deepset")) + " |")
eff = R.get("efficiency", [])
if eff:
    rows += ["", "| Model / precision | Weights (GB) | Peak VRAM (GB) | Tokens/s (1 user) | Correct + cited |", "|---|---|---|---|---|"]
    for e in eff:
        rows.append(f"| {e['label']} | {e['weights_gb']:.2f} | {e['peak_vram_gb']:.2f} | {e['tokens_per_s_single']:.1f} | {pct(e['correct_and_cited'])} |")
table = "## Key results (Colab T4, from `results/results.json`)\n\n" + "\n".join(rows) + "\n\n![QA](results/figures/fig_qa.png)\n![Pareto](results/figures/fig_pareto.png)\n"
readme = (ROOT / "README.md").read_text()
readme = re.sub(r"<!-- RESULTS_TABLE -->.*?(?=\n## What makes)", "<!-- RESULTS_TABLE -->\n" + table, readme, flags=re.S)
(ROOT / "README.md").write_text(readme)
print("README updated")
