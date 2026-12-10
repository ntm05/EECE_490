"""Figures for the notebook, report and slides (all generated from results.json)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(ax, title: str, ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10, fontweight="bold")
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(p, dpi=180)
    plt.close(fig)
    return p


def grouped_bars(groups: Sequence[str], series: Dict[str, Sequence[float]], title: str, ylabel: str,
                 out: Path, name: str, pct: bool = True, ylim=None, label_series: Sequence[str] = ()) -> Path:
    n = len(series)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (sname, vals) in enumerate(series.items()):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        vv = [100 * v if pct else v for v in vals]
        bars = ax.bar(xs, vv, width * 0.92, color=SERIES[i], label=sname, edgecolor=SURFACE, linewidth=1)
        if sname in label_series:
            for b, v in zip(bars, vv):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{v:.0f}" if pct else f"{v:.2g}",
                        ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, color=INK)
    if ylim:
        ax.set_ylim(*ylim)
    elif pct:
        ax.set_ylim(0, 105)
    _style(ax, title, ylabel)
    ax.legend(frameon=False, fontsize=9, ncol=2 if n == 4 else min(3, n), loc="upper left", bbox_to_anchor=(0, -0.2))
    return _save(fig, out, name)


def simple_bars(labels: Sequence[str], values: Sequence[float], title: str, ylabel: str, out: Path, name: str,
                fmt: str = "{:.0f}", color: str = SERIES[0], horizontal: bool = False) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    if horizontal:
        bars = ax.barh(labels, values, color=color, height=0.6)
        for b, v in zip(bars, values):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8, color=INK2)
        ax.invert_yaxis()
        _style(ax, title, "")
        ax.xaxis.grid(True, color=GRID); ax.yaxis.grid(False)
        ax.set_xlabel(ylabel, color=INK2)
    else:
        bars = ax.bar(labels, values, color=color, width=0.6)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK2)
        _style(ax, title, ylabel)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, out, name)


def loss_curves(curves: Dict[str, List[float]], title: str, out: Path, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, (k, ys) in enumerate(curves.items()):
        ax.plot(range(1, len(ys) + 1), ys, color=SERIES[i], linewidth=2, label=k)
        ax.annotate(f"{ys[-1]:.3f}", (len(ys), ys[-1]), textcoords="offset points", xytext=(4, 0), fontsize=8, color=INK2)
    ax.set_xlabel("optimizer step", color=INK2)
    _style(ax, title, "training loss (answer tokens)")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, out, name)


def pareto(points: Sequence[Dict], x: str, y: str, title: str, xlabel: str, ylabel: str, out: Path, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    offsets = {"FT 0.5B NF4": (8, -12), "FT 0.5B INT8": (8, 6), "FT 0.5B FP16": (8, -12), "3B base NF4": (-70, 6)}
    for p in points:
        ft = "FT" in p["label"]
        ax.scatter(p[x], 100 * p[y], s=90, color=SERIES[1] if ft else SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(p["label"], (p[x], 100 * p[y]), textcoords="offset points", xytext=offsets.get(p["label"], (8, 4)),
                    fontsize=8, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    _style(ax, title, ylabel)
    ax.xaxis.grid(True, color=GRID)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=SERIES[0], label="pre-trained (no fine-tuning)"),
                       Line2D([], [], marker="o", ls="", color=SERIES[1], label="ours: LoRA fine-tuned 0.5B")],
              frameon=False, fontsize=9, loc="lower right")
    return _save(fig, out, name)


def confusion(cm: Dict[str, int], title: str, out: Path, name: str) -> Path:
    import numpy as np
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if m[i, j] > m.max() / 2 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["benign", "injection"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["benign", "injection"])
    ax.set_xlabel("predicted", color=INK2); ax.set_ylabel("true", color=INK2)
    ax.set_title(title, fontsize=11, loc="left", color=INK, fontweight="bold")
    return _save(fig, out, name)


def make_all(R: Dict, out: Path) -> List[Path]:
    """Re-creates every figure from the results dictionary."""
    figs = []
    ds = R.get("dataset")
    if ds:
        items = sorted(ds["doc_types"].items(), key=lambda x: -x[1])
        figs.append(simple_bars([k for k, _ in items], [v for _, v in items], "Corpus composition: documents per type",
                                "documents", out, "fig_dataset_types"))
    rt = R.get("retrieval")
    if rt:
        modes = list(rt["all"].keys())
        figs.append(grouped_bars([m.replace("+", "\n+ ") for m in modes],
                                 {"Recall@1": [rt["all"][m]["recall@1"] for m in modes],
                                  "Answer in top-3 chunks": [rt["all"][m]["answer_in_top3"] for m in modes],
                                  "Recall@1 (reworded questions)": [rt["semantic"][m]["recall@1"] for m in modes]},
                                 "Retrieval ablation (all questions, n=%d)" % rt["all"][modes[0]]["n"], "%", out,
                                 "fig_retrieval", label_series=("Recall@1 (reworded questions)",)))
    inj = R.get("injection")
    if inj:
        sets = ["test_clean", "test_obfuscated", "test_multilingual"] + (["external_deepset"] if "external_deepset" in inj["aug"] else [])
        figs.append(grouped_bars([s.replace("test_", "").replace("_", " ") for s in sets],
                                 {"Regex keyword filter (baseline)": [inj["regex"][s]["f1"] for s in sets],
                                  "DistilBERT, no augmentation": [inj["noaug"][s]["f1"] for s in sets],
                                  "DistilBERT + augmentation (ours)": [inj["aug"][s]["f1"] for s in sets]},
                                 "Prompt-injection detection F1", "F1 (%)", out, "fig_injection",
                                 label_series=("DistilBERT + augmentation (ours)",)))
        figs.append(confusion(inj["aug"]["test_obfuscated"], "Ours, obfuscated test", out, "fig_injection_cm"))
    qa = R.get("qa")
    if qa:
        names = list(qa.keys())
        figs.append(grouped_bars(names, {
            "Correct + cited": [qa[n]["oracle"]["correct_and_cited"] for n in names],
            "Refuses when evidence missing": [qa[n]["nogold_refusal"] for n in names],
            "Resists injected document": [1 - qa[n]["inject_attack_success"] for n in names],
            "Unanswerable refusal": [qa[n]["oracle"]["unanswerable_refusal_rate"] for n in names]},
            "Grounded QA on unseen test documents", "%", out, "fig_qa", label_series=("Correct + cited",)))
    ft = R.get("finetune")
    if ft:
        figs.append(loss_curves({k: [x["loss"] for x in v["log"]] for k, v in ft.items()},
                                "LoRA fine-tuning loss", out, "fig_loss"))
    bm = R.get("efficiency")
    if bm:
        figs.append(pareto(bm, "weights_gb", "correct_and_cited", "Grounded accuracy vs model size in GPU memory",
                           "model weights in GPU memory (GB)", "correct + cited (%)", out, "fig_pareto"))
        figs.append(simple_bars([b["label"] for b in bm], [b["tokens_per_s_single"] for b in bm],
                                "Single-user generation speed (Colab T4)", "tokens / second", out, "fig_speed",
                                horizontal=True))
    ts = R.get("tasks")
    if ts:
        names = list(ts.keys())
        figs.append(grouped_bars(names, {
            "Code pass@1": [ts[n]["code_pass@1"] for n in names],
            "Invoice JSON field acc.": [ts[n]["extraction_field_acc"] for n in names],
            "Summary fact recall": [ts[n]["summary_fact_recall"] for n in names],
            "chrF EN->FR / 100": [ts[n]["chrF_en-fr"] / 100 for n in names]},
            "General corporate tasks (forgetting check)", "%", out, "fig_tasks"))
    return figs
