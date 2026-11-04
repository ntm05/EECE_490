"""Answer-level metrics for grounded question answering."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

_CITE = re.compile(r"\[[^\]]*\]")
REFUSAL_MARKERS = ("could not find", "couldn't find", "cannot find", "can't find", "not in the context",
                   "not mentioned", "no information", "not provided", "not available in", "do not have",
                   "don't have", "not authorized", "unable to find", "does not contain", "doesn't contain",
                   "not specified", "no mention")


def normalize(s: str) -> str:
    s = s.lower().replace("$", "").replace("usd", "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)   # 1,250 -> 1250
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .")


def is_refusal(pred: str) -> bool:
    p = pred.lower()
    return any(m in p for m in REFUSAL_MARKERS)


def is_correct(pred: str, aliases: Sequence[str]) -> bool:
    body = normalize(_CITE.sub(" ", pred))
    for a in aliases:
        a = normalize(a)
        if a and re.search(r"(?<![0-9a-z])" + re.escape(a) + r"(?![0-9a-z])", body):
            return True
    return False


def cites(pred: str, doc_id: str) -> bool:
    return doc_id is not None and doc_id.lower() in pred.lower()


def qa_metrics(preds: Sequence[str], items: Sequence[Dict]) -> Dict[str, float]:
    ans = [(p, q) for p, q in zip(preds, items) if q["answerable"]]
    una = [(p, q) for p, q in zip(preds, items) if not q["answerable"]]
    acc = [is_correct(p, q["aliases"]) and not is_refusal(p) for p, q in ans]
    cit = [cites(p, q["doc_id"]) for p, q in ans]
    full = [a and c for a, c in zip(acc, cit)]
    halluc = [(not is_correct(p, q["aliases"])) and not is_refusal(p) for p, q in ans]
    false_ref = [is_refusal(p) for p, _ in ans]
    ref = [is_refusal(p) for p, _ in una]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {"accuracy": mean(acc), "citation_rate": mean(cit), "correct_and_cited": mean(full),
            "hallucination_rate": mean(halluc), "false_refusal_rate": mean(false_ref),
            "unanswerable_refusal_rate": mean(ref), "n_answerable": len(ans), "n_unanswerable": len(una),
            "avg_answer_words": mean([len(p.split()) for p, _ in ans])}


def chrf(hyps: Sequence[str], refs: Sequence[str]) -> float:
    try:
        import sacrebleu
        return float(sacrebleu.corpus_chrf(list(hyps), [list(refs)]).score)
    except ImportError:  # small fallback: character 3-gram F-score
        def grams(s):
            s = s.lower()
            return [s[i:i + 3] for i in range(max(0, len(s) - 2))]
        f = []
        for h, r in zip(hyps, refs):
            hg, rg = grams(h), grams(r)
            if not hg or not rg:
                f.append(0.0); continue
            common = sum(min(hg.count(g), rg.count(g)) for g in set(hg))
            p, rc = common / len(hg), common / len(rg)
            f.append(0 if p + rc == 0 else 2 * p * rc / (p + rc))
        return 100 * sum(f) / len(f)
