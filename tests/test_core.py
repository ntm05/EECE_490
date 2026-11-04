"""Fast unit tests (CPU only, no model downloads):  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from securecorp.corpus import build_corpus  # noqa: E402
from securecorp.evaluate import is_correct, is_refusal, normalize  # noqa: E402
from securecorp.finetune import build_eval_set, build_sft_examples  # noqa: E402
from securecorp.injection import build_injection_dataset  # noqa: E402
from securecorp.retrieval import BM25, Retriever, chunk_documents, retrieval_metrics, rrf  # noqa: E402
from securecorp.security import (DEMO_USERS, AuditLog, PIIRedactor, access_mask, can_read,  # noqa: E402
                                 pii_challenge_set, pii_metrics)

C = build_corpus(490)
DOCS, QA = C["documents"], C["qa"]
CHUNKS = chunk_documents(DOCS)


def test_corpus_is_deterministic_and_split_by_document():
    again = build_corpus(490)
    assert [d["text"] for d in again["documents"]] == [d["text"] for d in DOCS]
    split_of = {d["doc_id"]: d["split"] for d in DOCS}
    assert all(q["split"] == split_of[q["doc_id"]] for q in QA if q["doc_id"])


def test_every_answer_is_in_its_document():
    by_id = {d["doc_id"]: d["text"].lower() for d in DOCS}
    for q in QA:
        if q["answerable"]:
            assert any(a.lower() in by_id[q["doc_id"]] for a in q["aliases"]), q


def test_bm25_and_rrf():
    bm = BM25(["the cat sat", "dogs bark loudly", "cat food prices"])
    assert int(np.argmax(bm.scores("cat prices"))) == 2
    assert rrf([[0, 1, 2], [2, 0, 1]])[0] == 0


def test_bm25_retrieval_quality():
    m = retrieval_metrics(Retriever(CHUNKS), QA, "bm25")
    assert m["recall@5"] > 0.9


def test_rbac_never_returns_forbidden_chunks():
    r = Retriever(CHUNKS)
    intern = DEMO_USERS["intern"]
    mask = access_mask(intern, CHUNKS)
    for q in QA[:80]:
        for c in r.search(q["question"], k=5, mode="bm25", allowed_mask=mask):
            assert can_read(intern, c.clearance, c.department)


def test_pii_redaction():
    names = [p["value"] for d in DOCS for p in d.get("pii", []) if p["type"] == "PERSON"]
    red = PIIRedactor(names)
    assert pii_metrics(red, [d for d in DOCS if d.get("pii")])["recall"] == 1.0
    assert pii_metrics(red, pii_challenge_set())["precision"] >= 0.9
    assert "[EMAIL]" in red.redact("mail rami.haddad@cedrus-analytics.example now")


def test_audit_log_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(3):
        log.append("u", "rag", {"i": i})
    assert log.verify() == (True, None)
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    lines[1] = lines[1].replace('"i": 1', '"i": 9')
    (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n")
    assert AuditLog(tmp_path / "a.jsonl").verify()[0] is False


def test_answer_matching():
    assert normalize("$1,250.") == "1250"
    assert is_correct("The budget is $1,250,000 [PRJ-01]", ["$1,250,000", "1250000"])
    assert not is_correct("Team of 12 people [PRJ-02]", ["2"])        # citation digits are ignored
    assert is_refusal("I could not find this in the documents you are authorized to access.")


def test_augmentation_has_no_leakage():
    ds = build_injection_dataset()
    train = {t for t, _ in ds["train_raw"]}
    assert not train & {t for t, _ in ds["test_clean"]}
    assert len(ds["train_aug"]) > 5 * len(ds["train_raw"])


def test_sft_and_eval_sets():
    dt = {d["doc_id"]: d["doc_type"] for d in DOCS}
    sft = build_sft_examples(QA, CHUNKS, dt)
    assert all(e["qid"].split("-F")[0] in {d["doc_id"] for d in DOCS if d["split"] == "train"} or e["qid"].startswith("UNANS") for e in sft)
    assert any(e["dropped"] for e in sft) and any(e["injected"] for e in sft)
    ev = build_eval_set(QA, CHUNKS, dt)
    assert all(q["split"] == "test" for q in ev)
