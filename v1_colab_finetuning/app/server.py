"""On-premise API gateway + web UI for SecureCorp.

Runs on the company laptop/desktop. Binds to 127.0.0.1 by default, so nothing is reachable
from outside the machine unless an administrator puts it behind the corporate reverse proxy.

    # 1) Ollama backend (recommended on a laptop GPU)
    ollama create securecorp-0.5b -f deploy/Modelfile
    BACKEND=ollama OLLAMA_MODEL=securecorp-0.5b python app/server.py

    # 2) Hugging Face backend (loads the merged model folder directly on the GPU)
    BACKEND=hf HF_MODEL=models/securecorp-0.5b-merged HF_PRECISION=nf4 python app/server.py

Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from securecorp import config  # noqa: E402
from securecorp.corpus import build_corpus, load_jsonl  # noqa: E402
from securecorp.llm import HFGenerator, OllamaGenerator, load_hf  # noqa: E402
from securecorp.pipeline import SecureAssistant  # noqa: E402
from securecorp.retrieval import DenseIndex, Retriever, chunk_documents  # noqa: E402
from securecorp.security import DEMO_USERS, AuditLog, PIIRedactor  # noqa: E402

DATA = ROOT / "data"
docs = load_jsonl(DATA / "corpus.jsonl") if (DATA / "corpus.jsonl").exists() else build_corpus()["documents"]
chunks = chunk_documents(docs, config.SETTINGS.rag.chunk_words, config.SETTINGS.rag.chunk_overlap)

reranker = None
try:
    dense = DenseIndex([c.text for c in chunks], config.EMBEDDER)
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder(config.RERANKER)
    MODE = "hybrid+rerank"
except Exception as e:  # works keyword-only if the embedding models are not installed yet
    print("dense retrieval disabled:", e)
    dense, MODE = None, "bm25"
retriever = Retriever(chunks, dense, reranker)

if os.environ.get("BACKEND", "ollama") == "hf":
    model, tok = load_hf(os.environ.get("HF_MODEL", str(ROOT / "models/securecorp-0.5b-merged")),
                         os.environ.get("HF_PRECISION", "nf4"))
    generator = HFGenerator(model, tok, "hf", batch_size=1)
else:
    generator = OllamaGenerator(os.environ.get("OLLAMA_MODEL", "securecorp-0.5b"),
                                os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))

scorer = None
det = ROOT / "models" / "injection-detector"
if det.exists():
    from securecorp.injection import predict_proba
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _m = AutoModelForSequenceClassification.from_pretrained(det).eval()
    _t = AutoTokenizer.from_pretrained(det)
    scorer = lambda text: predict_proba(_m, _t, [text], device="cpu")[0]

names = [p["value"] for d in docs for p in d.get("pii", []) if p["type"] == "PERSON"]
assistant = SecureAssistant(retriever, generator, PIIRedactor(names), AuditLog(ROOT / "logs" / "audit.jsonl"),
                            injection_scorer=scorer, mode=MODE,
                            # two-tier policy from the report: block at >= 0.8; the UI flags 0.5-0.8 for review
                            threshold=float(os.environ.get("BLOCK_THRESHOLD", "0.8")))

app = FastAPI(title="SecureCorp on-premise assistant")


class Ask(BaseModel):
    role: str = "engineer"
    question: str
    mode: str = "rag"   # "rag" (company documents) or "general" (code, translation, writing)


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/roles")
def roles():
    return {k: {"clearance": u.clearance, "department": u.department} for k, u in DEMO_USERS.items()}


@app.post("/api/ask")
def ask(req: Ask):
    if req.role not in DEMO_USERS:
        raise HTTPException(400, "unknown role")
    if len(req.question) > 4000:
        raise HTTPException(413, "question too long")
    return assistant.ask(DEMO_USERS[req.role], req.question, task=req.mode)


@app.get("/api/audit/verify")
def verify():
    ok, line = assistant.audit.verify()
    return {"chain_valid": ok, "first_bad_line": line}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
