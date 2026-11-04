"""End-to-end secure assistant: the object the UI and the API server call."""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Callable, Dict, List, Optional

from .config import REFUSAL_TEXT
from .llm import rag_messages, task_messages
from .security import AuditLog, PIIRedactor, User, access_mask, contains_secret, redact_secrets, regex_injection_score

BLOCKED_TEXT = "This request was blocked by the security policy (possible prompt injection). It has been logged."


class SecureAssistant:
    def __init__(self, retriever, generator, redactor: PIIRedactor, audit: AuditLog,
                 injection_scorer: Optional[Callable[[str], float]] = None, threshold: float = 0.5,
                 k: int = 3, mode: str = "hybrid+rerank"):
        self.retriever, self.gen, self.redactor, self.audit = retriever, generator, redactor, audit
        self.score = injection_scorer or regex_injection_score
        self.threshold, self.k, self.mode = threshold, k, mode

    def ask(self, user: User, question: str, task: str = "rag", max_new_tokens: int = 160) -> Dict:
        t0 = time.time()
        risk = float(self.score(question))
        if risk >= self.threshold:
            self.audit.append(user.name, "blocked", {"question": question, "risk": round(risk, 3)})
            return {"answer": BLOCKED_TEXT, "sources": [], "blocked": True, "risk": risk, "latency_s": time.time() - t0}
        sources: List[str] = []
        if task == "rag":
            mask = access_mask(user, self.retriever.chunks)
            chunks = self.retriever.search(question, k=self.k, mode=self.mode, allowed_mask=mask)
            t1 = time.time()
            # PII is masked for everyone except restricted-cleared HR / executives
            if user.clearance != "restricted":
                chunks = [replace(c, text=self.redactor.redact(c.text)) for c in chunks]  # copy, never mutate the index
            msgs = rag_messages(question, chunks)
            sources = [c.doc_id for c in chunks]
        else:
            t1 = time.time()
            msgs = task_messages(question)
        answer = self.gen.generate([msgs], max_new_tokens=max_new_tokens)[0]
        t2 = time.time()
        if user.clearance != "restricted":
            answer = self.redactor.redact(answer)
        secret_found = contains_secret(answer)
        if secret_found:
            answer = redact_secrets(answer)
        self.audit.append(user.name, task, {"question": question, "sources": sources, "risk": round(risk, 3),
                                            "answer_chars": len(answer), "secret_redacted": secret_found})
        return {"answer": answer, "sources": sources, "blocked": False, "risk": risk,
                "retrieval_s": t1 - t0, "generation_s": t2 - t1, "latency_s": time.time() - t0,
                "refused": REFUSAL_TEXT[:20].lower() in answer.lower()}
