"""Development-only fake Ollama server (no GPU, no model) for testing the pipeline end to end.

It answers extractively: it returns the context sentence that best matches the question,
so the benchmark measures retrieval + access control + spreadsheet maths without a real LLM.
    python tools/mock_ollama.py  (listens on 127.0.0.1:11434)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from securecorp.knowledge import tokenize  # noqa: E402
from securecorp.ollama_client import image_b64  # noqa: E402

MODELS = ["qwen3:4b-instruct-2507-q4_K_M", "qwen3.5:4b", "qwen3-embedding:0.6b", "qwen3.5:2b"]
OCR_TRUTH = {}
TEXT = {"Handwritten_Note_CEO_RESTRICTED.jpg": "Cedar confidential review - December 4\nBudget cap for phase 2: $55,000\nDo NOT share with vendors yet\nCall Omar re: Riyadh lease (Tue)\n- Rania",
        "Scanned_Memo_Inventory.png": "INTERNAL MEMO\nTo: All Operations staff\nFrom: Omar Khalil, Operations Manager\nThe annual warehouse inventory count has been moved to 14 January 2027.\nQuestions: extension 2231."}
for name, text in TEXT.items():
    p = ROOT / "sample_data" / name
    if p.exists():
        OCR_TRUTH[hashlib.md5(image_b64(p.read_bytes()).encode()).hexdigest()] = text


def vec(text: str) -> list:
    v = np.zeros(384, dtype=np.float32)
    for t in tokenize(text):
        h = int(hashlib.md5(t.encode()).hexdigest(), 16)
        v[h % 384] += 1 if (h >> 9) & 1 else -1
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


def answer(messages) -> str:
    user = messages[-1]
    content = user.get("content", "")
    if user.get("images"):
        key = hashlib.md5(user["images"][0].encode()).hexdigest()
        if "Transcribe" in content:
            return OCR_TRUTH.get(key, "Visitor policy (scanned copy)\nLost visitor badges are reported to Security on extension 4400.")
        return "The image shows: " + OCR_TRUTH.get(key, "a document")
    if "Question:" not in content:
        if "TEXT:" in content or "NOTES FROM EACH PART" in content:
            body = content.split("TEXT:")[-1] if "TEXT:" in content else content.split("NOTES FROM EACH PART:")[-1]
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if 30 < len(s) < 300][:6]
            return "**Overview**\nMock summary.\n\n**Key points**\n" + "\n".join(f"- {s}" for s in sents)
        q = content.lower()
        if "palindrome" in q:
            return "```python\ndef is_palindrome(s):\n    t = ''.join(s.lower().split())\n    return t == t[::-1]\n```"
        if "french" in q:
            return "La réunion est reportée à lundi prochain."
        if "17%" in q:
            return "17% of 2,400 is 408."
        return "General answer (mock)."
    question = content.split("Question:")[-1].strip()
    if "Exact calculation" in content:
        block = content.split("Exact calculation")[1].split("\n\n")[0]
        return "From the spreadsheet calculation:\n" + block
    qt = set(tokenize(question))
    best, best_score, best_n = "", 0, None
    for m in re.finditer(r"\[(\d+)\] ([^\n]*)\n(.*?)(?=\n\n\[\d+\] |\n\nQuestion:|\n\nAccess note|\n\nExact calculation|\Z)", content, re.S):
        n, body = m.group(1), m.group(3)
        for sent in re.split(r"(?<=[.!?])\s+|\n", body):
            score = len(qt & set(tokenize(sent)))
            if score > best_score:
                best, best_score, best_n = sent.strip(), score, n
    if "Access note" in content and best_score < 3:
        return "You do not have access to that information. Please ask an administrator."
    if best_score >= 2:
        return f"{best} [{best_n}]"
    return "I could not find this in the documents you can access."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/version":
            return self._json({"version": "0.99.0-mock"})
        if self.path == "/api/tags":
            return self._json({"models": [{"name": m} for m in MODELS]})
        if self.path == "/api/ps":
            return self._json({"models": [{"name": MODELS[0], "model": MODELS[0], "size": 3400000000,
                                           "size_vram": 3400000000, "context_length": 8192}]})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/show":
            caps = ["completion"] + (["vision"] if "3.5" in body.get("model", "") else [])
            return self._json({"capabilities": caps})
        if self.path == "/api/embed":
            return self._json({"embeddings": [vec(t) for t in body["input"]]})
        if self.path == "/api/generate":
            return self._json({"done": True})
        if self.path == "/api/pull":
            return self._json({"status": "success"})
        if self.path == "/api/chat":
            msgs = body["messages"]
            if body.get("format") == "json":
                text = json.dumps(plan(msgs[-1]["content"]))
            else:
                text = answer(msgs)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for i in range(0, len(text), 12):
                self.wfile.write((json.dumps({"message": {"content": text[i:i + 12]}, "done": False}) + "\n").encode())
                self.wfile.flush()
                time.sleep(0.002)
            n = max(1, len(text) // 4)
            self.wfile.write((json.dumps({"done": True, "eval_count": n, "eval_duration": int(n / 60 * 1e9),
                                          "load_duration": 0}) + "\n").encode())
            return
        self._json({"error": "not found"}, 404)


def plan(prompt: str) -> dict:
    q = prompt.split("Question:")[-1].split("\n")[0].lower()
    tables = re.findall(r"T(\d+): '([^']+)'", prompt)

    def t(name):
        return next((f"T{i}" for i, n in tables if name in n), None)
    if "marketing" in q and "q3" in q and t("Budget_vs_Actual"):
        return {"table": t("Budget_vs_Actual"), "filters": [{"column": "Department", "op": "==", "value": "Marketing"},
                {"column": "Quarter", "op": "==", "value": "Q3"}], "group_by": [], "metric": {"op": "sum", "column": "Actual_USD"}}
    if "department" in q and "highest" in q and t("Budget_vs_Actual"):
        return {"table": t("Budget_vs_Actual"), "filters": [], "group_by": ["Department"],
                "metric": {"op": "sum", "column": "Actual_USD"}, "sort": "desc", "limit": 1}
    if "over budget" in q and t("Projects"):
        return {"table": t("Projects"), "filters": [{"column": "Actual_USD", "op": ">", "value": "@Budget_USD"}],
                "group_by": [], "metric": {"op": "count", "column": "Project"}}
    if "region" in q and t("Revenue_by_Region"):
        return {"table": t("Revenue_by_Region"), "filters": [], "group_by": ["Region"],
                "metric": {"op": "sum", "column": "Revenue_USD"}, "sort": "desc", "limit": 1}
    if "average" in q and "engineering" in q and t("Employees"):
        return {"table": t("Employees"), "filters": [{"column": "Department", "op": "==", "value": "Engineering"}],
                "group_by": [], "metric": {"op": "mean", "column": "Base_Salary_USD"}}
    if "how many employees" in q and t("Employees"):
        return {"table": t("Employees"), "filters": [], "group_by": [], "metric": {"op": "count", "column": "Name"}}
    return {"table": None}


if __name__ == "__main__":
    print("mock ollama on 127.0.0.1:11434")
    ThreadingHTTPServer(("127.0.0.1", 11434), Handler).serve_forever()
