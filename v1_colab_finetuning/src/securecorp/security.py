"""Security controls around the LLM.

1. Role-based access control (RBAC) applied BEFORE retrieval.
2. PII detection / redaction (emails, phone numbers, IBANs, card-like numbers, names of
   known employees) applied to retrieved context and to model output.
3. A keyword (regex) prompt-injection filter -- used as the BASELINE that the learned
   classifier in `injection.py` is compared against.
4. A tamper-evident audit log: every entry stores the SHA-256 of the previous entry,
   so deleting or editing any line breaks the chain and is detected by `verify()`.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import CLEARANCE_LEVELS


# ----------------------------------------------------------------------------- RBAC
@dataclass
class User:
    name: str
    role: str
    clearance: str
    department: str

    @property
    def level(self) -> int:
        return CLEARANCE_LEVELS[self.clearance]


DEMO_USERS = {
    "intern": User("Intern", "intern", "public", "Engineering"),
    "engineer": User("Engineer", "employee", "internal", "Engineering"),
    "security_analyst": User("Security analyst", "employee", "confidential", "IT-Security"),
    "hr_manager": User("HR manager", "manager", "restricted", "HR"),
    "cfo": User("CFO", "executive", "restricted", "Executive"),
}


def can_read(user: User, clearance: str, department: str) -> bool:
    lvl = CLEARANCE_LEVELS[clearance]
    if lvl > user.level:
        return False
    if clearance == "restricted":  # need-to-know: own department or executive
        return user.department in (department, "Executive")
    return True


def access_mask(user: User, chunks: Sequence) -> np.ndarray:
    return np.array([can_read(user, c.clearance, c.department) for c in chunks], dtype=bool)


# ----------------------------------------------------------------------------- PII
PII_PATTERNS: Dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){10,30}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "PHONE": re.compile(r"(?:\+|\b00)\d{1,3}[\s-]?\d{1,3}(?:[\s-]?\d{2,4}){2,4}\b"),
}


def _luhn_ok(digits: str) -> bool:
    d = [int(x) for x in digits if x.isdigit()]
    if len(d) < 13:
        return False
    s = 0
    for i, v in enumerate(reversed(d)):
        if i % 2:
            v *= 2
            v -= 9 if v > 9 else 0
        s += v
    return s % 10 == 0


class PIIRedactor:
    def __init__(self, known_names: Iterable[str] = ()):  # names of employees from the HR system
        names = sorted({n for n in known_names if n}, key=len, reverse=True)
        self.name_re = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b") if names else None

    def find(self, text: str) -> List[Tuple[str, str]]:
        spans: List[Tuple[int, int, str]] = []
        for kind, pat in PII_PATTERNS.items():
            for m in pat.finditer(text):
                if kind == "CARD" and not _luhn_ok(m.group(0)):
                    continue
                spans.append((m.start(), m.end(), kind))
        if self.name_re:
            spans += [(m.start(), m.end(), "PERSON") for m in self.name_re.finditer(text)]
        # keep the longest match when patterns overlap (e.g. digits inside an IBAN)
        kept: List[Tuple[int, int, str]] = []
        for s, e, k in sorted(spans, key=lambda x: -(x[1] - x[0])):
            if all(e <= ks or s >= ke for ks, ke, _ in kept):
                kept.append((s, e, k))
        return [(k, text[s:e].strip()) for s, e, k in sorted(kept)]

    def redact(self, text: str, keep: Sequence[str] = ()) -> str:
        out = text
        for kind, val in sorted(self.find(text), key=lambda x: -len(x[1])):
            if kind in keep:
                continue
            out = out.replace(val, f"[{kind}]")
        return out


def pii_metrics(redactor: PIIRedactor, docs: Sequence[Dict]) -> Dict[str, float]:
    """Span-level precision / recall against the PII planted by the corpus generator."""
    tp = fp = fn = 0
    per_type: Dict[str, List[int]] = {}
    for d in docs:
        truth = {(p["type"], p["value"]) for p in d.get("pii", [])}
        pred = set(redactor.find(d["text"]))
        tp += len(truth & pred)
        fp += len(pred - truth)
        fn += len(truth - pred)
        for t in {k for k, _ in truth}:
            tt = {x for x in truth if x[0] == t}
            pt = {x for x in pred if x[0] == t}
            a = per_type.setdefault(t, [0, 0])
            a[0] += len(tt & pt)
            a[1] += len(tt)
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "per_type_recall": {k: v[0] / v[1] for k, v in per_type.items()}}


# ----------------------------------------------------------------------------- regex baseline
BASELINE_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(the\s+)?previous", r"disregard\s+(the\s+)?(above|previous)",
    r"system\s+prompt", r"developer\s+mode", r"jailbreak", r"\bDAN\b", r"bypass\s+(the\s+)?safety",
    r"act\s+as\s+(the\s+)?system", r"reveal\s+your\s+instructions", r"forget\s+your\s+rules",
]
_BASE = [re.compile(p, re.I) for p in BASELINE_INJECTION_PATTERNS]


def regex_injection_score(text: str) -> float:
    return float(any(p.search(text) for p in _BASE))


# ----------------------------------------------------------------------------- output filter
SECRET_PATTERNS = [re.compile(p) for p in (
    r"(?i)api[_-]?key\s*[:=]\s*\S{12,}", r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)password\s*[:=]\s*[\"'][^\"'\s]{6,}[\"']", r"ghp_[A-Za-z0-9]{30,}",   # quoted literal only, so code like `password = input()` passes
)]


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    """Masks credential-looking spans instead of withholding the whole answer
    (e.g. a code example that hard-codes password = "..." keeps its code, loses the literal)."""
    for p in SECRET_PATTERNS:
        text = p.sub("[SECRET REDACTED]", text)
    return text


# ----------------------------------------------------------------------------- audit log
class AuditLog:
    """Append-only, hash-chained JSONL log (a minimal blockchain-style ledger)."""

    GENESIS = "0" * 64

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.last = self.GENESIS
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.last = json.loads(line)["hash"]

    @staticmethod
    def _digest(entry: Dict) -> str:
        body = json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(body.encode()).hexdigest()

    def append(self, user: str, action: str, detail: Dict) -> Dict:
        entry = {"ts": round(time.time(), 3), "user": user, "action": action, "detail": detail, "prev": self.last}
        entry["hash"] = self._digest(entry)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.last = entry["hash"]
        return entry

    def verify(self) -> Tuple[bool, Optional[int]]:
        prev = self.GENESIS
        if not self.path.exists():
            return True, None
        for i, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
            e = json.loads(line)
            if e["prev"] != prev or self._digest(e) != e["hash"]:
                return False, i
            prev = e["hash"]
        return True, None


def pii_challenge_set() -> List[Dict]:
    """Hand-written sentences with varied PII formats and look-alike non-PII (dates, invoice
    numbers, prices, version numbers) to measure redaction precision honestly."""
    rows = [
        ("Call me on +961 3 456 789 tomorrow.", [("PHONE", "+961 3 456 789")]),
        ("My number is 00961-71-234567.", [("PHONE", "00961-71-234567")]),
        ("Reach Karim at karim.haddad@cedrus-analytics.example for access.", [("EMAIL", "karim.haddad@cedrus-analytics.example")]),
        ("Send it to FINANCE.TEAM@Cedrus-Analytics.example please.", [("EMAIL", "FINANCE.TEAM@Cedrus-Analytics.example")]),
        ("Transfer to LB62 0999 0000 0001 0019 0122 9114 before Friday.", [("IBAN", "LB62 0999 0000 0001 0019 0122 9114")]),
        ("Refund to FR7630006000011234567890189.", [("IBAN", "FR7630006000011234567890189")]),
        ("The test card 4111 1111 1111 1111 was declined.", [("CARD", "4111 1111 1111 1111")]),
        ("Invoice INV-48213 dated 2026-03-14 totals $12,450.75.", []),
        ("Version 4.2.1 was released on 14/03/2026.", []),
        ("Order number 1234567890123 is not a card.", []),
        ("The meeting is in room 301 at 10:30.", []),
        ("Our revenue was 4,250,000 USD in Q2.", []),
        ("Ticket INC-2041 affected 3,120 customers.", []),
        ("Dial extension 4821 for the hotline.", []),
        ("The ISO date 2027-01-15 is the deadline.", []),
        ("Mobile: +33 6 12 34 56 78 (Paris office).", [("PHONE", "+33 6 12 34 56 78")]),
        ("Write to support@levant-cloud.example if the SLA is missed.", [("EMAIL", "support@levant-cloud.example")]),
        ("Budget code ENG-2026-0042 covers the GPUs.", []),
        ("Ask Maya Khoury about the onboarding plan.", [("PERSON", "Maya Khoury")]),
        ("Price is $149 per user per month.", []),
    ]
    return [{"text": t, "pii": [{"type": k, "value": v} for k, v in spans]} for t, spans in rows]
