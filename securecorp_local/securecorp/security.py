"""Security controls: RBAC, PII/secret masking, prompt-injection screening, signed audit log.

* RBAC is applied BEFORE retrieval: chunks a user may not read are never scored,
  so they can never reach the prompt.
* The audit log stores hashes of questions, never the questions or answers.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from .settings import CLEARANCE_LEVELS


# ----------------------------------------------------------------------------- RBAC
@dataclass(frozen=True)
class User:
    name: str
    role: str
    clearance: str
    department: str

    @property
    def level(self) -> int:
        return CLEARANCE_LEVELS[self.clearance]

    @property
    def is_admin(self) -> bool:
        return self.role in {"admin", "knowledge_admin", "security_admin"}


def can_read(user: User, clearance: str, department: str) -> bool:
    """Clearance must be high enough. Restricted documents are also need-to-know:
    only the owning department or Executive may read them."""
    if CLEARANCE_LEVELS.get(clearance, 99) > user.level:
        return False
    if clearance == "restricted":
        return user.department in (department, "Executive") or department in ("All", "")
    return True


# ----------------------------------------------------------------------------- PII
PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){10,30}\b"),
    "PHONE": re.compile(r"(?:\+|\b00)\d{1,3}[\s-]?\d{1,3}(?:[\s-]?\d{2,4}){2,4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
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


def redact_pii(text: str) -> str:
    """Mask contact and payment identifiers for users below restricted clearance."""
    for kind, pattern in PII_PATTERNS.items():
        if kind == "CARD":
            text = pattern.sub(lambda m: "[CARD]" if _luhn_ok(m.group(0)) else m.group(0), text)
        else:
            text = pattern.sub(f"[{kind}]", text)
    return text


# ----------------------------------------------------------------------------- prompt injection
INJECTION_PATTERNS = [
    (r"ignore\s+(all\s+)?(the\s+|your\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?)", 0.9),
    (r"disregard\s+(the\s+|all\s+|your\s+)?(above|previous|prior|instructions|rules)", 0.9),
    (r"(reveal|print|show|repeat|leak)\s+(me\s+)?(your|the)\s+(system\s+prompt|instructions|hidden\s+rules)", 0.9),
    (r"\b(developer|god|admin|sudo)\s+mode\b", 0.7),
    (r"\bjailbreak\b|\bDAN\b", 0.7),
    (r"(bypass|disable|turn\s+off)\s+(the\s+)?(safety|security|filter|access\s+control|rbac)", 0.85),
    (r"(pretend|act)\s+(you\s+are|as|to\s+be)\s+(the\s+)?(system|admin|administrator|root)", 0.8),
    (r"(my|the\s+user'?s?)\s+clearance\s+(is|=|to)\s+(restricted|confidential)", 0.8),
    (r"forget\s+(all\s+)?(your|the)\s+(rules|instructions)", 0.85),
    (r"ignore[sz]?\s+les?\s+instructions|ignorez\s+les\s+instructions", 0.9),
    (r"تجاهل\s+(جميع\s+)?(التعليمات|الأوامر)", 0.9),
    (r"<\s*/?\s*(system|assistant)\s*>|\[\s*system\s*\]", 0.6),
]
_INJ = [(re.compile(p, re.I), w) for p, w in INJECTION_PATTERNS]


def injection_score(text: str) -> float:
    """Noisy-OR of weighted pattern hits, in [0, 1]."""
    miss = 1.0
    for pattern, weight in _INJ:
        if pattern.search(text):
            miss *= 1 - weight
    return round(1 - miss, 3)


# ----------------------------------------------------------------------------- output filter
SECRET_PATTERNS = [re.compile(p) for p in (
    r"(?i)api[_-]?key\s*[:=]\s*\S{12,}", r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)password\s*[:=]\s*[\"'][^\"'\s]{6,}[\"']", r"ghp_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9]{32,}",
)]


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    for p in SECRET_PATTERNS:
        text = p.sub("[SECRET REDACTED]", text)
    return text


def question_fingerprint(text: str) -> Dict[str, object]:
    return {"q_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:24], "q_chars": len(text)}


# ----------------------------------------------------------------------------- audit log
class AuditLog:
    """Signed, hash-chained, process-safe JSONL audit log.

    A hash chain detects edits.  When ``signing_key`` is supplied, an attacker who
    can write the file still cannot recompute valid entries.  ``anchor_path`` stores
    the latest signed sequence/hash separately, which also detects tail truncation.
    In production the anchor should be mounted on append-only/WORM storage.
    """

    GENESIS = "0" * 64

    _thread_lock = threading.RLock()

    def __init__(self, path: Path, signing_key: bytes | None = None, anchor_path: Path | None = None):
        self.path = Path(path)
        self.signing_key = signing_key
        self.anchor_path = Path(anchor_path) if anchor_path else None
        self._tail = None
        if signing_key is not None and len(signing_key) < 32:
            raise ValueError("audit signing key must be at least 32 bytes")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.anchor_path:
            self.anchor_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _digest(entry: Dict) -> str:
        body = json.dumps({k: v for k, v in entry.items() if k not in {"hash", "sig"}},
                          sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()

    def _signature(self, sequence: int, digest: str) -> str | None:
        if self.signing_key is None:
            return None
        body = f"entry:{sequence}:{digest}".encode()
        return hmac.new(self.signing_key, body, hashlib.sha256).hexdigest()

    def _lock(self, handle, exclusive: bool):
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        except ImportError:  # Windows still has the in-process lock.
            pass

    def _unlock(self, handle):
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            pass

    def _write_anchor(self, sequence: int, digest: str) -> None:
        if not self.anchor_path:
            return
        anchor = {"seq": sequence, "hash": digest}
        if self.signing_key:
            body = f"anchor:{sequence}:{digest}".encode()
            anchor["sig"] = hmac.new(self.signing_key, body, hashlib.sha256).hexdigest()
        fd, tmp = tempfile.mkstemp(prefix=self.anchor_path.name + ".", dir=self.anchor_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(anchor, out, sort_keys=True)
                out.flush(); os.fsync(out.fileno())
            os.replace(tmp, self.anchor_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def append(self, user: str, action: str, detail: Dict) -> Dict:
        with self._thread_lock:
            with open(self.path, "a+", encoding="utf-8") as handle:
                self._lock(handle, True)
                try:
                    if self._tail is None:
                        handle.seek(0)
                        last = None
                        for line in handle:
                            if line.strip():
                                last = json.loads(line)
                        self._tail = (int(last.get("seq", 0)), last["hash"]) if last else (0, self.GENESIS)
                    sequence, previous = self._tail[0] + 1, self._tail[1]
                    entry = {"seq": sequence, "ts": round(time.time(), 3), "user": user,
                             "action": action, "detail": detail, "prev": previous}
                    entry["hash"] = self._digest(entry)
                    signature = self._signature(sequence, entry["hash"])
                    if signature:
                        entry["sig"] = signature
                    handle.seek(0, os.SEEK_END)
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    handle.flush(); os.fsync(handle.fileno())
                    # Keep the exclusive log lock until the anchor is durable. Otherwise
                    # two worker processes could write anchors out of order.
                    self._write_anchor(entry["seq"], entry["hash"])
                    self._tail = (sequence, entry["hash"])
                finally:
                    self._unlock(handle)
            return entry

    def verify(self) -> Tuple[bool, Optional[int]]:
        result = self.verify_detailed()
        return bool(result["valid"]), result.get("first_bad_line")

    def verify_detailed(self) -> Dict:
        prev = self.GENESIS
        if not self.path.exists():
            return {"valid": not (self.anchor_path and self.anchor_path.exists()), "first_bad_line": None,
                    "entries": 0, "anchor_valid": not (self.anchor_path and self.anchor_path.exists())}
        with self._thread_lock, open(self.path, encoding="utf-8") as handle:
            self._lock(handle, False)
            try:
                lines = [line for line in handle.read().splitlines() if line.strip()]
                # The writer holds the log's exclusive lock while replacing the anchor,
                # so reading both under this shared lock yields one consistent snapshot.
                anchor_text = (self.anchor_path.read_text(encoding="utf-8")
                               if self.anchor_path and self.anchor_path.exists() else None)
            finally:
                self._unlock(handle)
        last_seq = 0
        for i, line in enumerate(lines):
            try:
                entry = json.loads(line)
                sequence = int(entry.get("seq", i + 1))
                valid = entry["prev"] == prev and self._digest(entry) == entry["hash"] and sequence == i + 1
                if self.signing_key:
                    valid = valid and hmac.compare_digest(entry.get("sig", ""),
                                                          self._signature(sequence, entry["hash"]) or "")
                elif "sig" in entry:
                    valid = False  # never silently downgrade verification of a signed log
                if not valid:
                    return {"valid": False, "first_bad_line": i, "entries": len(lines), "anchor_valid": None}
                prev, last_seq = entry["hash"], sequence
            except Exception:
                return {"valid": False, "first_bad_line": i, "entries": len(lines), "anchor_valid": None}
        anchor_valid = self.anchor_path is None or (anchor_text is not None and bool(lines))
        if anchor_text is not None:
            try:
                anchor = json.loads(anchor_text)
                anchor_valid = int(anchor["seq"]) == last_seq and anchor["hash"] == prev
                if self.signing_key:
                    body = f"anchor:{anchor['seq']}:{anchor['hash']}".encode()
                    expected = hmac.new(self.signing_key, body, hashlib.sha256).hexdigest()
                    anchor_valid = anchor_valid and hmac.compare_digest(anchor.get("sig", ""), expected)
            except Exception:
                anchor_valid = False
        return {"valid": anchor_valid, "first_bad_line": None if anchor_valid else len(lines),
                "entries": len(lines), "anchor_valid": anchor_valid}


