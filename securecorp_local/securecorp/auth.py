"""Offline authentication and server-side identity/role resolution.

The browser never gets to choose its clearance.  A username/password is verified
locally with PBKDF2, and the short-lived bearer token contains only the username.
Role, clearance and department are looked up again on every request, so changing a
user in ``users.json`` takes effect immediately.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

from .settings import CLEARANCE_LEVELS
from .security import User


class AuthError(ValueError):
    """An authentication token or credential is invalid."""


def _b64e(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64d(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def hash_password(password: str, *, iterations: int = 310_000, salt: Optional[bytes] = None) -> str:
    if len(password) < 12:
        raise ValueError("password must contain at least 12 characters")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64e(salt)}${_b64e(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt, expected = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), _b64d(salt), int(rounds))
        return hmac.compare_digest(digest, _b64d(expected))
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class Identity:
    username: str
    display_name: str
    role: str
    clearance: str
    department: str
    disabled: bool = False

    def as_user(self) -> User:
        # Audit records need the stable account identifier, not a mutable display name.
        return User(self.username, self.role, self.clearance, self.department)


@dataclass(frozen=True)
class UserRecord(Identity):
    password_hash: str = ""


class UserStore:
    def __init__(self, records: Iterable[UserRecord], source_path: Path | None = None):
        self._records: Dict[str, UserRecord] = {}
        self._source_path = source_path
        self._source_mtime_ns = source_path.stat().st_mtime_ns if source_path else None
        self._lock = threading.RLock()
        for record in records:
            key = record.username.strip().lower()
            if not key or key in self._records:
                raise ValueError(f"invalid or duplicate username: {record.username!r}")
            if record.clearance not in CLEARANCE_LEVELS:
                raise ValueError(f"unknown clearance for {record.username}: {record.clearance}")
            self._records[key] = record

    @classmethod
    def from_path(cls, path: Path | str) -> "UserStore":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("users", data if isinstance(data, list) else [])
        if not rows:
            raise ValueError("the user store contains no users")
        return cls((UserRecord(**row) for row in rows), source_path=path)

    def _refresh(self) -> None:
        if not self._source_path:
            return
        try:
            modified = self._source_path.stat().st_mtime_ns
            if modified == self._source_mtime_ns:
                return
            data = json.loads(self._source_path.read_text(encoding="utf-8"))
            rows = data.get("users", data if isinstance(data, list) else [])
            refreshed = UserStore(UserRecord(**row) for row in rows)
            if not refreshed._records:
                raise AuthError("user store contains no users")
            self._records = refreshed._records
            self._source_mtime_ns = modified
        except AuthError:
            raise
        except Exception as exc:
            raise AuthError("user store is unavailable or invalid") from exc

    def get(self, username: str) -> Optional[UserRecord]:
        with self._lock:
            self._refresh()
            return self._records.get((username or "").strip().lower())

    def authenticate(self, username: str, password: str) -> Identity:
        record = self.get(username)
        # Always do comparable work to reduce username-enumeration timing signals.
        dummy = "pbkdf2_sha256$310000$MDAwMDAwMDAwMDAwMDAwMA$" + _b64e(b"0" * 32)
        valid = verify_password(password, record.password_hash if record else dummy)
        if not record or not valid or record.disabled:
            raise AuthError("invalid username or password")
        return Identity(record.username, record.display_name, record.role, record.clearance, record.department)

    def resolve(self, username: str) -> Identity:
        record = self.get(username)
        if not record or record.disabled:
            raise AuthError("account not found or disabled")
        return Identity(record.username, record.display_name, record.role, record.clearance, record.department)


class TokenManager:
    """Minimal HMAC-SHA256 JWT-like token for a fully offline deployment."""

    def __init__(self, secret: bytes, *, ttl_seconds: int = 3600, issuer: str = "securecorp"):
        if len(secret) < 32:
            raise ValueError("authentication secret must be at least 32 bytes")
        self.secret, self.ttl, self.issuer = secret, int(ttl_seconds), issuer

    def issue(self, username: str, now: Optional[int] = None) -> str:
        now = int(time.time() if now is None else now)
        header = _b64e(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":"), sort_keys=True).encode())
        payload = _b64e(json.dumps({"sub": username, "iss": self.issuer, "iat": now,
                                    "exp": now + self.ttl, "jti": secrets.token_hex(12)},
                                   separators=(",", ":"), sort_keys=True).encode())
        body = f"{header}.{payload}".encode("ascii")
        return f"{header}.{payload}.{_b64e(hmac.new(self.secret, body, hashlib.sha256).digest())}"

    def verify(self, token: str, now: Optional[int] = None) -> str:
        try:
            header, payload, signature = token.split(".")
            body = f"{header}.{payload}".encode("ascii")
            expected = hmac.new(self.secret, body, hashlib.sha256).digest()
            if not hmac.compare_digest(expected, _b64d(signature)):
                raise AuthError("invalid token signature")
            header_data = json.loads(_b64d(header))
            if header_data != {"alg": "HS256", "typ": "JWT"}:
                raise AuthError("invalid token header")
            claims = json.loads(_b64d(payload))
            now = int(time.time() if now is None else now)
            if claims.get("iss") != self.issuer or not claims.get("sub"):
                raise AuthError("invalid token claims")
            if int(claims.get("exp", 0)) <= now or int(claims.get("iat", now + 1)) > now + 30:
                raise AuthError("token expired or not yet valid")
            return str(claims["sub"])
        except AuthError:
            raise
        except Exception as exc:
            raise AuthError("malformed token") from exc


class AuthenticationService:
    def __init__(self, users: UserStore, tokens: TokenManager):
        self.users, self.tokens = users, tokens

    def login(self, username: str, password: str) -> tuple[str, Identity]:
        identity = self.users.authenticate(username, password)
        return self.tokens.issue(identity.username), identity

    def resolve_token(self, token: str) -> Identity:
        return self.users.resolve(self.tokens.verify(token))


def load_secret(path: Path | str) -> bytes:
    # Secret files are raw random bytes; stripping them would silently change a key
    # when its first or last byte happens to equal ASCII whitespace.
    secret = Path(path).read_bytes()
    if len(secret) < 32:
        raise ValueError(f"secret file {path} must contain at least 32 random bytes")
    return secret


def create_secret_file(path: Path | str) -> Path:
    """Create a 48-byte local secret without overwriting an existing file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(secrets.token_bytes(48))
    return target
