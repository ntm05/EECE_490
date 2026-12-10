"""AES-256-GCM encryption at rest for the knowledge base.

Documents, extracted text, tables, summaries and embeddings are stored encrypted
under ``storage/``. Copying that folder off the machine without ``secrets/storage.key``
yields only ciphertext.
"""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"SC1"


class Vault:
    def __init__(self, key: bytes):
        if len(key) != 32:
            raise ValueError("storage key must be 32 bytes")
        self._aes = AESGCM(key)

    @classmethod
    def from_file(cls, path: Path, create: bool = True) -> "Vault":
        path = Path(path)
        if not path.exists():
            if not create:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(secrets.token_bytes(32))
        return cls(path.read_bytes()[:32])

    def encrypt(self, data: bytes, aad: bytes = b"") -> bytes:
        nonce = secrets.token_bytes(12)
        return MAGIC + nonce + self._aes.encrypt(nonce, data, aad or None)

    def decrypt(self, blob: bytes, aad: bytes = b"") -> bytes:
        if not blob.startswith(MAGIC):
            raise ValueError("not a SecureCorp encrypted file")
        return self._aes.decrypt(blob[3:15], blob[15:], aad or None)

    def write_json(self, path: Path, obj) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(self.encrypt(json.dumps(obj, ensure_ascii=False).encode("utf-8")))
        os.replace(tmp, path)

    def read_json(self, path: Path):
        return json.loads(self.decrypt(Path(path).read_bytes()).decode("utf-8"))

    def write_bytes(self, path: Path, data: bytes) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(self.encrypt(data))
        os.replace(tmp, path)

    def read_bytes(self, path: Path) -> bytes:
        return self.decrypt(Path(path).read_bytes())
