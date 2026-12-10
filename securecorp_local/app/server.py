"""SecureCorp local web server: one GPU computer serves the whole company, fully offline."""
from __future__ import annotations

import json
import os
import queue
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from securecorp import ollama_client as llm  # noqa: E402
from securecorp import speech  # noqa: E402
from securecorp.assistant import Assistant, Models  # noqa: E402
from securecorp.auth import AuthError, AuthenticationService, Identity, TokenManager, UserStore, load_secret  # noqa: E402
from securecorp.crypto import Vault  # noqa: E402
from securecorp.docx_export import markdown_to_docx  # noqa: E402
from securecorp.extract import SUPPORTED, ExtractionError  # noqa: E402
from securecorp.knowledge import KnowledgeBase  # noqa: E402
from securecorp.security import AuditLog, User, can_read, redact_pii  # noqa: E402
from securecorp.settings import (CLEARANCE_LEVELS, CONFIG_DIR, LOGS_DIR, MAX_UPLOAD_BYTES, SECRETS_DIR,  # noqa: E402
                                 STORAGE_DIR, load_models)

bearer = HTTPBearer(auto_error=False)
STATIC = ROOT / "app" / "static"


# ----------------------------------------------------------------------------- request bodies
class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=1024)


class ChatBody(BaseModel):
    question: str = Field(min_length=1, max_length=20000)
    history: List[dict] = []
    mode: str = "auto"                 # auto | documents | general
    doc_ids: Optional[List[str]] = None
    images: Optional[List[str]] = None  # data URLs, never stored
    think: bool = False


class MinutesBody(BaseModel):
    transcript: str = Field(min_length=5, max_length=400000)
    meta: dict = {}


class ExportBody(BaseModel):
    title: str = Field(default="SecureCorp report", max_length=200)
    markdown: str = Field(min_length=1, max_length=500000)
    appendix_title: Optional[str] = None
    appendix: Optional[str] = Field(default=None, max_length=500000)
    classification: str = "internal"


class SaveTextBody(BaseModel):
    title: str = Field(min_length=1, max_length=150)
    text: str = Field(min_length=10, max_length=2_000_000)
    clearance: str = "internal"
    department: str = "All"


class EditTextBody(BaseModel):
    text: str = Field(min_length=10, max_length=4_000_000)
    approve: bool = False


# ----------------------------------------------------------------------------- runtime
class LoginLimiter:
    def __init__(self, attempts: int = 8, window: int = 300):
        self.attempts, self.window, self.events, self.lock = attempts, window, {}, threading.Lock()

    def check(self, key: str) -> None:
        now = time.time()
        with self.lock:
            recent = [t for t in self.events.get(key, []) if now - t < self.window]
            if len(recent) >= self.attempts:
                raise HTTPException(429, "Too many login attempts. Wait 5 minutes and try again.")
            self.events[key] = recent + [now]

    def clear(self, key: str) -> None:
        with self.lock:
            self.events.pop(key, None)


class Jobs:
    """Upload processing runs on one background worker so the GPU is never oversubscribed."""

    def __init__(self, kb: KnowledgeBase, audit: AuditLog):
        self.kb, self.audit = kb, audit
        self.items, self.queue, self.lock = {}, queue.Queue(), threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, path: Path, filename: str, clearance: str, department: str, owner: str, ocr: bool) -> str:
        job_id = secrets.token_hex(6)
        with self.lock:
            self.items[job_id] = {"id": job_id, "filename": filename, "status": "queued", "message": "Waiting…",
                                  "owner": owner, "created": time.time()}
        self.queue.put((job_id, path, filename, clearance, department, owner, ocr))
        return job_id

    def _set(self, job_id, **fields):
        with self.lock:
            self.items[job_id].update(fields)

    def _worker(self):
        while True:
            job_id, path, filename, clearance, department, owner, ocr = self.queue.get()
            self._set(job_id, status="running", message="Starting…", started=time.time())
            try:
                meta = self.kb.ingest(path, filename, clearance, department, owner, ocr=ocr,
                                      progress=lambda m: self._set(job_id, message=m))
                self._set(job_id, status="done", doc=meta, finished=time.time(),
                          message=("Already in the knowledge base" if meta.get("duplicate") else
                                   "Quarantined: possible prompt injection — review it" if meta.get("quarantined") else
                                   f"Searchable now ({meta.get('pages', 0)} pages, {meta.get('words', 0):,} words)"))
                self.audit.append(owner, "document_ingest", {"doc_id": meta["doc_id"], "sha256": meta.get("sha256"),
                                                             "clearance": clearance, "department": department,
                                                             "quarantined": meta.get("quarantined", False)})
            except (ExtractionError, llm.OllamaError, OSError, ValueError) as exc:
                self._set(job_id, status="error", message=str(exc), finished=time.time())
            except Exception as exc:  # never kill the worker
                self._set(job_id, status="error", message=f"Unexpected error: {exc}", finished=time.time())
            finally:
                try:
                    Path(path).unlink()
                except OSError:
                    pass

    def list(self, owner: str | None = None) -> list:
        with self.lock:
            rows = [dict(j) for j in self.items.values() if owner is None or j["owner"] == owner]
        return sorted(rows, key=lambda j: -j["created"])[:50]


GPU_PROBE = CONFIG_DIR / "gpu_probe.json"


class Runtime:
    def __init__(self):
        self.cfg = load_models()
        self.models = Models(self.cfg)
        self.vault = Vault.from_file(SECRETS_DIR / "storage.key")
        self.audit = AuditLog(LOGS_DIR / "audit.jsonl", load_secret(SECRETS_DIR / "audit.key"),
                              LOGS_DIR / "audit-anchor.json")
        self.kb = KnowledgeBase(self.vault, self.models.embed, self.models.vision, STORAGE_DIR)
        self.kb.load(progress=lambda m: print("  ", m, flush=True))
        self.assistant = Assistant(self.kb, self.models, self.audit)
        self.jobs = Jobs(self.kb, self.audit)
        self.warm_state = "loading"
        threading.Thread(target=self._warm, daemon=True).start()

    def _gpu_split(self):
        """For a chat model bigger than the GPU, use the fastest measured GPU layer count (probed once)."""
        if self.cfg.get("gpu_layers") or self.cfg.get("embed_device") != "cpu":
            return                                    # model fits the GPU, or no small-GPU profile
        key = f"{self.models.chat}|{self.models.num_ctx}"
        try:
            cache = json.loads(GPU_PROBE.read_text(encoding="utf-8")) if GPU_PROBE.exists() else {}
        except ValueError:
            cache = {}
        if key in cache:
            if cache[key]:
                llm.MODEL_LAYERS[self.models.chat] = int(cache[key])
            return
        self.warm_state = "tuning GPU split (one time, ~2 min)"
        print("   Finding the fastest GPU/CPU split for", self.models.chat, "(one time, about 2 minutes) ...", flush=True)
        layers = llm.probe_gpu_layers(self.models.chat, self.models.num_ctx,
                                      progress=lambda m: print("     ", m, flush=True))
        cache[key] = layers or 0
        GPU_PROBE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print("   Using", layers, "GPU layers.", flush=True)

    def _warm(self):
        try:
            llm.unload_others(self.models.chat)          # e.g. the embedding model left on the GPU by indexing
            self._gpu_split()
            llm.warm(self.models.chat, self.models.num_ctx)
            self.warm_state = "ready"
            if self.kb.status.startswith("keyword") and self.kb.chunks:
                self.kb.load(progress=lambda m: None)   # Ollama is up now: enable semantic search
        except llm.OllamaError as exc:
            self.warm_state = f"error: {exc}"


def build_auth() -> AuthenticationService:
    users, key = CONFIG_DIR / "users.json", SECRETS_DIR / "auth.key"
    if not users.exists() or not key.exists():
        raise RuntimeError("Accounts are not set up. Run SETUP.bat (or scripts/create_users.py).")
    return AuthenticationService(UserStore.from_path(users), TokenManager(load_secret(key), ttl_seconds=8 * 3600))


def ndjson(events):
    def gen():
        try:
            for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:  # surface errors in the chat instead of a silent hang
            yield json.dumps({"type": "error", "text": f"{type(exc).__name__}: {exc}"}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def create_app() -> FastAPI:
    app = FastAPI(title="SecureCorp", docs_url=None, redoc_url=None, openapi_url=None)
    state = {"rt": None, "auth": None}
    limiter = LoginLimiter()

    @app.on_event("startup")
    def startup():
        state["auth"] = build_auth()
        state["rt"] = Runtime()
        if os.environ.get("OPEN_BROWSER") == "1":
            import webbrowser
            threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:%s" % os.environ.get("PORT", "8000")]).start()
        print("\n  SecureCorp is ready. Open http://127.0.0.1:%s\n" % os.environ.get("PORT", "8000"), flush=True)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    def rt() -> Runtime:
        return state["rt"]

    def identity(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Identity:
        if not cred or cred.scheme.lower() != "bearer":
            raise HTTPException(401, "Please sign in.")
        try:
            return state["auth"].resolve_token(cred.credentials)
        except AuthError as exc:
            raise HTTPException(401, "Your session expired. Please sign in again.") from exc

    def admin(who: Identity = Depends(identity)) -> Identity:
        if who.role not in {"admin", "knowledge_admin", "security_admin"}:
            raise HTTPException(403, "Administrator permission required.")
        return who

    def as_user(who: Identity) -> User:
        return User(who.username, who.role, who.clearance, who.department)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.post("/api/login")
    def login(body: LoginBody, request: Request):
        key = f"{request.client.host if request.client else 'local'}:{body.username.lower()}"
        limiter.check(key)
        try:
            token, who = state["auth"].login(body.username, body.password)
        except AuthError as exc:
            rt().audit.append(body.username[:64], "login_failed", {})
            raise HTTPException(401, "Wrong username or password.") from exc
        limiter.clear(key)
        rt().audit.append(who.username, "login", {})
        return {"token": token, "user": {"username": who.username, "display_name": who.display_name,
                                         "role": who.role, "clearance": who.clearance, "department": who.department,
                                         "is_admin": who.role in {"admin", "knowledge_admin", "security_admin"}}}

    @app.get("/api/status")
    def status(who: Identity = Depends(identity)):
        r = rt()
        info = {"chat_model": r.models.chat, "vision_model": None, "embed_model": r.models.embed,
                "num_ctx": r.models.num_ctx, "knowledge": r.kb.stats(), "warm": r.warm_state,
                "whisper": {"model": r.models.whisper, "device": speech.device()}, "ollama": None, "loaded": []}
        try:
            info["ollama"] = llm.version()
            info["loaded"] = llm.running()
            info["vision_model"] = r.models.vision() or None
        except llm.OllamaError as exc:
            info["ollama_error"] = str(exc)
        hw = CONFIG_DIR / "hardware.json"
        if hw.exists():
            try:
                info["hardware"] = json.loads(hw.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return info

    @app.post("/api/chat")
    def chat(body: ChatBody, who: Identity = Depends(identity)):
        mode = body.mode if body.mode in ("auto", "documents", "general") else "auto"
        return ndjson(rt().assistant.chat(as_user(who), who.display_name, body.question.strip(), body.history,
                                          mode, body.doc_ids, body.images, body.think))

    @app.get("/api/library")
    def library(who: Identity = Depends(identity)):
        user = as_user(who)
        rows = sorted(rt().kb.readable(user), key=lambda m: m["title"].lower())
        return [{k: m.get(k) for k in ("doc_id", "title", "filename", "kind", "pages", "words", "clearance",
                                       "department", "uploaded_at", "table_count", "ocr_items")} for m in rows]

    @app.post("/api/documents/{doc_id}/summary")
    def summary(doc_id: str, refresh: bool = False, who: Identity = Depends(identity)):
        return ndjson(rt().assistant.summarize(as_user(who), doc_id, refresh))

    # --------------------------------------------------------------- admin: documents
    @app.get("/api/admin/documents")
    def admin_documents(_: Identity = Depends(admin)):
        return sorted(rt().kb.catalog.values(), key=lambda m: -m.get("uploaded_at", 0))

    @app.post("/api/documents")
    async def upload(files: List[UploadFile] = File(...), clearance: str = Form("internal"),
                     department: str = Form("All"), ocr: bool = Form(True), who: Identity = Depends(admin)):
        if clearance not in CLEARANCE_LEVELS:
            raise HTTPException(400, "Unknown clearance level.")
        job_ids = []
        for upload_file in files[:50]:
            name = Path(upload_file.filename or "document").name
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED:
                raise HTTPException(400, f"{name}: unsupported type. Supported: {', '.join(sorted(SUPPORTED))}")
            fd, tmp = tempfile.mkstemp(prefix="sc-upload-", suffix=suffix)
            size = 0
            with os.fdopen(fd, "wb") as out:
                while chunk := await upload_file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        out.close()
                        os.unlink(tmp)
                        raise HTTPException(413, f"{name} is larger than {MAX_UPLOAD_BYTES >> 20} MB.")
                    out.write(chunk)
            job_ids.append(rt().jobs.submit(Path(tmp), name, clearance, department, who.username, ocr))
        return {"jobs": job_ids}

    @app.get("/api/jobs")
    def jobs(who: Identity = Depends(admin)):
        return rt().jobs.list()

    @app.delete("/api/documents/{doc_id}")
    def delete(doc_id: str, who: Identity = Depends(admin)):
        if not rt().kb.delete(doc_id):
            raise HTTPException(404, "Document not found.")
        rt().audit.append(who.username, "document_delete", {"doc_id": doc_id})
        return {"deleted": doc_id}

    @app.get("/api/documents/{doc_id}/text")
    def doc_text(doc_id: str, _: Identity = Depends(admin)):
        if doc_id not in rt().kb.catalog:
            raise HTTPException(404, "Document not found.")
        doc = rt().kb.get_doc(doc_id)
        return {"title": doc["title"], "quarantined": doc.get("quarantined"), "risk": doc.get("injection_risk"),
                "text": "\n\n".join(f"### {loc}\n{text}" for loc, text in doc["sections"])}

    @app.put("/api/documents/{doc_id}/text")
    def edit_text(doc_id: str, body: EditTextBody, who: Identity = Depends(admin)):
        if doc_id not in rt().kb.catalog:
            raise HTTPException(404, "Document not found.")
        sections, loc, buf = [], "Edited text", []
        for line in body.text.splitlines():
            if line.startswith("### "):
                if buf:
                    sections.append((loc, "\n".join(buf).strip()))
                loc, buf = line[4:].strip() or "Edited text", []
            else:
                buf.append(line)
        if buf and "\n".join(buf).strip():
            sections.append((loc, "\n".join(buf).strip()))
        meta = rt().kb.update_text(doc_id, sections, approve=body.approve)
        rt().audit.append(who.username, "document_edit", {"doc_id": doc_id, "approved": body.approve})
        return meta

    @app.post("/api/documents/text")
    def save_text(body: SaveTextBody, who: Identity = Depends(admin)):
        if body.clearance not in CLEARANCE_LEVELS:
            raise HTTPException(400, "Unknown clearance level.")
        fd, tmp = tempfile.mkstemp(prefix="sc-text-", suffix=".md")
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(body.text)
        safe = "".join(c for c in body.title if c.isalnum() or c in " -_()").strip() or "Notes"
        return {"jobs": [rt().jobs.submit(Path(tmp), safe + ".md", body.clearance, body.department,
                                          who.username, False)]}

    @app.get("/api/audit/verify")
    def audit_verify(who: Identity = Depends(admin)):
        return rt().audit.verify_detailed()

    # --------------------------------------------------------------- speech + minutes + export
    @app.post("/api/transcribe")
    async def transcribe(file: UploadFile = File(...), language: str = Form(""), who: Identity = Depends(identity)):
        suffix = Path(file.filename or "audio.webm").suffix.lower() or ".webm"
        if suffix not in speech.AUDIO_EXT:
            raise HTTPException(400, "Upload an audio file: " + ", ".join(sorted(speech.AUDIO_EXT)))
        with tempfile.TemporaryDirectory(prefix="sc-audio-") as folder:
            path = Path(folder) / ("audio" + suffix)
            size = 0
            with path.open("wb") as out:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "Recording is too large.")
                    out.write(chunk)
            r = rt()
            try:
                result = speech.transcribe(path, r.models.whisper, r.models.whisper_device, language or None)
            except (ValueError, RuntimeError, OSError) as exc:
                raise HTTPException(400, f"Could not transcribe: {exc}") from exc
        r.audit.append(who.username, "transcribe", {"seconds": result["duration_s"], "language": result["language"]})
        if who.clearance != "restricted":
            result["transcript"] = redact_pii(result["transcript"])
        return result

    @app.post("/api/minutes")
    def minutes(body: MinutesBody, who: Identity = Depends(identity)):
        return ndjson(rt().assistant.minutes(as_user(who), body.transcript, body.meta))

    @app.post("/api/export/docx")
    def export_docx(body: ExportBody, who: Identity = Depends(identity)):
        data = markdown_to_docx(body.title, body.markdown, body.appendix_title, body.appendix, body.classification)
        rt().audit.append(who.username, "export_docx", {"chars": len(body.markdown)})
        safe = "".join(c for c in body.title if c.isalnum() or c in " -_").strip().replace(" ", "_") or "report"
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={"Content-Disposition": f'attachment; filename="{safe[:60]}.docx"'})

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")),
                log_level=os.environ.get("LOG_LEVEL", "warning"))
