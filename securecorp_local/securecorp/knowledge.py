"""Encrypted knowledge base, incremental ingestion and hybrid (BM25 + embedding) retrieval.

Indexing is incremental: uploading a file embeds only that file's chunks, so new data
is searchable seconds after upload. Embeddings are cached (encrypted) on disk, so a
restart does not recompute them.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import ollama_client as llm
from .crypto import Vault
from .extract import Extracted, ExtractionError, extract
from .security import User, can_read, injection_score
from .settings import CLEARANCE_LEVELS, STORAGE_DIR

CHUNK_WORDS = 170
CHUNK_OVERLAP = 35
OCR_PROMPT = ("Transcribe ALL text in this image exactly as written, including handwriting, numbers, dates, "
              "names and signatures. Keep the original language and line breaks. Write tables as rows with "
              "' | ' between cells. Do not add any commentary. If the image contains no text at all, reply with "
              "one sentence starting with 'IMAGE:' that describes it.")
STOP = set("""a an the of to in on for and or is are was were be by with at from as that this these those what
which who whom when where how many much do does did i we our my me it its can per about into than then there
le la les de des du un une et ou est sont pour par avec dans sur au aux ce cette qui que quoi""".split())


ABBREVIATIONS = {
    "ceo": "chief executive officer", "cfo": "chief financial officer", "cto": "chief technology officer",
    "coo": "chief operating officer", "ciso": "chief information security officer", "hr": "human resources",
    "vp": "vice president", "kpi": "key performance indicator", "sla": "service level uptime",
    "pto": "annual leave", "vacation": "annual leave", "holiday": "annual leave", "wfh": "remote work",
    "pay": "salary", "wage": "salary", "budget": "budget_usd", "spend": "actual_usd",
}


def expand_query(query: str) -> str:
    """Add the long form of common business abbreviations so keyword search finds 'Chief Executive Officer'."""
    extra = [ABBREVIATIONS[w] for w in re.findall(r"[a-z]+", query.lower()) if w in ABBREVIATIONS]
    return query + (" " + " ".join(extra) if extra else "")


def tokenize(text: str) -> List[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return [t for t in re.findall(r"[^\W_]+(?:[.\-][^\W_]+)*", text) if t not in STOP and len(t) > 1 or t.isdigit()]


@dataclass
class Chunk:
    doc_id: str
    title: str
    location: str
    text: str
    clearance: str
    department: str


def chunk_sections(doc: dict) -> List[Chunk]:
    chunks: List[Chunk] = []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for location, text in doc["sections"]:
        if text.startswith("Table '") or " summary" in location:   # table rows / profiles: keep whole
            pieces = [text]
        else:
            words = text.split()
            pieces = [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, max(1, len(words) - CHUNK_OVERLAP), step)]
        for piece in pieces:
            if piece.strip():
                chunks.append(Chunk(doc["doc_id"], doc["title"], location, piece,
                                    doc["clearance"], doc["department"]))
    return chunks


_ROW_KEYS = re.compile(r"(^Row \d+: |; )[^:;\n]{1,40}?: ", re.M)


def keyword_text(chunk: "Chunk") -> str:
    """Text used for BM25. Spreadsheet rows repeat their column names on every line; drop the repeats
    so a column called 'Budget' does not out-rank a sentence that actually talks about budgets."""
    text = chunk.text
    if text.startswith("Table '"):
        text = _ROW_KEYS.sub(r"\1", text)
    return chunk.title + " " + chunk.location + " " + text


class BM25:
    def __init__(self, k1: float = 1.4, b: float = 0.72):
        self.k1, self.b = k1, b
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.lengths: List[int] = []

    def build(self, texts: Sequence[str]) -> None:
        self.postings = defaultdict(list)
        self.lengths = []
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            self.lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        n = max(1, len(self.lengths))
        self.avg = (sum(self.lengths) / n) or 1.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.len_arr = np.array(self.lengths, dtype=np.float32)

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.lengths), dtype=np.float32)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idx = np.fromiter((p[0] for p in postings), dtype=np.int64, count=len(postings))
            tf = np.fromiter((p[1] for p in postings), dtype=np.float32, count=len(postings))
            norm = self.k1 * (1 - self.b + self.b * self.len_arr[idx] / self.avg)
            out[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out


def _query_prefix(model: str) -> Tuple[str, str]:
    m = model.lower()
    if "qwen3-embedding" in m:
        return "Instruct: Given a question from an employee, retrieve company passages that answer it\nQuery: ", ""
    if "nomic" in m:
        return "search_query: ", "search_document: "
    if "e5" in m:
        return "query: ", "passage: "
    return "", ""


class KnowledgeBase:
    def __init__(self, vault: Vault, embed_model: str, vision_model_fn: Callable[[], str],
                 root: Path = STORAGE_DIR):
        self.vault, self.embed_model, self.vision_model_fn = vault, embed_model, vision_model_fn
        self.root = Path(root)
        self.docs_dir, self.emb_dir = self.root / "docs", self.root / "emb"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.emb_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.catalog: Dict[str, dict] = {}
        self.chunks: List[Chunk] = []
        self.emb: Optional[np.ndarray] = None
        self.doc_chunks: Dict[str, List[Chunk]] = {}
        self.doc_vecs: Dict[str, Optional[np.ndarray]] = {}
        self.bm25 = BM25()
        self.dense_ok = False
        self.status = "empty"

    # ------------------------------------------------------------------ persistence
    @property
    def catalog_path(self) -> Path:
        return self.root / "catalog.bin"

    def _save_catalog(self) -> None:
        self.vault.write_json(self.catalog_path, self.catalog)

    def _rebuild(self) -> None:
        """Re-assemble the flat chunk list, embedding matrix and BM25 index (cheap: no model calls)."""
        self.chunks = [c for d in self.doc_chunks for c in self.doc_chunks[d]]
        vecs = [self.doc_vecs.get(d) for d in self.doc_chunks]
        self.dense_ok = bool(self.chunks) and all(v is not None for v in vecs)
        self.emb = np.vstack(vecs) if self.dense_ok else None
        self.bm25.build([keyword_text(c) for c in self.chunks])
        self.status = "hybrid (keyword + semantic)" if self.dense_ok else ("keyword" if self.chunks else "empty")

    def load(self, progress: Callable[[str], None] = print) -> None:
        with self.lock:
            self.catalog = self.vault.read_json(self.catalog_path) if self.catalog_path.exists() else {}
            self.doc_chunks, self.doc_vecs = {}, {}
            embeddings_up = True
            for doc_id, meta in self.catalog.items():
                if meta.get("quarantined"):
                    continue
                chunks = chunk_sections(self.get_doc(doc_id))
                self.doc_chunks[doc_id] = chunks
                vec = self._doc_embeddings(doc_id, chunks, progress, allow_compute=embeddings_up)
                if vec is None:
                    embeddings_up = False
                self.doc_vecs[doc_id] = vec
            self._rebuild()

    def get_doc(self, doc_id: str) -> dict:
        return self.vault.read_json(self.docs_dir / f"{doc_id}.bin")

    def _save_doc(self, doc: dict) -> None:
        self.vault.write_json(self.docs_dir / f"{doc['doc_id']}.bin", doc)

    def _doc_embeddings(self, doc_id: str, chunks: List[Chunk], progress=None,
                        allow_compute: bool = True) -> Optional[np.ndarray]:
        path = self.emb_dir / f"{doc_id}.bin"
        digest = hashlib.sha256(("\n".join(c.text for c in chunks) + self.embed_model).encode()).hexdigest()
        if path.exists():
            try:
                blob = self.vault.read_bytes(path)
                if blob[:64].decode() == digest:
                    return np.load(io.BytesIO(blob[64:]))
            except Exception:
                pass
        if not allow_compute or not chunks:
            return None if chunks else np.zeros((0, 1), np.float32)
        _, passage_prefix = _query_prefix(self.embed_model)
        try:
            if progress:
                progress(f"Embedding {len(chunks)} passages of {self.catalog.get(doc_id, {}).get('title', doc_id)}")
            tick = (lambda d, n: progress(f"  ... {d}/{n}")) if progress and len(chunks) > 64 else None
            vec = np.asarray(llm.embed(self.embed_model, [passage_prefix + c.title + " | " + c.location + "\n" +
                                                          c.text for c in chunks], progress=tick), dtype=np.float32)
        except llm.OllamaError as exc:
            if progress:
                progress(f"Embeddings unavailable ({exc}); using keyword search only.")
            return None
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
        buf = io.BytesIO()
        np.save(buf, vec)
        self.vault.write_bytes(path, digest.encode() + buf.getvalue())
        return vec

    # ------------------------------------------------------------------ ingestion
    def ocr_image(self, data: bytes) -> str:
        model = self.vision_model_fn()
        if not model:
            raise ExtractionError("No vision model is installed for OCR. Run SETUP.bat again.")
        text = llm.chat(model, [{"role": "user", "content": OCR_PROMPT, "images": [llm.image_b64(data)]}],
                        num_ctx=8192, temperature=0, max_tokens=3000)
        return text.strip()

    def ingest(self, path: Path, filename: str, clearance: str, department: str, uploaded_by: str,
               ocr: bool = True, progress: Callable[[str], None] = lambda _m: None) -> dict:
        if clearance not in CLEARANCE_LEVELS:
            raise ExtractionError(f"Unknown clearance '{clearance}'")
        department = (department or "All").strip()[:60] or "All"
        raw = Path(path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        doc_id = "D" + hashlib.sha256(f"{sha}|{clearance}|{department}".encode()).hexdigest()[:11].upper()
        with self.lock:
            if doc_id in self.catalog:
                return {**self.catalog[doc_id], "duplicate": True}
        progress(f"Reading {filename}")
        started = time.time()
        ex: Extracted = extract(Path(path), ocr=ocr)
        ocr_items = ex.pages_to_ocr + ex.images
        sections = list(ex.sections)
        for n, (location, data) in enumerate(ocr_items, 1):
            progress(f"Reading image text with the vision model ({n}/{len(ocr_items)})")
            text = self.ocr_image(data)
            if text and not text.upper().startswith("IMAGE:"):
                sections.append((f"{location} (OCR)", text))
            elif text:
                sections.append((f"{location} (image)", text))
        if not sections:
            raise ExtractionError("No text was found in this file.")
        full = "\n".join(t for _, t in sections)
        risk = max((injection_score(t) for _, t in sections), default=0.0)
        doc = {"doc_id": doc_id, "title": Path(filename).stem.replace("_", " ")[:120], "filename": Path(filename).name,
               "kind": ex.kind, "clearance": clearance, "department": department, "pages": ex.page_count,
               "words": len(full.split()), "uploaded_by": uploaded_by, "uploaded_at": int(time.time()),
               "sha256": sha, "ocr_items": len(ocr_items), "tables": ex.tables, "sections": sections,
               "injection_risk": risk, "quarantined": risk >= 0.85, "summary": None,
               "ingest_seconds": round(time.time() - started, 1)}
        self._save_doc(doc)
        meta = {k: v for k, v in doc.items() if k not in ("sections", "tables", "summary")}
        meta["table_count"] = len(ex.tables)
        with self.lock:
            self.catalog[doc_id] = meta
            self._save_catalog()
        if not doc["quarantined"]:
            progress("Indexing for search")
            self._add_to_index(doc, progress)
        return meta

    def _add_to_index(self, doc: dict, progress=None) -> None:
        chunks = chunk_sections(doc)
        vec = self._doc_embeddings(doc["doc_id"], chunks, progress)
        with self.lock:
            self.doc_chunks[doc["doc_id"]] = chunks
            self.doc_vecs[doc["doc_id"]] = vec
            self._rebuild()

    def delete(self, doc_id: str) -> bool:
        with self.lock:
            if doc_id not in self.catalog:
                return False
            self.catalog.pop(doc_id)
            self._save_catalog()
            for p in (self.docs_dir / f"{doc_id}.bin", self.emb_dir / f"{doc_id}.bin"):
                if p.exists():
                    p.unlink()
            self.doc_chunks.pop(doc_id, None)
            self.doc_vecs.pop(doc_id, None)
            self._rebuild()
            return True

    def update_text(self, doc_id: str, sections: List[Tuple[str, str]], approve: bool = False) -> dict:
        doc = self.get_doc(doc_id)
        doc["sections"] = sections
        doc["summary"] = None
        if approve:
            doc["quarantined"] = False
        self._save_doc(doc)
        with self.lock:
            self.catalog[doc_id].update(quarantined=doc["quarantined"], words=sum(len(t.split()) for _, t in sections))
            self._save_catalog()
            self.doc_chunks.pop(doc_id, None)
            self.doc_vecs.pop(doc_id, None)
        if not doc["quarantined"]:
            self._add_to_index(doc)
        else:
            with self.lock:
                self._rebuild()
        return self.catalog[doc_id]

    def set_summary(self, doc_id: str, summary: str) -> None:
        doc = self.get_doc(doc_id)
        doc["summary"] = summary
        self._save_doc(doc)

    # ------------------------------------------------------------------ access
    def readable(self, user: User) -> List[dict]:
        return [m for m in self.catalog.values()
                if not m.get("quarantined") and can_read(user, m["clearance"], m["department"])]

    def allowed_tables(self, user: User) -> List[Tuple[dict, dict]]:
        out = []
        for meta in self.readable(user):
            if meta.get("table_count"):
                for table in self.get_doc(meta["doc_id"])["tables"]:
                    out.append((meta, table))
        return out

    # ------------------------------------------------------------------ search
    def search(self, query: str, user: User, k: int = 8, doc_ids: Optional[Sequence[str]] = None,
               per_doc: int = 5) -> Tuple[List[Tuple[Chunk, float]], float]:
        """Returns (allowed chunks with scores, denied_ratio). RBAC is applied BEFORE ranking."""
        with self.lock:
            chunks, emb = self.chunks, self.emb
            if not chunks:
                return [], False
            allowed = np.array([can_read(user, c.clearance, c.department) and
                                (not doc_ids or c.doc_id in doc_ids) for c in chunks], dtype=bool)
            bm = self.bm25.scores(expand_query(query))
        dense = None
        if emb is not None and self.dense_ok:
            try:
                prefix, _ = _query_prefix(self.embed_model)
                q = np.asarray(llm.embed(self.embed_model, [prefix + query])[0], dtype=np.float32)
                dense = emb @ (q / (np.linalg.norm(q) + 1e-9))
            except llm.OllamaError:
                dense = None

        def fused(mask: np.ndarray) -> Dict[int, float]:
            scores: Dict[int, float] = defaultdict(float)
            rankings = [bm] + ([dense] if dense is not None else [])
            for ranking in rankings:
                s = np.where(mask, ranking, -np.inf)
                order = np.argsort(-s)[:40]
                for rank, i in enumerate(order):
                    if np.isfinite(s[i]) and (ranking is not bm or s[i] > 0):
                        scores[int(i)] += 1.0 / (60 + rank + 1)
            return scores

        allowed_scores = fused(allowed)
        # Guarantee the very best keyword hits and the very best semantic hits a place in the context,
        # so an exact term (an error code, a client name) is never out-voted by fusion.
        boost = 1.0
        for ranking in [bm] + ([dense] if dense is not None else []):
            s = np.where(allowed, ranking, -np.inf)
            for i in np.argsort(-s)[:2]:
                if np.isfinite(s[i]) and s[i] > 0:
                    allowed_scores[int(i)] += boost
            boost *= 0.999
        results, per = [], Counter()
        for i, score in sorted(allowed_scores.items(), key=lambda x: -x[1]):
            c = chunks[i]
            if per[c.doc_id] >= per_doc and not doc_ids:
                continue
            per[c.doc_id] += 1
            results.append((c, score, float(dense[i]) if dense is not None else None, float(bm[i])))
            if len(results) >= k:
                break
        # How much better does the best FORBIDDEN passage match than the best permitted one?
        # (keyword-score ratio; >= 1.5 means the answer lives in documents this user may not read)
        denied_ratio = 0.0
        if not doc_ids and not allowed.all():
            denied = ~allowed
            best_denied_bm = float(np.max(np.where(denied, bm, 0))) if denied.any() else 0.0
            best_allowed_bm = float(np.max(np.where(allowed, bm, 0))) if allowed.any() else 0.0
            if best_denied_bm > 4:
                denied_ratio = best_denied_bm / max(best_allowed_bm, 0.5)
            if dense is not None and denied_ratio:
                best_denied_d = float(np.max(np.where(denied, dense, -1)))
                best_allowed_d = float(np.max(np.where(allowed, dense, -1)))
                if best_denied_d < best_allowed_d:      # meaning says a permitted passage fits better
                    denied_ratio = min(denied_ratio, 1.0)
        return [(c, s) for c, s, _d, _b in results], round(denied_ratio, 2)

    def stats(self) -> dict:
        with self.lock:
            live = [m for m in self.catalog.values() if not m.get("quarantined")]
            return {"documents": len(live), "quarantined": len(self.catalog) - len(live),
                    "pages": sum(m.get("pages", 0) for m in live), "words": sum(m.get("words", 0) for m in live),
                    "passages": len(self.chunks), "tables": sum(m.get("table_count", 0) for m in live),
                    "search": self.status}
