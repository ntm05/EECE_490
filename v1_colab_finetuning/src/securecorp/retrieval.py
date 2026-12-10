"""Retrieval layer: chunking, BM25, dense embeddings, hybrid fusion and re-ranking.

Pipeline (each stage is evaluated separately in the notebook):

    query -> [access-control filter] -> BM25 top-k  \
                                                     RRF fusion -> cross-encoder re-rank -> top-3 chunks
    query -> [access-control filter] -> dense top-k /

* BM25 is a classic sparse (keyword) ranking function: good at exact names/IDs.
* The dense retriever (bge-small) maps text to 384-d vectors: good at paraphrases.
* Reciprocal Rank Fusion merges the two ranked lists without needing score calibration.
* The cross-encoder reads (query, chunk) jointly and scores relevance precisely,
  but is slower, so it only re-ranks the fused shortlist.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOP = set("""a an the of to in on for and or is are was were be by with at from as that this
what which who whom when how many much do does did i we our my me it its can per""".split())


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    clearance: str
    department: str


def chunk_documents(docs: Sequence[Dict], chunk_words: int = 110, overlap: int = 30) -> List[Chunk]:
    """Sliding-window chunking on words. Each chunk is prefixed with a contextual
    header "[DOC-ID] Title" so that near-identical documents remain distinguishable."""
    chunks: List[Chunk] = []
    step = max(1, chunk_words - overlap)
    for d in docs:
        words = d["text"].split()
        start, k = 0, 0
        while True:
            piece = " ".join(words[start:start + chunk_words])
            header = f"[{d['doc_id']}] {d['title']}: "
            chunks.append(Chunk(f"{d['doc_id']}#c{k}", d["doc_id"], d["title"], header + piece,
                                d["clearance"], d["department"]))
            k += 1
            if start + chunk_words >= len(words):
                break
            start += step
    return chunks


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(t) for t in texts]
        self.lens = np.array([len(d) for d in self.docs], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.docs) else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            out[i] = s
        return out


class DenseIndex:
    """Wraps a sentence-transformers model. `encoder` may be any callable that maps a list
    of strings to an (n, d) L2-normalised numpy array (used for offline unit tests)."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, texts: Sequence[str], model_name: str = "BAAI/bge-small-en-v1.5",
                 encoder: Optional[Callable[[List[str]], np.ndarray]] = None, device: Optional[str] = None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            st = SentenceTransformer(model_name, device=device)
            encoder = lambda xs: st.encode(list(xs), batch_size=64, normalize_embeddings=True,
                                           convert_to_numpy=True, show_progress_bar=False)
        self.encode = encoder
        self.emb = self.encode(list(texts)).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        q = self.encode([self.QUERY_PREFIX + query]).astype(np.float32)[0]
        return self.emb @ q


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> List[int]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d))."""
    agg: Dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking):
            agg[idx] = agg.get(idx, 0.0) + 1.0 / (k + r + 1)
    return [i for i, _ in sorted(agg.items(), key=lambda x: -x[1])]


class Retriever:
    MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")

    def __init__(self, chunks: List[Chunk], dense: Optional[DenseIndex] = None, reranker=None,
                 bm25_k: int = 20, dense_k: int = 20, rrf_k: int = 60, rerank_top: int = 20):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.dense = dense
        self.reranker = reranker
        self.bm25_k, self.dense_k, self.rrf_k, self.rerank_top = bm25_k, dense_k, rrf_k, rerank_top

    def _rank(self, scores: np.ndarray, allowed: np.ndarray, k: int) -> List[int]:
        s = np.where(allowed, scores, -np.inf)
        order = np.argsort(-s)
        return [int(i) for i in order[:k] if np.isfinite(s[i])]

    def search(self, query: str, k: int = 3, mode: str = "hybrid+rerank",
               allowed_mask: Optional[np.ndarray] = None) -> List[Chunk]:
        """`allowed_mask` implements access control BEFORE ranking: chunks the user may
        not read are never scored, so they cannot leak into the prompt."""
        n = len(self.chunks)
        allowed = np.ones(n, dtype=bool) if allowed_mask is None else allowed_mask
        if mode == "bm25":
            idx = self._rank(self.bm25.scores(query), allowed, k)
        elif mode == "dense":
            idx = self._rank(self.dense.scores(query), allowed, k)
        else:
            b = self._rank(self.bm25.scores(query), allowed, self.bm25_k)
            d = self._rank(self.dense.scores(query), allowed, self.dense_k) if self.dense else []
            fused = rrf([b, d], self.rrf_k)
            if mode == "hybrid+rerank" and self.reranker is not None:
                cand = fused[: self.rerank_top]
                if cand:
                    sc = self.reranker.predict([(query, self.chunks[i].text) for i in cand])
                    cand = [c for _, c in sorted(zip(sc, cand), key=lambda x: -x[0])]
                idx = cand[:k]
            else:
                idx = fused[:k]
        return [self.chunks[i] for i in idx]


def retrieval_metrics(retriever: Retriever, qa: Sequence[Dict], mode: str, ks=(1, 3, 5)) -> Dict[str, float]:
    """Document-level Recall@k, Mean Reciprocal Rank, and answer-chunk recall@3
    (does one of the 3 chunks given to the LLM actually contain the answer?)."""
    import time
    hits = {k: 0 for k in ks}
    mrr, n, ans3 = 0.0, 0, 0
    kmax = max(ks)
    t0 = time.time()
    for q in qa:
        if not q["answerable"]:
            continue
        n += 1
        res = retriever.search(q["question"], k=kmax * 3, mode=mode)
        top3 = " ".join(c.text.lower() for c in res[:3])
        ans3 += int(any(a.lower() in top3 for a in q["aliases"]))
        docs: List[str] = []
        for c in res:
            if c.doc_id not in docs:
                docs.append(c.doc_id)
        docs = docs[:kmax]
        for k in ks:
            hits[k] += int(q["doc_id"] in docs[:k])
        if q["doc_id"] in docs:
            mrr += 1.0 / (docs.index(q["doc_id"]) + 1)
    out = {f"recall@{k}": hits[k] / n for k in ks}
    out["mrr"] = mrr / n
    out["answer_in_top3"] = ans3 / n
    out["ms_per_query"] = 1000 * (time.time() - t0) / n
    out["n"] = n
    return out
