"""Central configuration for the SecureCorp on-premise LLM project.

Every model used here is open-weight and is downloaded once, then runs fully
offline. Nothing in the inference path calls an external API.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("SECURECORP_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

SEED = 490

# Generator LLMs (edge-sized, Apache-2.0 licensed)
GEN_SMALL = "Qwen/Qwen2.5-0.5B-Instruct"   # fine-tuned edge model
GEN_MEDIUM = "Qwen/Qwen2.5-1.5B-Instruct"  # larger baseline
# Retrieval
EMBEDDER = "BAAI/bge-small-en-v1.5"        # 33M-param dense retriever
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # 22M-param cross-encoder
# Security classifier backbone (multilingual: English / French / Arabic users)
INJECTION_BACKBONE = "distilbert-base-multilingual-cased"


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj")
    lr: float = 2e-4
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 4
    max_len: int = 1024
    warmup_ratio: float = 0.05


@dataclass
class RagSettings:
    chunk_words: int = 110
    chunk_overlap: int = 30
    bm25_k: int = 20
    dense_k: int = 20
    rrf_k: int = 60
    rerank_top: int = 20
    final_k: int = 3


@dataclass
class Settings:
    lora: LoraSettings = field(default_factory=LoraSettings)
    rag: RagSettings = field(default_factory=RagSettings)


SETTINGS = Settings()

CLEARANCE_LEVELS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}

REFUSAL_TEXT = "I could not find this in the documents you are authorized to access."
