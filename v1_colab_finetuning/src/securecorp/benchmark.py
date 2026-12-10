"""Computational-cost benchmark: accuracy vs memory vs speed for each model / precision."""
from __future__ import annotations

import gc
import time
from typing import Dict, Sequence

from .evaluate import qa_metrics
from .llm import HFGenerator, load_hf, task_messages

SPEED_PROMPTS = [
    "Explain in one paragraph why companies run language models on-premise.",
    "Write a short email announcing a new remote work policy.",
    "List five good practices for securing a corporate laptop.",
    "Describe what retrieval-augmented generation is to a new employee.",
]


def free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def benchmark_config(label: str, model_name: str, precision: str, eval_items: Sequence[Dict],
                     adapter: str | None = None, batch_size: int = 16) -> Dict:
    import torch
    free_gpu()
    t0 = time.time()
    model, tok = load_hf(model_name, precision, adapter=adapter)
    load_s = time.time() - t0
    footprint = model.get_memory_footprint() / 1e9
    gen = HFGenerator(model, tok, label, batch_size=1)
    gen.generate([task_messages("Hello")], max_new_tokens=8)            # warm-up (CUDA kernels)
    gen.tokens_generated, gen.gen_seconds = 0, 0.0
    t1 = time.time()
    gen.generate([task_messages(p) for p in SPEED_PROMPTS], max_new_tokens=128)
    single_tps = gen.tokens_generated / gen.gen_seconds
    latency_first = None
    # time-to-first-token approximation: 1-token generation latency
    t2 = time.time(); gen.generate([task_messages(SPEED_PROMPTS[0])], max_new_tokens=1); latency_first = time.time() - t2
    gen.batch_size = batch_size
    gen.tokens_generated, gen.gen_seconds = 0, 0.0
    preds = gen.generate([e["messages"] for e in eval_items], max_new_tokens=48)
    batched_tps = gen.tokens_generated / gen.gen_seconds
    m = qa_metrics(preds, eval_items)
    out = {"label": label, "model": model_name, "precision": precision, "load_s": load_s,
           "weights_gb": footprint, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
           "tokens_per_s_single": single_tps, "tokens_per_s_batched": batched_tps,
           "ttft_s": latency_first, **{k: v for k, v in m.items() if isinstance(v, float)}}
    del model, gen
    free_gpu()
    return out
