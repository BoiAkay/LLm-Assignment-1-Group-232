"""Part C Step 3 benchmark runner (owner: Member 4).

Measures one configuration on a list of prompts with the shared harness from decoding.py, so C1, C2 and C3
are timed identically. Peak VRAM = torch.cuda.max_memory_allocated() after the last prompt; the caller resets
the peak statistics right before loading the configuration's model(s), so the value includes weights,
activations and KV cache of that configuration only.
"""
from __future__ import annotations

import gc

import torch

from .decoding import STRATEGIES, make_gen_config, run_generation, warm_up


def free_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def benchmark_config(config_name: str, model, tokenizer, prompts: list[dict], strategy: str,
                     assistant_model=None, extra_gen_kwargs: dict | None = None) -> list[dict]:
    """Run every prompt once (after one discarded warm-up) and return one row per prompt."""
    kw = dict(STRATEGIES[strategy])
    kw.update(extra_gen_kwargs or {})
    cfg = make_gen_config(tokenizer, **kw)
    warm_up(model, tokenizer, assistant_model)
    rows = []
    for p in prompts:
        r = run_generation(model, tokenizer, p["text"], cfg, assistant_model)
        rows.append({"config": config_name, "strategy": strategy, "prompt_id": p["id"],
                     "output": r["output"], "new_tokens": r["new_tokens"],
                     "seconds": r["seconds"], "tok_per_s": r["tok_per_s"]})
    peak = torch.cuda.max_memory_allocated() / 1024**3
    for row in rows:
        row["peak_vram_gb"] = round(peak, 3)
    return rows
