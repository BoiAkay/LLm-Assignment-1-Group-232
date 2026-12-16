"""Shared generation harness for Part C (owner: Member 3).

Used by notebooks/05_partC_C1_C2_decoding.ipynb and reusable by Member 4's C3 notebook,
so every experiment is timed and configured the same way.

Conventions (roadmap decision log):
- user turn only, rendered with the model's chat template (identical to A2/B3);
- a fresh GenerationConfig per run, so Qwen's shipped sampling defaults never leak in;
- repetition_penalty=1.0, max_new_tokens=150, set_seed(42) before every run;
- torch.cuda.synchronize() around time.perf_counter(); new tokens counted from the output.
"""
from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig, set_seed

SEED = 42
MAX_NEW_TOKENS = 150

# C1 decoding strategies (frozen choices; k, p, beam width and temperatures are not given in the PDF)
STRATEGIES = {
    "greedy":   dict(do_sample=False, num_beams=1),
    "beam":     dict(do_sample=False, num_beams=4, early_stopping=True),
    "top_k":    dict(do_sample=True, top_k=50, top_p=1.0, temperature=1.0),
    "top_p":    dict(do_sample=True, top_k=0,  top_p=0.9, temperature=1.0),
    "temp_0.3": dict(do_sample=True, top_k=0,  top_p=1.0, temperature=0.3),
    "temp_0.7": dict(do_sample=True, top_k=0,  top_p=1.0, temperature=0.7),
    "temp_1.2": dict(do_sample=True, top_k=0,  top_p=1.0, temperature=1.2),
}
DETERMINISTIC = {"greedy", "beam"}

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def load_model(model_id: str, mode: str = "bf16", device: str = "cuda:0"):
    """Load a causal LM in 'bf16', 'fp16', 'fp32' or 'nf4' (the PDF's exact BitsAndBytesConfig)."""
    if mode == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q, device_map=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPES[mode], device_map=device)
    model.eval()
    return model


def eos_ids(tokenizer) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    return [i for i in dict.fromkeys(ids) if i is not None]


def make_gen_config(tokenizer, max_new_tokens: int = MAX_NEW_TOKENS, **kw) -> GenerationConfig:
    """Fresh GenerationConfig: only what is passed here is set, everything else is the library default."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                eos_token_id=eos_ids(tokenizer), pad_token_id=pad)
    base.update(kw)
    return GenerationConfig(**base)


def render_prompt(tokenizer, prompt_text: str) -> str:
    msgs = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_generation(model, tokenizer, prompt_text: str, cfg: GenerationConfig,
                   assistant_model=None, seed: int = SEED) -> dict:
    """One timed generation. Returns output text, token ids, new-token count, seconds and tok/s."""
    inputs = tokenizer(render_prompt(tokenizer, prompt_text), return_tensors="pt").to(model.device)
    set_seed(seed)
    _sync(); t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, generation_config=cfg, assistant_model=assistant_model)
    _sync(); dt = time.perf_counter() - t0
    new_ids = out[0, inputs["input_ids"].shape[1]:]
    n_new = int(new_ids.shape[0])
    return {"output": tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            "token_ids": new_ids.tolist(),
            "new_tokens": n_new, "seconds": round(dt, 4), "tok_per_s": round(n_new / dt, 3)}


def warm_up(model, tokenizer, assistant_model=None):
    """One discarded short generation so CUDA kernels / clocks are warm before timing."""
    run_generation(model, tokenizer, "Say hello.",
                   make_gen_config(tokenizer, max_new_tokens=20, do_sample=False), assistant_model)


def distinct_n(text: str, n: int) -> float:
    """Unique n-grams / total n-grams over whitespace tokens (lower-cased)."""
    w = text.lower().split()
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return round(len(set(grams)) / len(grams), 4) if grams else 0.0


def determinism_test(model, tokenizer, prompts: list[dict], strategies: list[str],
                     reference: dict | None = None, repeats: int = 2) -> list[dict]:
    """Roadmap QA (M3): greedy twice gives identical text; sampling with the same seed gives identical text.

    prompts:   [{"id": ..., "text": ...}]
    reference: optional {(prompt_id, strategy): text} from an earlier run (e.g. the C1 table),
               to also check reproducibility across runs, not only within this call.
    """
    rows = []
    for name in strategies:
        cfg = make_gen_config(tokenizer, **STRATEGIES[name])
        for p in prompts:
            texts = [run_generation(model, tokenizer, p["text"], cfg)["output"] for _ in range(repeats)]
            row = {"strategy": name, "prompt_id": p["id"], "runs": repeats,
                   "identical_within_test": len(set(texts)) == 1}
            if reference is not None and (p["id"], name) in reference:
                row["identical_to_C1_run"] = texts[0] == reference[(p["id"], name)]
            rows.append(row)
    return rows
