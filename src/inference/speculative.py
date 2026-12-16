"""Speculative (assisted) decoding helpers for Part C Step 2 (owner: Member 3).

Transformers assisted generation: model.generate(..., assistant_model=draft).
The draft must share the target's tokenizer. Beam search is not supported with a draft.
"""
from __future__ import annotations

from .decoding import STRATEGIES, make_gen_config, run_generation, warm_up


def spec_kw(g: int) -> dict:
    """Make the draft propose exactly g tokens per round.

    Transformers' defaults adapt g heuristically and stop drafting early when the draft's
    confidence < 0.4; both would make a g sweep meaningless, so we fix them.
    """
    return dict(num_assistant_tokens=g, num_assistant_tokens_schedule="constant",
                assistant_confidence_threshold=0.0)


def set_draft(draft_model, g: int):
    """The candidate generator reads these from the draft's own generation_config."""
    for k, v in spec_kw(g).items():
        setattr(draft_model.generation_config, k, v)


class TargetCallCounter:
    """Counts forward calls of the target model (one per verification step).

    tokens per target call = new tokens / calls: about 1 for plain decoding, > 1 when drafts are accepted.
    """

    def __init__(self, model):
        self.n = 0
        self._handle = model.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        self.n += 1

    def reset(self):
        self.n = 0

    def remove(self):
        self._handle.remove()


def solve_acceptance(E: float, g: int) -> float:
    """Invert E = (1 - a^(g+1)) / (1 - a) for the acceptance rate a in [0, 1) (Leviathan et al.)."""
    if E <= 1.0:
        return 0.0
    f = lambda a: (1 - a ** (g + 1)) / (1 - a) - E
    lo, hi = 0.0, 0.999999
    if f(hi) < 0:
        return 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return round((lo + hi) / 2, 3)


def first_divergence(a_ids: list[int], b_ids: list[int]) -> int:
    """Index of the first differing token id (len of the shorter sequence if one is a prefix)."""
    for i, (x, y) in enumerate(zip(a_ids, b_ids)):
        if x != y:
            return i
    return min(len(a_ids), len(b_ids))


def speculative_sweep(target, draft, tokenizer, prompts: list[dict], gs=(3, 5, 8),
                      strategy: str = "greedy", label: str = "") -> list[dict]:
    """Target alone vs target + draft for each g, on each prompt.

    With greedy decoding the speculative output should equal the target's (speculative equality test);
    matches_target and first_diff_token record whether and where it does not.
    """
    kw = STRATEGIES[strategy]
    counter = TargetCallCounter(target)
    try:
        warm_up(target, tokenizer)
        warm_up(target, tokenizer, draft)
        rows = []
        for p in prompts:
            counter.reset()
            base = run_generation(target, tokenizer, p["text"], make_gen_config(tokenizer, **kw))
            base_calls = counter.n
            rows.append({"run": label, "prompt_id": p["id"], "mode": "target", "num_assistant_tokens": 0,
                         **{k: base[k] for k in ("output", "new_tokens", "seconds", "tok_per_s")},
                         "target_calls": base_calls,
                         "tokens_per_target_call": round(base["new_tokens"] / base_calls, 3),
                         "est_acceptance": None, "matches_target": True,
                         "first_diff_token": base["new_tokens"], "speedup_vs_target": 1.0})
            for g in gs:
                set_draft(draft, g)
                counter.reset()
                r = run_generation(target, tokenizer, p["text"], make_gen_config(tokenizer, **kw, **spec_kw(g)),
                                   assistant_model=draft)
                E = r["new_tokens"] / counter.n
                rows.append({"run": label, "prompt_id": p["id"], "mode": "speculative", "num_assistant_tokens": g,
                             **{k: r[k] for k in ("output", "new_tokens", "seconds", "tok_per_s")},
                             "target_calls": counter.n, "tokens_per_target_call": round(E, 3),
                             "est_acceptance": solve_acceptance(E, g),
                             "matches_target": r["token_ids"] == base["token_ids"],
                             "first_diff_token": first_divergence(base["token_ids"], r["token_ids"]),
                             "speedup_vs_target": round(r["tok_per_s"] / base["tok_per_s"], 3)})
        return rows
    finally:
        counter.remove()
