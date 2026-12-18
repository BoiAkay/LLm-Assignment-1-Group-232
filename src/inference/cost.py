"""Serving-cost helpers for Part C Step 3 (owner: Member 4).

cost per 1M tokens = (1,000,000 / throughput in tok/s) / 3,600 x hourly rate   (roadmap / PDF formula)
Throughput = total new tokens / total generation seconds over the 10 prompts, batch size 1, after one warm-up.
"""
from __future__ import annotations

RATES_INR_PER_HOUR = {"T4": 3.50, "A100": 12.00}   # rates given in the assignment PDF


def rate_for_gpu(gpu_name: str) -> float:
    """Hourly rate (₹) for a CUDA device name such as 'Tesla T4' or 'NVIDIA A100-SXM4-40GB'."""
    for key, rate in RATES_INR_PER_HOUR.items():
        if key in gpu_name.upper():
            return rate
    raise ValueError(f"No hourly rate for GPU '{gpu_name}' (known: {list(RATES_INR_PER_HOUR)})")


def throughput(new_tokens: list[int], seconds: list[float]) -> float:
    """Total new tokens / total seconds (not the mean of per-prompt rates)."""
    total_s = sum(seconds)
    if total_s <= 0:
        raise ValueError("total seconds must be > 0")
    return sum(new_tokens) / total_s


def hours_per_1m(tok_per_s: float) -> float:
    if tok_per_s <= 0:
        raise ValueError("throughput must be > 0")
    return 1_000_000 / tok_per_s / 3600


def cost_per_1m(tok_per_s: float, rate_inr_per_hour: float) -> float:
    """₹ per 1M generated tokens at the given throughput and hourly rate."""
    return hours_per_1m(tok_per_s) * rate_inr_per_hour


def calculation_text(tok_per_s: float, rate_inr_per_hour: float) -> str:
    """The calculation shown in the cost table, e.g. '(1,000,000 / 25.00) / 3600 x 3.50 = ₹38.89'."""
    return (f"(1,000,000 / {tok_per_s:.2f}) / 3600 x {rate_inr_per_hour:.2f} = "
            f"₹{cost_per_1m(tok_per_s, rate_inr_per_hour):,.2f}")


def break_even_speed_ratio(rate_a: float = RATES_INR_PER_HOUR["A100"], rate_b: float = RATES_INR_PER_HOUR["T4"]) -> float:
    """How many times faster GPU a must be than GPU b to cost the same per token."""
    return rate_a / rate_b


def cost_table(bench_df, rate_inr_per_hour: float):
    """benchmark_results rows (config, new_tokens, seconds, peak_vram_gb) -> one row per config."""
    import pandas as pd
    rows = []
    for config, g in bench_df.groupby("config", sort=False):
        tps = throughput(g["new_tokens"].tolist(), g["seconds"].tolist())
        rows.append({"config": config, "prompts": len(g), "peak_vram_gb": round(float(g["peak_vram_gb"].max()), 3),
                     "tok_per_s": round(tps, 3), "hours_per_1m": round(hours_per_1m(tps), 4),
                     "cost_inr_per_1m": round(cost_per_1m(tps, rate_inr_per_hour), 2),
                     "calculation": calculation_text(tps, rate_inr_per_hour)})
    return pd.DataFrame(rows)
