"""Unit tests for src/inference/cost.py (worked example from the roadmap). Run: python -m pytest tests/test_cost.py -q"""
import math

import pandas as pd
import pytest

from src.inference.cost import (break_even_speed_ratio, calculation_text, cost_per_1m, cost_table, hours_per_1m,
                                 rate_for_gpu, throughput)


def test_roadmap_example_t4():
    assert math.isclose(hours_per_1m(25), 11.1111, rel_tol=1e-4)
    assert round(cost_per_1m(25, 3.50), 2) == 38.89


def test_roadmap_example_a100_same_throughput():
    assert round(cost_per_1m(25, 12.00), 2) == 133.33


def test_slower_4bit_costs_more():
    assert round(cost_per_1m(18, 3.50), 2) == 54.01


def test_break_even_ratio():
    assert round(break_even_speed_ratio(), 2) == 3.43


def test_throughput_is_total_tokens_over_total_seconds():
    # per-prompt rates are 15 and 30 tok/s (mean 22.5), but the aggregate is 300 tokens / 15 s = 20 tok/s
    assert throughput([150, 150], [10.0, 5.0]) == 20.0


def test_rate_lookup():
    assert rate_for_gpu("Tesla T4") == 3.50
    assert rate_for_gpu("NVIDIA A100-SXM4-40GB") == 12.00
    with pytest.raises(ValueError):
        rate_for_gpu("NVIDIA L4")


def test_calculation_text():
    assert calculation_text(25, 3.50) == "(1,000,000 / 25.00) / 3600 x 3.50 = ₹38.89"


def test_cost_table_one_row_per_config():
    df = pd.DataFrame({"config": ["bf16"] * 2 + ["nf4"] * 2, "new_tokens": [150, 150, 150, 150],
                       "seconds": [6.0, 6.0, 10.0, 5.0], "peak_vram_gb": [3.1, 3.2, 1.4, 1.5]})
    t = cost_table(df, 3.50)
    assert list(t.config) == ["bf16", "nf4"]
    assert t.loc[0, "tok_per_s"] == 25.0 and t.loc[0, "cost_inr_per_1m"] == 38.89
    assert t.loc[1, "tok_per_s"] == 20.0 and t.loc[1, "peak_vram_gb"] == 1.5
