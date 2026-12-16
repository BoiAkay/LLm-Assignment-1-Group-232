"""Member 2 checks on CPU with a tiny random model: assistant-only masking, sweep and publish, resume, B3 hand-off and final table."""
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from src.training import b3_eval, load_model as lm, train_qlora as tq  # noqa: E402
from src.training.chat_format import IGNORE, encode_pair  # noqa: E402

PAIRS = [{"instruction": f"How do I fix problem number {i} when SSH to my Ubuntu server fails?",
          "response": f"1. Run `sudo systemctl status ssh` for case {i}.\n2. Run `sudo ufw allow 22/tcp`.\n3. Check /etc/ssh/sshd_config."}
         for i in range(16)]
CORPUS = "sudo systemctl status ssh\nsudo ufw allow 22/tcp\n/etc/ssh/sshd_config --verbose\n"


@pytest.fixture(scope="module")
def tok():
    for model_id in (lm.MODEL_ID, "Qwen/Qwen2.5-3B-Instruct"):
        try:
            return lm.load_tokenizer(model_id)
        except Exception:
            continue
    pytest.skip("Qwen tokenizer is not available")


@pytest.fixture(scope="module")
def tiny_dir(tok, tmp_path_factory):
    """A saved random Qwen2 with the real tokenizer, so load_tokenizer and load_model run unpatched."""
    path = tmp_path_factory.mktemp("tiny_qwen")
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=512, eos_token_id=tok.eos_token_id)).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def make_repo(root, n_train=12, n_eval=4):
    for d in ("data/instruction", "data/domain_corpus", "results", "config"):
        (root / d).mkdir(parents=True, exist_ok=True)
    jsonl = lambda rows: "".join(json.dumps(r) + "\n" for r in rows)
    (root / "data/instruction/train.jsonl").write_text(jsonl(PAIRS[:n_train]), encoding="utf-8")
    (root / "data/instruction/eval.jsonl").write_text(jsonl(PAIRS[n_train:n_train + n_eval]), encoding="utf-8")
    (root / "results/b1_dataset_stats.json").write_text(json.dumps({"train": n_train, "eval": n_eval}), encoding="utf-8")
    (root / "data/domain_corpus/ubuntu_01.txt").write_text(CORPUS, encoding="utf-8")
    prompts = [{"id": f"p0{i}", "text": f"Question {i}: SSH to Ubuntu fails with connection refused?", "topic": "t", "used_in": ["A2", "B3"]} for i in (1, 2, 3)]
    (root / "config/prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
    pd.DataFrame({"prompt_id": ["p01", "p02", "p03"], "prompt": [p["text"] for p in prompts], "output": ["Generic advice."] * 3,
                  "new_tokens": [150, 150, 40]}).to_csv(root / "results/baseline_outputs.csv", index=False)
    return root


def small(model_id, **kw):
    return tq.TrainConfig(**{**dict(model_id=model_id, batch_size=2, grad_accum=2, max_length=192, lora_r=4, lora_alpha=8, logging_steps=1), **kw})


def test_assistant_only_labels(tok):
    enc = encode_pair(tok, "Why does SSH fail?", "1. Check sshd.\n2. Check ufw.", max_length=512)
    keep = [t for t in enc["labels"] if t != IGNORE]
    masked = len(enc["labels"]) - len(keep)
    assert tok.decode(keep) == "1. Check sshd.\n2. Check ufw.<|im_end|>"
    assert enc["labels"][:masked] == [IGNORE] * masked and enc["input_ids"][masked:] == keep
    assert tok.decode(enc["input_ids"][:masked]).endswith("<|im_start|>assistant\n")
    assert encode_pair(tok, "q " * 50, "a " * 50, max_length=20)["truncated"]


def test_dataset_guard(tmp_path):
    repo = make_repo(tmp_path)
    assert tq.dataset_info(repo)["train"] == 12
    (repo / "results/b1_dataset_stats.json").write_text(json.dumps({"train": 280, "eval": 71}), encoding="utf-8")
    with pytest.raises(AssertionError, match="pull the final dataset"):
        tq.dataset_info(repo)
    (repo / "results/b1_dataset_stats.json").unlink()
    (repo / "data/instruction/eval.jsonl").write_text(json.dumps(PAIRS[0]) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="share instructions"):
        tq.dataset_info(repo)


def test_sweep_publish_resume(tmp_path, tiny_dir):
    repo, cfg = make_repo(tmp_path), small(tiny_dir)
    runs = tq.sweep(repo, lrs=(1e-3, 2e-3), epochs=(1, 2), base=cfg)
    assert [r["run_id"] for r in runs] == ["lr1e-03_ep1", "lr1e-03_ep2", "lr2e-03_ep1", "lr2e-03_ep2"]
    for r in runs:
        assert r["steps"] == math.ceil(12 / 4) * r["config"]["epochs"]
        assert (repo / r["adapter_dir"] / "adapter_config.json").exists()
        assert not (repo / "adapters/sweep" / r["run_id"] / "checkpoints").exists()
        assert 0 < r["adapter_nll"] < 20 and r["adapter_nll"] != r["base_nll"] and r["trainable_params"] > 0
        assert len([x for x in r["log"] if "eval_loss" in x]) == r["config"]["epochs"]
        assert all("gpu_gb" in x and "elapsed_s" in x for x in r["log"])
    best = tq.select_and_publish(repo, runs)
    res = repo / "results"
    table = pd.read_csv(res / "b2_hyperparameter_table.csv")
    assert len(table) == 4 and table.selected.sum() == 1 and bool(table.iloc[0].selected) and table.iloc[0].run_id == best["run_id"]
    rec = json.loads((res / "training_args.json").read_text(encoding="utf-8"))
    assert rec["dataset"]["train"] == 12 and rec["hyperparameters"]["learning_rate"] == best["config"]["lr"] and len(rec["sweep"]) == 4
    assert (repo / "adapters/adapter_B/adapter_model.safetensors").exists()
    assert pd.read_csv(res / "b2_heldout_loss.csv").shape[0] == 2
    assert all((res / f).stat().st_size > 5000 for f in ("loss_curve.png", "b2_sweep_curves.png"))
    forced = tq.select_and_publish(repo, runs, chosen="lr1e-03_ep1")
    assert forced["run_id"] == "lr1e-03_ep1" and json.loads((res / "training_args.json").read_text())["chosen_by_hand"]

    stamp = (repo / "adapters/sweep/lr1e-03_ep1/run_summary.json").stat().st_mtime_ns
    again = tq.sweep(repo, lrs=(1e-3, 2e-3), epochs=(1, 2), base=cfg)
    assert stamp == (repo / "adapters/sweep/lr1e-03_ep1/run_summary.json").stat().st_mtime_ns
    assert [r["adapter_nll"] for r in again] == [r["adapter_nll"] for r in runs]
    changed = tq.train(small(tiny_dir, lr=1e-3, epochs=1, lora_r=8), repo)
    assert changed["config"]["lora_r"] == 8


def test_b3_handoff_and_final_table(tmp_path, tiny_dir):
    repo = make_repo(tmp_path)
    runs = [tq.train(small(tiny_dir, epochs=1), repo)]
    tq.select_and_publish(repo, runs)
    assert b3_eval.quick_read(repo, runs, top_k=1, max_new_tokens=4)[runs[0]["run_id"]][0]["new_tokens"] <= 4
    rows = b3_eval.adapter_outputs(repo, max_new_tokens=6, model_id=tiny_dir)
    assert [r["prompt_id"] for r in rows] == ["p01", "p02", "p03", "ood_01"]
    side = b3_eval.export_handoff(repo, rows)
    res = repo / "results"
    adapted = json.loads((res / "b3_adapted_outputs.json").read_text(encoding="utf-8"))
    assert [set(a) for a in adapted] == [{"prompt_id", "response"}] * 3
    base = json.loads((res / "b3_baseline_outputs.json").read_text(encoding="utf-8"))
    assert base["generation_config"]["max_new_tokens"] == 150 and {"prompt_id", "prompt_text", "response", "completion_tokens"} <= set(base["results"][0])
    assert side.loc[side.prompt_id == "ood_01", "baseline_output"].isna().all() and "adapter_repeat_ratio" in side
    assert list(pd.read_csv(res / "adapter_outputs.csv").columns) == ["prompt_id", "prompt", "adapter_output", "new_tokens"]

    key = {"p01_A": "base", "p01_B": "adapted", "p02_A": "adapted", "p02_B": "base", "p03_A": "base", "p03_B": "adapted"}
    (res / "b3_blind_key.json").write_text(json.dumps(key), encoding="utf-8")

    def sheet(path, base_score, adapted_score, base_h, adapted_h):
        pd.DataFrame([{"prompt_id": k[:3], "label": k[4], "question": "q", "response": "r",
                       **{c: str(adapted_score if m == "adapted" else base_score) for c in b3_eval.CRITERIA},
                       b3_eval.HALLU: str(adapted_h if m == "adapted" else base_h), "note": ""} for k, m in key.items()]).to_csv(path, index=False)
    sheet(res / "b3_ratings_rater1.csv", 2, 4, 2, 0)
    blank = pd.read_csv(res / "b3_ratings_rater1.csv", dtype=str, keep_default_na=False)
    blank.loc[0, "format"] = ""
    blank.to_csv(res / "b3_ratings_blank_test.csv", index=False)
    with pytest.raises(AssertionError, match="blank cells"):
        b3_eval.read_ratings(res / "b3_ratings_blank_test.csv")
    sheet(res / "b3_ratings_rater2.csv", 3, 5, 4, 1)
    table, overall, text = b3_eval.final_table(repo)
    assert overall.loc["adapted", "correctness"] == 4.5 and overall.loc["base", "correctness"] == 2.5
    assert overall.loc["base", b3_eval.HALLU] == 3.0 and overall.loc["adapted", b3_eval.HALLU] == 0.5
    assert len(table) == 3 and (table.adapted_correctness == 4.5).all() and "(+2.00," in text and "regressions (adapter total below baseline): none" in text
    assert (res / "b3_final_table.csv").exists() and (res / "b3_discussion.txt").exists()


def test_auto_checks():
    text = "1. Run `sudo systemctl status ssh`.\n2. Run `sudo netfoo --bogus-flag`.\n3. Then try `ufw-nonexistent`."
    chk = b3_eval.auto_checks(text, 150, b3_eval.corpus_words(CORPUS))
    assert chk["hit_limit"] and chk["numbered_steps"] == 3 and chk["unsupported_commands"] == 2
    assert b3_eval.auto_checks("go to the router and reset it now " * 6, 10, b3_eval.corpus_words(CORPUS))["repeat_ratio"] > 0.5
