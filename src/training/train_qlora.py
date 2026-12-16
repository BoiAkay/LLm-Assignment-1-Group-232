"""Standalone QLoRA training of adapter B: assistant-only loss, epoch checkpoints with resume, hyperparameter sweep.

From the repo root:  python -m src.training.train_qlora --sweep        (LR 1e-4 / 2e-4 x 2 / 3 epochs, then publish the best run)
                     python -m src.training.train_qlora --lr 2e-4 --epochs 3
"""
import argparse
import gc
import hashlib
import importlib.metadata as md
import inspect
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

if __package__ in (None, ""):                                   # started as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch
from matplotlib.figure import Figure
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from src.training.chat_format import Collator, PairDataset, load_pairs
from src.training.load_model import MODEL_ID, compute_dtype, load_model, load_tokenizer

SWEEP_LRS, SWEEP_EPOCHS = (1e-4, 2e-4), (2, 3)
_ARGS = inspect.signature(TrainingArguments.__init__).parameters
EVAL_KEY = "eval_strategy" if "eval_strategy" in _ARGS else "evaluation_strategy"
CKPT_KEY = "activation_checkpointing" if "activation_checkpointing" in _ARGS else "gradient_checkpointing"


@dataclass(frozen=True)
class TrainConfig:
    model_id: str = MODEL_ID
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 4
    max_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = ("q_proj", "v_proj")
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 0.3
    scheduler: str = "cosine"
    seed: int = 42
    logging_steps: int = 2


def cfg_dict(cfg):
    return json.loads(json.dumps(asdict(cfg)))


def run_dir(repo, cfg):
    return Path(repo) / "adapters" / "sweep" / f"lr{cfg.lr:.0e}_ep{cfg.epochs}"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def dataset_info(repo):
    """Counts and hashes of the train/eval files; refuses files that disagree with the frozen B1 statistics."""
    d, stats = Path(repo) / "data" / "instruction", Path(repo) / "results" / "b1_dataset_stats.json"
    tr, ev = load_pairs(d / "train.jsonl"), load_pairs(d / "eval.jsonl")
    assert not {r["instruction"] for r in tr} & {r["instruction"] for r in ev}, "train and eval share instructions"
    info = {"train": len(tr), "eval": len(ev), "train_sha256": _sha(d / "train.jsonl"), "eval_sha256": _sha(d / "eval.jsonl")}
    if stats.exists():
        s = json.loads(stats.read_text(encoding="utf-8"))
        assert (s["train"], s["eval"]) == (info["train"], info["eval"]), (
            f"train/eval files are {info['train']}/{info['eval']} but b1_dataset_stats.json says {s['train']}/{s['eval']}: pull the final dataset")
    return info


def env_info():
    versions = {}
    for pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return versions


class LogCallback(TrainerCallback):
    """Loss, eval loss, learning rate, peak GPU memory and wall time at every log event."""

    def __init__(self):
        self.rows, self.t0 = [], time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        row = {k: logs[k] for k in ("loss", "eval_loss", "learning_rate", "grad_norm") if logs and k in logs}
        if row:
            row.update(step=state.global_step, epoch=round(state.epoch or 0.0, 3), elapsed_s=round(time.time() - self.t0, 1),
                       gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0)
            self.rows.append(row)


def attach_lora(model, cfg):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if getattr(model, "hf_quantizer", None) is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    set_seed(cfg.seed)
    return get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                            target_modules=list(cfg.target_modules), bias="none", task_type="CAUSAL_LM"))


@torch.no_grad()
def evaluate_loss(model, items, pad_id, batch_size=2):
    """Token-weighted mean negative log-likelihood on answer tokens; perplexity = exp(nll)."""
    model.eval()
    collate, total, count = Collator(pad_id), 0.0, 0
    for i in range(0, len(items), batch_size):
        b = {k: v.to(model.device) for k, v in collate(items[i:i + batch_size]).items()}
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits[:, :-1]
        target = b["labels"][:, 1:]
        keep = target != -100
        total += torch.nn.functional.cross_entropy(logits[keep].float(), target[keep], reduction="sum").item()
        count += int(keep.sum())
    return {"nll": total / count, "perplexity": math.exp(total / count), "tokens": count}


def make_args(cfg, out_dir, n_train):
    cuda = torch.cuda.is_available()
    total_steps = math.ceil(n_train / (cfg.batch_size * cfg.grad_accum)) * cfg.epochs
    kw = dict(output_dir=str(out_dir / "checkpoints"), per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
              gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.lr, num_train_epochs=cfg.epochs, lr_scheduler_type=cfg.scheduler,
              warmup_steps=max(1, round(cfg.warmup_frac * total_steps)), weight_decay=cfg.weight_decay, max_grad_norm=cfg.max_grad_norm,
              optim="paged_adamw_8bit" if cuda else "adamw_torch", fp16=cuda and compute_dtype() == torch.float16,
              bf16=cuda and compute_dtype() == torch.bfloat16, logging_steps=cfg.logging_steps, logging_first_step=True, save_strategy="epoch", save_total_limit=1, seed=cfg.seed, data_seed=cfg.seed, report_to="none",
              remove_unused_columns=False, dataloader_pin_memory=cuda, **{EVAL_KEY: "epoch"})
    if cuda:
        kw[CKPT_KEY], kw[f"{CKPT_KEY}_kwargs"] = True, {"use_reentrant": False}
    return TrainingArguments(**kw)


def train(cfg, repo, out_dir=None):
    """One QLoRA run. A finished run (run_summary.json, same config and dataset) is returned as is; an interrupted run resumes."""
    repo, out_dir = Path(repo), Path(out_dir or run_dir(repo, cfg))
    info, summary_path = dataset_info(repo), out_dir / "run_summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if old["config"] == cfg_dict(cfg) and old["dataset"] == info:
            print(f"[skip] {old['run_id']} is finished (eval NLL {old['adapter_nll']:.4f})")
            return old
        print(f"[redo] {out_dir.name}: config or dataset changed since the finished run")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    tok = load_tokenizer(cfg.model_id)
    train_ds = PairDataset(tok, load_pairs(repo / "data/instruction/train.jsonl"), cfg.max_length)
    eval_ds = PairDataset(tok, load_pairs(repo / "data/instruction/eval.jsonl"), cfg.max_length)
    model = attach_lora(load_model(cfg.model_id, "nf4"), cfg)
    model.config.use_cache = False
    args, log = make_args(cfg, out_dir, len(train_ds)), LogCallback()
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=Collator(tok.pad_token_id), callbacks=[log])
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    last = get_last_checkpoint(str(out_dir / "checkpoints")) if (out_dir / "checkpoints").exists() else None
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    train_s = time.time() - t0
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else 0.0

    model.config.use_cache = True
    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    adapter = evaluate_loss(model, eval_ds.items, tok.pad_token_id)
    with model.disable_adapter():
        base = evaluate_loss(model, eval_ds.items, tok.pad_token_id)
    trainable, total = model.get_nb_trainable_parameters()
    evals = [r["eval_loss"] for r in log.rows if "eval_loss" in r]
    summary = {"run_id": out_dir.name, "config": cfg_dict(cfg), "dataset": info, "steps": trainer.state.global_step,
               "resumed_from": last, "trainable_params": trainable, "total_params": total,
               "trainable_pct": round(100 * trainable / total, 3), "train_runtime_s": round(train_s, 1), "peak_gpu_gb": peak,
               "quantized": cuda, "compute_dtype": str(compute_dtype()).replace("torch.", ""),
               "train_loss_mean": result.training_loss, "trainer_eval_loss_by_epoch": [round(x, 4) for x in evals],
               "adapter_nll": adapter["nll"], "adapter_perplexity": adapter["perplexity"], "base_nll": base["nll"],
               "base_perplexity": base["perplexity"], "eval_tokens": adapter["tokens"], "truncated_train": train_ds.n_truncated,
               "truncated_eval": eval_ds.n_truncated, "adapter_dir": str((out_dir / "adapter").relative_to(repo)),
               "training_args": args.to_dict(), "env": env_info(), "log": log.rows}
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    del trainer, model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return summary


def sweep(repo, lrs=SWEEP_LRS, epochs=SWEEP_EPOCHS, base=None):
    base = base or TrainConfig()
    return [train(replace(base, lr=lr, epochs=ep), repo) for lr in lrs for ep in epochs]


def finished_runs(repo):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(repo) / "adapters" / "sweep").glob("*/run_summary.json"))]


def rank_key(r):
    """Lowest held-out NLL wins; a tie within 0.001 goes to fewer epochs, then the smaller learning rate."""
    return round(r["adapter_nll"], 3), r["config"]["epochs"], r["config"]["lr"]


def table_row(r, selected):
    c, a = r["config"], r["training_args"]
    return {"run_id": r["run_id"], "lr": c["lr"], "epochs": c["epochs"], "batch": c["batch_size"], "grad_accum": c["grad_accum"],
            "effective_batch": c["batch_size"] * c["grad_accum"], "max_length": c["max_length"], "lora_r": c["lora_r"],
            "lora_alpha": c["lora_alpha"], "lora_dropout": c["lora_dropout"], "target_modules": "+".join(c["target_modules"]),
            "warmup_steps": a.get("warmup_steps"), "scheduler": c["scheduler"], "optim": a.get("optim"), "weight_decay": c["weight_decay"],
            "max_grad_norm": c["max_grad_norm"], "seed": c["seed"], "steps": r["steps"], "trainable_params": r["trainable_params"],
            "train_loss": round(r["train_loss_mean"], 4), "eval_nll": round(r["adapter_nll"], 4), "perplexity": round(r["adapter_perplexity"], 2),
            "base_nll": round(r["base_nll"], 4), "runtime_min": round(r["train_runtime_s"] / 60, 1), "peak_gpu_gb": r["peak_gpu_gb"], "selected": selected}


def plot_runs(runs, path, title):
    fig = Figure(figsize=(7.5, 4.2))
    ax = fig.subplots()
    for r in runs:
        tr = [(x["step"], x["loss"]) for x in r["log"] if "loss" in x]
        ev = [(x["step"], x["eval_loss"]) for x in r["log"] if "eval_loss" in x]
        color = ax.plot(*zip(*tr), alpha=0.85, label=f"{r['run_id']} train")[0].get_color() if tr else None
        if ev:
            ax.plot(*zip(*ev), marker="o", ls="--", color=color, label=f"{r['run_id']} eval")
    ax.set(xlabel="optimizer step", ylabel="loss", title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def select_and_publish(repo, runs, chosen=None):
    """Pick the run (lowest held-out NLL unless `chosen` is a run id), copy its adapter to adapters/adapter_B and write the B2 records."""
    repo = Path(repo)
    res = repo / "results"
    res.mkdir(exist_ok=True)
    best = next(r for r in runs if r["run_id"] == chosen) if chosen else min(runs, key=rank_key)
    table = pd.DataFrame([table_row(r, r["run_id"] == best["run_id"]) for r in sorted(runs, key=rank_key)])
    table.to_csv(res / "b2_hyperparameter_table.csv", index=False)
    pd.DataFrame([{"model": "base (NF4, adapter off)", "nll": best["base_nll"], "perplexity": best["base_perplexity"]},
                  {"model": f"adapter B ({best['run_id']})", "nll": best["adapter_nll"], "perplexity": best["adapter_perplexity"]}]
                 ).assign(eval_pairs=best["dataset"]["eval"], answer_tokens=best["eval_tokens"]).to_csv(res / "b2_heldout_loss.csv", index=False)
    c = best["config"]
    record = {"selected_run": best["run_id"], "selection_rule": "lowest token-weighted held-out NLL; ties prefer fewer epochs",
              "chosen_by_hand": bool(chosen), "base_model": c["model_id"],
              "quantization": {"type": "nf4" if best["quantized"] else "none", "double_quant": best["quantized"], "compute_dtype": best["compute_dtype"]},
              "chat_format": "Qwen chat template, one user turn; loss on the answer and <|im_end|> only",
              "adapter_config": {"r": c["lora_r"], "alpha": c["lora_alpha"], "dropout": c["lora_dropout"], "target_modules": c["target_modules"],
                                 "trainable_params": best["trainable_params"], "trainable_pct": best["trainable_pct"]},
              "hyperparameters": {**c, **best["training_args"]}, "dataset": best["dataset"],
              "heldout": {"base_nll": best["base_nll"], "adapter_nll": best["adapter_nll"], "adapter_perplexity": best["adapter_perplexity"],
                          "base_perplexity": best["base_perplexity"], "eval_tokens": best["eval_tokens"]},
              "train_runtime_s": best["train_runtime_s"], "peak_gpu_gb": best["peak_gpu_gb"], "env": best["env"],
              "sweep": table.to_dict("records")}
    (res / "training_args.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    plot_runs([best], res / "loss_curve.png", f"Adapter B ({best['run_id']}): train and eval loss")
    plot_runs(runs, res / "b2_sweep_curves.png", "Hyperparameter sweep")
    shutil.copytree(repo / best["adapter_dir"], repo / "adapters" / "adapter_B", dirs_exist_ok=True)
    shutil.copy2(res / "training_args.json", repo / "adapters" / "adapter_B" / "training_args.json")     # roadmap: adapter_B holds the PEFT files plus training_args.json
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    runs = sweep(repo) if a.sweep else [train(TrainConfig(lr=a.lr, epochs=a.epochs), repo)]
    best = select_and_publish(repo, runs)
    print(f"selected {best['run_id']}: held-out NLL {best['adapter_nll']:.4f} (perplexity {best['adapter_perplexity']:.2f}) vs base {best['base_nll']:.4f}")


if __name__ == "__main__":
    main()
