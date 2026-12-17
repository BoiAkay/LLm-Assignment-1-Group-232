"""B3: adapter outputs, side-by-side table, automatic regression checks and the two-rater rubric table."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CRITERIA = ["correctness", "terminology", "completeness", "format"]   # same rubric and column names as Member 1's B3 cells
HALLU = "unsupported_claims"
OOD = {"id": "ood_01", "text": "What is the capital of France?"}
MAX_NEW_TOKENS = 150
DOMAIN_WORDS = ("ubuntu", "aws", "ec2", "ssh", "ufw", "systemctl", "vpn", "netplan", "windows")
CLI_START = re.compile(r"^\s*(?:\d{1,2}[.)]\s+)?(?:\$\s+)?((?:sudo|aws|systemctl|ufw|ip|ssh|ping|nslookup|dig|journalctl|netplan|ipconfig)\b.*)$", re.I)


def core_prompts(repo):
    prompts = json.loads((Path(repo) / "config" / "prompts.json").read_text(encoding="utf-8"))
    return [p for p in prompts if "B3" in p.get("used_in", [])]


def corpus_words(text):
    """Set of whole tokens (words, --flags, paths) that occur in the domain corpus."""
    words = set(re.findall(r"[\w./-]+", text.lower()))
    return words | {w.rstrip(".") for w in words}


def load_corpus(repo):
    return corpus_words("\n".join(p.read_text(encoding="utf-8") for p in sorted((Path(repo) / "data" / "domain_corpus").glob("*.txt"))))


def _free():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _saved(path, key):
    """Answers saved by an earlier run for exactly this adapter, prompts and token limit, else None."""
    if Path(path).exists():
        try:
            saved = json.loads(Path(path).read_text(encoding="utf-8"))
        except ValueError:
            return None
        return saved["data"] if saved.get("key") == key else None
    return None


def _save(path, key, data):
    import torch
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    Path(path).write_text(json.dumps({"key": key, "device": device, "data": data}, indent=1, ensure_ascii=False), encoding="utf-8")


def _need_gpu(what, allow_cpu):
    import torch
    if not (torch.cuda.is_available() or allow_cpu):
        raise RuntimeError(f"{what}: no saved answers for this adapter and these prompts, and there is no GPU. Run it once on a GPU runtime, "
                           "or pass allow_cpu=True (slow, not NF4, so the answers will differ).")


def adapter_outputs(repo, adapter_dir=None, max_new_tokens=MAX_NEW_TOKENS, model_id=None, force=False, allow_cpu=False):
    """Greedy answers of adapter B and of the NF4 base (adapter switched off) for p01-p03 and the out-of-domain question.

    The answers are saved in results/b3_generated_rows.json; a later call (also on a CPU runtime) loads them instead of the model."""
    from src.training.load_model import MODEL_ID, load_model, load_tokenizer, run_generation
    repo, model_id = Path(repo), model_id or MODEL_ID
    adapter_dir = Path(adapter_dir or repo / "adapters" / "adapter_B")
    prompts = core_prompts(repo) + [OOD]
    key = {"model_id": str(model_id), "max_new_tokens": max_new_tokens, "prompts": {p["id"]: p["text"] for p in prompts},
           "adapter_sha256": hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()}
    cache = repo / "results" / "b3_generated_rows.json"
    saved = None if force else _saved(cache, key)
    if saved is not None:
        print(f"Loaded {len(saved)} saved answers from {cache.name}; no model was loaded.")
        return saved
    _need_gpu("adapter_outputs", allow_cpu)
    tok, model, rows = load_tokenizer(model_id), load_model(model_id, "adapter", adapter_dir), []
    for p in prompts:
        a = run_generation(model, tok, p["text"], max_new_tokens)
        with model.disable_adapter():
            b = run_generation(model, tok, p["text"], max_new_tokens)
        rows.append({"prompt_id": p["id"], "prompt": p["text"], "adapter_output": a["text"], "new_tokens": a["new_tokens"],
                     "tokens_per_sec": a["tokens_per_sec"], "base_nf4_output": b["text"], "base_nf4_new_tokens": b["new_tokens"]})
    del model
    _free()
    _save(cache, key, rows)
    return rows


def quick_read(repo, runs, top_k=2, max_new_tokens=MAX_NEW_TOKENS, force=False, allow_cpu=False):
    """Answers to p01-p03 from the best sweep runs, so the eval-loss ranking can be confirmed by reading them (saved in results/b2_quick_read.json)."""
    from src.training.load_model import load_model, load_tokenizer, run_generation
    from src.training.train_qlora import rank_key
    repo, out = Path(repo), {}
    top = sorted(runs, key=rank_key)[:top_k]
    key = {"max_new_tokens": max_new_tokens, "prompts": {p["id"]: p["text"] for p in core_prompts(repo)},
           "runs": {r["run_id"]: [str(r["config"]["model_id"]), round(r["adapter_nll"], 6)] for r in top}}
    cache = repo / "results" / "b2_quick_read.json"
    saved = None if force else _saved(cache, key)
    if saved is not None:
        print(f"Loaded saved answers of {len(saved)} runs from {cache.name}; no model was loaded.")
        return saved
    _need_gpu("quick_read", allow_cpu)
    for r in top:
        model_id = r["config"]["model_id"]
        tok, model = load_tokenizer(model_id), load_model(model_id, "adapter", repo / r["adapter_dir"])
        out[r["run_id"]] = [{"prompt_id": p["id"], **run_generation(model, tok, p["text"], max_new_tokens)} for p in core_prompts(repo)]
        del model
        _free()
    _save(cache, key, out)
    return out


def commands_in(text):
    found = [m.strip() for m in re.findall(r"`+([^`\n]+)`+", text)]
    found += [m.group(1).strip() for ln in text.splitlines() if (m := CLI_START.match(ln))]
    return list(dict.fromkeys(found))


def unsupported_commands(text, words):
    """Commands whose first word, --flags or absolute paths never occur in the domain corpus (a pointer, not the human count)."""
    bad = []
    for cmd in commands_in(text):
        low = re.sub(r"<[^>]*>|\[[^\]]*\]", " ", cmd).lower()
        tokens = re.findall(r"--[a-z0-9][a-z0-9-]*|/(?:etc|var|usr|dev|opt|home|tmp|proc)/[\w./-]*", low) + low.split()[:1]
        if any(t.rstrip(".,;:") not in words for t in tokens):
            bad.append(cmd)
    return bad


def auto_checks(text, new_tokens, vocab, limit=MAX_NEW_TOKENS):
    toks = text.lower().split()
    grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return {"hit_limit": bool(new_tokens is not None and new_tokens >= limit),
            "repeat_ratio": round(1 - len(set(grams)) / len(grams), 3) if grams else 0.0,
            "numbered_steps": len(re.findall(r"(?m)^\s*\d{1,2}[.)]\s+\S", text)),
            "commands": len(commands_in(text)), "unsupported_commands": len(unsupported_commands(text, vocab)),
            "domain_words": sum(w in text.lower() for w in DOMAIN_WORDS)}


def export_handoff(repo, rows):
    """Write adapter_outputs.csv and the two JSON files Member 1's B3.1 reads; return the side-by-side table with automatic checks."""
    repo = Path(repo)
    res = repo / "results"
    ad = pd.DataFrame(rows)
    ad[["prompt_id", "prompt", "adapter_output", "new_tokens"]].to_csv(res / "adapter_outputs.csv", index=False)
    core = ad[ad.prompt_id != OOD["id"]]
    (res / "b3_adapted_outputs.json").write_text(json.dumps(
        [{"prompt_id": r.prompt_id, "response": r.adapter_output} for r in core.itertuples()], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    base = pd.read_csv(res / "baseline_outputs.csv")
    (res / "b3_baseline_outputs.json").write_text(json.dumps(
        {"stage": "B3_baseline_from_member2", "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
         "generation_config": {"do_sample": False, "num_beams": 1, "max_new_tokens": MAX_NEW_TOKENS},
         "results": [{"prompt_id": r.prompt_id, "prompt_text": r.prompt, "response": r.output, "completion_tokens": int(r.new_tokens)}
                     for r in base.itertuples()]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    side = ad.merge(base[["prompt_id", "output", "new_tokens"]].rename(columns={"output": "baseline_output", "new_tokens": "baseline_new_tokens"}),
                    on="prompt_id", how="left")
    corpus = load_corpus(repo)
    for name, text_col, tok_col in (("baseline", "baseline_output", "baseline_new_tokens"), ("adapter", "adapter_output", "new_tokens"),
                                    ("base_nf4", "base_nf4_output", "base_nf4_new_tokens")):
        checks = [auto_checks(t, n, corpus) if isinstance(t, str) else {} for t, n in zip(side[text_col], side[tok_col])]
        side = side.join(pd.DataFrame(checks, index=side.index).add_prefix(f"{name}_"))
    side.to_csv(res / "b3_side_by_side.csv", index=False)
    return side


def read_ratings(path):
    """Validated rubric sheet -> (scores 1-5, unsupported-claim counts); the error names the cells still to fill."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index(["prompt_id", "label"])
    cols = CRITERIA + [HALLU]
    blank = [f"{p}_{lab}:{c}" for (p, lab), row in d[cols].iterrows() for c in cols if not row[c].strip()]
    assert not blank, f"{Path(path).name}: blank cells {blank}"
    assert d[CRITERIA].apply(lambda s: s.str.strip().isin(list("12345"))).all().all(), f"{Path(path).name}: rubric scores must be whole numbers 1-5"
    assert d[HALLU].str.strip().str.fullmatch(r"\d+").all(), f"{Path(path).name}: {HALLU} must be a whole number, 0 or more"
    return d[CRITERIA].astype(int).sort_index(), d[HALLU].astype(int).sort_index()


def agreement(r1, r2, k=5):
    a, b = r1.to_numpy().ravel(), r2.to_numpy().ravel()
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[x - 1, y - 1] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)])
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    kappa = float("nan") if (w * exp).sum() == 0 else float(1 - (w * obs).sum() / (w * exp).sum())
    return {"ratings": len(a), "exact": float((a == b).mean()), "within_1": float((np.abs(a - b) <= 1).mean()), "kappa": kappa}


def final_table(repo, sheets=("b3_ratings_rater1.csv", "b3_ratings_rater2.csv"), names=("rater 1", "rater 2")):
    """Average of the two raters per prompt and model, joined to the side-by-side outputs; returns (table, overall, discussion text)."""
    repo = Path(repo)
    res = repo / "results"
    key = json.loads((res / "b3_blind_key.json").read_text(encoding="utf-8"))
    (r1, h1), (r2, h2) = read_ratings(res / sheets[0]), read_ratings(res / sheets[1])
    assert r1.index.equals(r2.index), "the two sheets have different rows"
    long = ((r1 + r2) / 2).assign(**{HALLU: (h1 + h2) / 2})
    long["model"] = [key[f"{p}_{lab}"] for p, lab in long.index]
    per = long.groupby([long.index.get_level_values(0), "model"]).mean().unstack("model")
    per.columns = [f"{m}_{c}" for c, m in per.columns]
    per.index.name = "prompt_id"
    overall = long.groupby("model").mean()
    side = pd.read_csv(res / "b3_side_by_side.csv")
    table = side[side.prompt_id.isin(per.index)].merge(per.reset_index(), on="prompt_id")
    table.to_csv(res / "b3_final_table.csv", index=False)
    ag = agreement(r1, r2)
    core = side[side.prompt_id.isin(per.index)]
    lines = ["B3 discussion (draft computed from the scores; edit it, then keep it with the table)", ""]
    for c in CRITERIA:
        d = overall.loc["adapted", c] - overall.loc["base", c]
        lines.append(f"- {c}: adapter {overall.loc['adapted', c]:.2f} vs baseline {overall.loc['base', c]:.2f} ({d:+.2f}, mean of both raters over {len(per)} prompts).")
    lines.append(f"- hallucination: {overall.loc['adapted', HALLU]:.2f} unsupported claims per adapter answer vs {overall.loc['base', HALLU]:.2f} per baseline answer.")
    worse = [p for p in per.index if sum(per.loc[p, f"adapted_{c}"] for c in CRITERIA) < sum(per.loc[p, f"base_{c}"] for c in CRITERIA)]
    lines.append(f"- regressions (adapter total below baseline): {', '.join(worse) if worse else 'none'}.")
    lines.append(f"- 150-token limit hit: baseline {int(core.baseline_hit_limit.sum())} of {len(core)}, adapter {int(core.adapter_hit_limit.sum())} of {len(core)}; "
                 f"repeat ratio baseline {core.baseline_repeat_ratio.mean():.2f}, adapter {core.adapter_repeat_ratio.mean():.2f}; "
                 f"commands not found in the corpus: baseline {int(core.baseline_unsupported_commands.sum())}, adapter {int(core.adapter_unsupported_commands.sum())}.")
    ood = side[side.prompt_id == OOD["id"]]
    if len(ood):
        o = ood.iloc[0]
        lines.append(f"- out-of-domain ({OOD['text']!r}): adapter answered {o.adapter_output[:120]!r}; NF4 base answered {o.base_nf4_output[:120]!r}; "
                     f"adapter repeat ratio {o.adapter_repeat_ratio:.2f}, domain words {int(o.adapter_domain_words)} vs base {int(o.base_nf4_domain_words)}.")
    lines.append(f"- agreement of {names[0]} and {names[1]}: exact {ag['exact']:.0%}, within 1 point {ag['within_1']:.0%}, quadratic kappa {ag['kappa']:.2f} over {ag['ratings']} ratings (3 prompts: unstable).")
    text = "\n".join(lines) + "\n"
    (res / "b3_discussion.txt").write_text(text, encoding="utf-8")
    return table, overall, text
