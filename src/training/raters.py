"""B3 rubric scores from two raters, the final table and the written analysis.

Rater 1 (rule rater) scores against the answer key in b3_key.py and the domain corpus, with no model:
  correctness  = share of the answer's commands whose every token occurs in the corpus (3 when there is no command to check)
  terminology  = share of the key terms the answer uses
  completeness = share of the key points the answer covers
  format       = number of numbered steps
Rater 2 (LLM judge): Qwen2.5-3B-Instruct reads the answer next to the key points and replies with the four scores.
unsupported_claims is the strict command check below, for both raters. The team's own sheets b3_ratings_rater1/2.csv are used instead
when both are complete, and are never overwritten here.
"""
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

from src.training import b3_eval
from src.training.b3_eval import CRITERIA, HALLU, OOD
from src.training.b3_key import KEY

JUDGE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
RULE_SHEET, JUDGE_SHEET = "b3_ratings_auto_rule.csv", "b3_ratings_auto_judge.csv"
TEAM_SHEETS = ("b3_ratings_rater1.csv", "b3_ratings_rater2.csv")
SHEET_COLS = ["prompt_id", "label", "question", "response", *CRITERIA, HALLU, "note"]
SEED = 42
STEP = re.compile(r"(?mi)^\s*(?:#{1,4}\s*)?(?:\*\*)?(?:\d{1,2}[.)]\s+\S|step\s*\d{1,2}\b)")
SKIP = re.compile(r"[\d@*{}\\~=]|^[^\w/-]+$|(?i:path/to|your|example|my-|myserver)")


def scale(x, lo, hi):
    """Linear map of x from [lo, hi] onto 1..5, rounded and clamped."""
    return int(min(5, max(1, round(1 + 4 * (x - lo) / (hi - lo)))))


def strict_unsupported(text, words):
    """Commands with a token (command, subcommand, --flag or path) that never occurs in the corpus, as 'command (missing: ...)'."""
    bad = []
    for cmd in b3_eval.commands_in(text):
        flat = re.sub(r"<[^>]*>|\[[^\]]*\]|\$\w+|[\"'`]", " ", cmd)
        missing = [t for t in (x.strip(".,;:()").split("=")[0] for x in flat.split())
                   if len(t) > 1 and not SKIP.search(t) and t.lower() not in words]
        if missing:
            bad.append(f"{cmd.strip()[:70]} (missing: {', '.join(missing[:3])})")
    return bad


def key_hits(prompt_id, text):
    return [p["point"] for p in KEY[prompt_id]["points"] if any(re.search(x, text, re.I) for x in p["patterns"])]


def rule_scores(prompt_id, question, text, corpus_words):
    """Rubric scores 1-5 against the answer key; returns (scores, unsupported commands, note)."""
    key, low = KEY[prompt_id], text.lower()
    hit = key_hits(prompt_id, text)
    terms = [t for t in key["terms"] if t.lower() not in question.lower()]
    used = [t for t in terms if re.search(rf"(?<![\w-]){re.escape(t.lower())}(?![\w-])", low)]
    cmds, bad = b3_eval.commands_in(text), strict_unsupported(text, corpus_words)
    steps = len(STEP.findall(text))
    scores = {"correctness": 3 if not cmds else max(1, round(1 + 4 * (1 - len(bad) / len(cmds)))),
              "terminology": scale(len(used) / max(len(terms), 1), 0.0, 0.5),
              "completeness": scale(len(hit) / len(key["points"]), 0.0, 0.8),
              "format": {0: 1, 1: 2, 2: 3, 3: 4}.get(steps, 5)}
    note = (f"rule: {len(cmds) - len(bad)}/{len(cmds)} commands supported; {len(used)}/{len(terms)} key terms; "
            f"{len(hit)}/{len(key['points'])} key points; {steps} steps")
    return scores, bad, note


JUDGE_PROMPT = """You review answers to IT troubleshooting questions. Score the ANSWER from 1 (poor) to 5 (excellent) on four criteria. \
The KEY POINTS come from the official documentation: a good answer covers most of them and only gives commands that exist in the guides.

correctness: the steps and commands are right for this problem and supported by the documentation (1 = wrong or invented)
terminology: uses the exact product terms, commands and names of the documentation
completeness: covers the key points (the answer stops after 150 tokens: judge what is written)
format: clear numbered steps with one action each

QUESTION:
{question}

KEY POINTS:
{points}

ANSWER:
{answer}

Reply with exactly four lines and nothing else:
correctness: <1-5>
terminology: <1-5>
completeness: <1-5>
format: <1-5>"""
SCORE_RE = {c: re.compile(rf"{c}\W{{0,4}}([1-5])\b", re.I) for c in CRITERIA}


def parse_scores(reply):
    return {c: int(m.group(1)) for c, rx in SCORE_RE.items() if (m := rx.search(reply))}


def judge_scores(prompt_id, question, answer, generate):
    """Ask the judge; one retry when the reply lacks a score. Returns (scores found, raw reply)."""
    points = "\n".join(f"- {p['point']}" for p in KEY[prompt_id]["points"])
    prompt = JUDGE_PROMPT.format(question=question, points=points, answer=answer)
    for _ in range(2):
        reply = generate(prompt)
        got = parse_scores(reply)
        if len(got) == len(CRITERIA):
            break
    return got, reply


def load_judge(model_id=JUDGE_MODEL_ID, max_new_tokens=40):
    import torch
    assert torch.cuda.is_available(), "the LLM judge needs the GPU runtime (or call run_b3(judge=False) and add a second rater sheet)"
    from src.training.load_model import load_model, load_tokenizer, run_generation
    tok, model = load_tokenizer(model_id), load_model(model_id, "fp16")
    return lambda prompt: run_generation(model, tok, prompt, max_new_tokens)["text"]


def load_answers(repo):
    res = Path(repo) / "results"
    base = json.loads((res / "b3_baseline_outputs.json").read_text(encoding="utf-8"))["results"]
    adapted = {r["prompt_id"]: r["response"] for r in json.loads((res / "b3_adapted_outputs.json").read_text(encoding="utf-8"))}
    tokens = pd.read_csv(res / "b3_side_by_side.csv").set_index("prompt_id")["new_tokens"]
    answers = [{"prompt_id": r["prompt_id"], "question": r["prompt_text"], "base": r["response"], "base_tokens": int(r["completion_tokens"]),
                "adapted": adapted[r["prompt_id"]], "adapted_tokens": int(tokens[r["prompt_id"]])} for r in base]
    missing = [a["prompt_id"] for a in answers if a["prompt_id"] not in KEY]
    assert not missing, f"src/training/b3_key.py has no answer key for {missing}: add one"
    return answers


def ensure_key(repo, answers):
    """Blind labels A/B per prompt, built like Member 1's B3.1 cell (seed 42), so both give the same key."""
    path = Path(repo) / "results" / "b3_blind_key.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rng, key = random.Random(SEED), {}
    for a in answers:
        pair = ["base", "adapted"]
        rng.shuffle(pair)
        key.update({f"{a['prompt_id']}_{label}": model for label, model in zip("AB", pair)})
    path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    return key


def sheet_state(path):
    """missing | blank (nothing scored) | partial | invalid (filled with wrong values) | complete."""
    if not Path(path).exists():
        return "missing"
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    filled = d[CRITERIA + [HALLU]].apply(lambda s: s.str.strip() != "").to_numpy()
    if not filled.any():
        return "blank"
    if not filled.all():
        return "partial"
    try:
        b3_eval.read_ratings(path)
    except AssertionError:
        return "invalid"
    return "complete"


def make_rows(answers, key, score):
    """Sheet rows in the blind format; score(answer, text) -> (rubric scores or {}, unsupported count, note)."""
    rows = []
    for a in answers:
        for label in "AB":
            text = a["base"] if key[f"{a['prompt_id']}_{label}"] == "base" else a["adapted"]
            s, claims, note = score(a, text)
            rows.append({"prompt_id": a["prompt_id"], "label": label, "question": a["question"], "response": text,
                         **{c: s.get(c, "") for c in CRITERIA}, HALLU: claims, "note": note})
    return rows


def write_sheet(path, rows):
    pd.DataFrame(rows, columns=SHEET_COLS).to_csv(path, index=False, encoding="utf-8-sig")


def answers_sha(answers):
    return hashlib.sha256(json.dumps(answers, sort_keys=True).encode()).hexdigest()[:16]


def disagreements(r1, r2):
    """(prompt, label, criterion, score 1, score 2) for every rubric cell where the raters differ by 2 points or more."""
    gap = (r1 - r2).abs()
    return [(p, lab, c, int(r1.loc[(p, lab), c]), int(r2.loc[(p, lab), c])) for (p, lab), row in gap.iterrows() for c in CRITERIA if row[c] >= 2]


def analysis_md(repo, answers, key, sheets, names, overall, table, corpus_words):
    """B3 inference (observation, evidence, mechanism, decision) computed from the scores and the automatic checks."""
    res = Path(repo) / "results"
    (r1, _), (r2, _) = (b3_eval.read_ratings(res / s) for s in sheets)
    model = lambda idx: [key[f"{p}_{lab}"] for p, lab in idx]
    mean1, mean2 = r1.groupby(model(r1.index)).mean(), r2.groupby(model(r2.index)).mean()
    ag, base, ad = b3_eval.agreement(r1, r2), overall.loc["base"], overall.loc["adapted"]
    delta = {c: ad[c] - base[c] for c in CRITERIA}
    side = pd.read_csv(res / "b3_side_by_side.csv")
    core = side[side.prompt_id.isin([a["prompt_id"] for a in answers])]
    bad = {m: [c for a in answers for c in strict_unsupported(a[m], corpus_words)] for m in ("base", "adapted")}
    cover = {m: {a["prompt_id"]: len(key_hits(a["prompt_id"], a[m])) for a in answers} for m in ("base", "adapted")}
    better, worse = [c for c in CRITERIA if delta[c] >= 0.5], [c for c in CRITERIA if delta[c] <= -0.5]
    total_b, total_a = base[CRITERIA].sum(), ad[CRITERIA].sum()
    lines = [f"## B3 Inference: baseline vs adapter B on {len(answers)} prompts", "",
             "1. **Observation:** averaged over both raters, adapter B scores " + ", ".join(
                 f"{c} {ad[c]:.2f} vs {base[c]:.2f} ({delta[c]:+.2f})" for c in CRITERIA) +
             f". Unsupported claims per answer: adapter {ad[HALLU]:.2f} vs baseline {base[HALLU]:.2f}. "
             f"Rubric total {total_a:.2f} vs {total_b:.2f} out of 20.", "",
             "2. **Evidence:**", "",
             f"| criterion | baseline | adapter B | change | {names[0]}: change | {names[1]}: change |", "|---|---|---|---|---|---|"]
    for c in CRITERIA:
        lines.append(f"| {c} | {base[c]:.2f} | {ad[c]:.2f} | {delta[c]:+.2f} | {mean1.loc['adapted', c] - mean1.loc['base', c]:+.2f} | "
                     f"{mean2.loc['adapted', c] - mean2.loc['base', c]:+.2f} |")
    lines += ["", "Per prompt, mean of both raters (baseline -> adapter B):", "", "| prompt | " + " | ".join(CRITERIA + [HALLU]) + " |", "|---|" + "---|" * (len(CRITERIA) + 1)]
    lines += [f"| {r.prompt_id} | " + " | ".join(f"{r[f'base_{c}']:.1f} -> {r[f'adapted_{c}']:.1f}" for c in CRITERIA + [HALLU]) + " |" for _, r in table.iterrows()]
    lines += ["", f"- Raters {names[0]} and {names[1]} agree exactly on {ag['exact']:.0%} of {ag['ratings']} ratings and within 1 point on {ag['within_1']:.0%} "
              f"(quadratic kappa {ag['kappa']:.2f}; few prompts, so kappa is unstable).",
              "- Answer-key points covered: " + "; ".join(
                  f"{p}: baseline {cover['base'][p]}, adapter {cover['adapted'][p]} of {len(KEY[p]['points'])}" for p in cover["base"]) + ".",
              f"- 150-token limit hit: baseline {int(core.baseline_hit_limit.sum())} of {len(core)}, adapter {int(core.adapter_hit_limit.sum())} of {len(core)}; "
              f"numbered steps per answer: baseline {core.baseline_numbered_steps.mean():.1f}, adapter {core.adapter_numbered_steps.mean():.1f}; "
              f"repeat ratio: baseline {core.baseline_repeat_ratio.mean():.2f}, adapter {core.adapter_repeat_ratio.mean():.2f}.",
              f"- Commands with a token the corpus never contains: baseline {bad['base'] or 'none'}; adapter {bad['adapted'] or 'none'}."]
    ood = side[side.prompt_id == OOD["id"]]
    if len(ood):
        o = ood.iloc[0]
        text = lambda x: "" if pd.isna(x) else str(x)[:140]
        lines.append(f"- Out-of-domain question {OOD['text']!r}: adapter answered {text(o.adapter_output)!r} ({int(o.adapter_numbered_steps)} numbered steps); "
                     f"NF4 base answered {text(o.base_nf4_output)!r}.")
    gaps = disagreements(r1, r2)
    lines.append(f"- Rubric cells where the raters differ by 2 or more points ({len(gaps)}), to be discussed:" if gaps
                 else "- No rubric cell differs by 2 or more points between the raters.")
    lines += [f"  - {p} answer {lab}, {c}: {names[0]} {a}, {names[1]} {b}" for p, lab, c, a, b in gaps[:12]]
    mech = []
    if "format" in better:
        mech.append("every B1 answer is 3 to 8 numbered steps (the generation prompt and the validator require it), so adapter B writes numbered steps "
                    f"({core.adapter_numbered_steps.mean():.1f} per answer vs {core.baseline_numbered_steps.mean():.1f}), while the baseline mixes headings, bullets and prose")
    if "correctness" in better or "terminology" in better:
        mech.append("B1 kept a pair only when at least 60% of the answer's content words occur in its source chunk, so adapter B reuses the guides' commands "
                    "and wording, while the baseline answers from general knowledge")
    if len(bad["adapted"]) > len(bad["base"]):
        mech.append("a small adapter learns the style of the answers faster than exact command syntax, so adapter B can write confident commands the guides never show "
                    f"({bad['adapted']})")
    if len(ood) and ood.iloc[0].adapter_numbered_steps >= 2:
        mech.append("every training answer is a numbered procedure, so adapter B also forces that format onto a factual out-of-domain question")
    if core.adapter_hit_limit.sum() or core.baseline_hit_limit.sum():
        mech.append("answers cut at 150 tokens are rated on what is written, so completeness reflects how much of the procedure fits into the limit")
    lines += ["", "3. **Mechanism:** " + ("; ".join(mech) + "." if mech else "no clear difference between the models, so no mechanism is claimed."), ""]
    if total_a > total_b + 0.5 and len(bad["adapted"]) <= len(bad["base"]):
        decision = "adapter B is the better domain model on this rubric: hand it to Member 4 for the optional extension"
    elif total_a > total_b + 0.5:
        decision = ("adapter B scores higher on the rubric but writes more unsupported commands: use it for the extension with that limitation stated "
                    "and treat its commands as unverified")
    elif total_a < total_b - 0.5:
        decision = "adapter B is worse than the baseline on this rubric: keep the baseline and report the regression"
    else:
        decision = "adapter B and the baseline are about equal on this rubric: report both and do not claim an improvement"
    if worse:
        decision += f"; regressions to report: {', '.join(worse)}"
    caveat = " The judge is Qwen2.5-3B-Instruct, the model that wrote the training pairs, so it may favour the adapter's style." if "LLM judge" in names else ""
    lines += [f"4. **Decision:** {decision}.", "",
              f"Scores come from {names[0]} (sheet {sheets[0]}) and {names[1]} (sheet {sheets[1]}); unsupported_claims is the strict command check in code, "
              "a pointer and not a human count." + caveat + " Improvements: " + (", ".join(better) or "none") + ". Regressions: " + (", ".join(worse) or "none") + "."]
    return "\n".join(lines) + "\n"


def run_b3(repo, judge=True, judge_model_id=JUDGE_MODEL_ID, generate=None, force_judge=False):
    """Write both rater sheets, results/b3_final_table.csv and results/b3_analysis.md; the team's complete sheets win over the automatic ones."""
    repo = Path(repo)
    res = repo / "results"
    answers = load_answers(repo)
    key = ensure_key(repo, answers)
    state = [sheet_state(res / s) for s in TEAM_SHEETS]
    corpus_words = b3_eval.load_corpus(repo)
    if state == ["complete", "complete"]:
        sheets, names = TEAM_SHEETS, ("team rater 1", "team rater 2")
        print("Using the team's own sheets", TEAM_SHEETS)
    else:
        if set(state) & {"partial", "invalid"}:
            print(f"Team sheets are {state}: finish both to use them; this run uses the automatic raters.")

        def by_rule(a, text):
            s, bad, note = rule_scores(a["prompt_id"], a["question"], text, corpus_words)
            return s, len(bad), note

        write_sheet(res / RULE_SHEET, make_rows(answers, key, by_rule))
        meta_path = res / "b3_raters.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        sha = answers_sha(answers)
        if judge and (force_judge or meta.get("judge_answers_sha") != sha or sheet_state(res / JUDGE_SHEET) == "missing"):
            holder = {"gen": generate or load_judge(judge_model_id)}

            def by_judge(a, text):
                got, reply = judge_scores(a["prompt_id"], a["question"], text, holder["gen"])
                print(f"[judge] {a['prompt_id']}: {reply.strip()[:100]!r}")
                return got, len(strict_unsupported(text, corpus_words)), f"judge {judge_model_id}: {reply.strip()[:140]!r}"

            write_sheet(res / JUDGE_SHEET, make_rows(answers, key, by_judge))
            holder.clear()                                   # drops the last reference to the judge model so its GPU memory is freed
            b3_eval._free()
            if sheet_state(res / JUDGE_SHEET) == "complete":
                meta.update(judge_answers_sha=sha, judge_model=judge_model_id)
            else:
                meta.pop("judge_answers_sha", None)          # an incomplete judge run is retried next time
        meta.update(rule="rule rater (answer key and corpus checks)", judge=f"LLM judge ({meta.get('judge_model', judge_model_id)})")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        assert (res / JUDGE_SHEET).exists(), f"{JUDGE_SHEET} is missing: run with judge=True (GPU) or add the team's second sheet"
        b3_eval.read_ratings(res / JUDGE_SHEET)          # names every cell the judge did not answer
        sheets, names = (RULE_SHEET, JUDGE_SHEET), ("rule rater", "LLM judge")
    table, overall, discussion = b3_eval.final_table(repo, sheets, names)
    analysis = analysis_md(repo, answers, key, sheets, names, overall, table, corpus_words)
    (res / "b3_analysis.md").write_text(analysis, encoding="utf-8")
    return {"sheets": sheets, "names": names, "table": table, "overall": overall, "discussion": discussion, "analysis": analysis}
