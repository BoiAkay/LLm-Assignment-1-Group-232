"""Merge the section notebooks into the final notebook, export HTML and build the submission zip (owner: Member 4).

Usage (from the repo root):
    python tools/package_submission.py            # merge + QA report
    python tools/package_submission.py --html     # + jupyter nbconvert --to html
    python tools/package_submission.py --html --zip

The four deliverables (assignment PDF): the notebook with outputs, its HTML export,
instruction_dataset.jsonl and the domain_corpus/*.txt files -> one zip per group.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GROUP = "Group 232"
FINAL_NB = REPO / "notebooks" / "Group232_Assignment1B_final.ipynb"
ZIP_PATH = REPO / "submission" / "Group232_Assignment1B.zip"

# Assignment order: Part A (A1 corpus, A2 baseline), Part B (B1 dataset, B2/B3 training + eval), Part C (C1/C2, C3)
SECTIONS = [
    ("Part A Step 1: Domain corpus", "notebooks/01_partA_corpus.ipynb"),
    ("Part A Step 2: Base model and baseline", "notebooks/03_partA_baseline.ipynb"),
    ("Part B Step 1: Instruction dataset", "notebooks/02_partB_dataset.ipynb"),
    ("Part B Steps 2–3: QLoRA training and evaluation", "notebooks/04_partB2_B3_training_eval_final.ipynb"),
    ("Part C Steps 1–2: Decoding strategies and speculative decoding", "notebooks/05_partC_C1_C2_decoding.ipynb"),
    ("Part C Step 3: 4-bit quantization and production cost", "notebooks/06_partC_C3_quant_cost.ipynb"),
]

TITLE = f"""# Assignment 1B: LLM Adaptation & Production Optimization
**{GROUP} | Variant V2: Troubleshooting Assistant | AIML ZG536 LLMs for Generative AI (BITS WILP)**

| Member | Role | Owns |
|---|---|---|
| Ayush Kumar Gupta | Data and Corpus Lead | Part A Step 1, Part B1, prompt set, EDA |
| Meenakshi Vashistha | Training and Evaluation Lead | Part A Step 2, Part B2, Part B3 |
| Prakarti Panagaria | Inference and Decoding Lead | Part C Steps 1–2 |
| Sankaragomathy E | Optimization, Cost and Integration Lead | Part C Step 3, harness, integration |

Each section below is the executed notebook of its owner, merged in assignment order by `tools/package_submission.py`.
Settings shared by all sections: target `Qwen/Qwen2.5-1.5B-Instruct`, draft `Qwen/Qwen2.5-0.5B-Instruct`, seed 42,
prompts in `config/prompts.json` (p01–p03 core set, p01–p10 for C3), `max_new_tokens=150`, batch size 1, Colab T4.
"""

CLOSING = """---
# Summary and deployment recommendation
The project assembled a domain corpus from 7 retained English technical guides and created 351 instruction–response pairs for the troubleshooting assistant. 
Adapter B improved held-out NLL from 1.6266 to 1.4057, although rubric evaluation identified an increased risk of unsupported commands. 
For inference, temperature 0.3 achieved an overall rubric score of 3.83 with a correctness score of 4.00 and one unsupported claim. 
Speculative decoding did not improve performance on the Colab T4, reaching only 0.66× the target-only speed at its best tested setting. 
The C3 benchmark recommends BF16 when quality and throughput are priorities, with 2.895 GB peak VRAM, 19.103 tokens/s, and an estimated ₹50.89 per million generated tokens. 
The main limitation is that these cost and performance estimates come from batch-size-one T4 measurements and may differ under production workloads.

# References
- Assignment 1B brief and Enterprise Variants (BITS WILP AIML ZG536).
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023.
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, 2023.
- Holtzman et al., *The Curious Case of Neural Text Degeneration* (nucleus sampling), 2020.
- Hugging Face Transformers documentation: generation strategies, assisted generation, bitsandbytes.
"""


def md_cell(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def merge() -> tuple[dict, list[str]]:
    cells, issues, meta = [md_cell(TITLE)], [], None
    for title, rel in SECTIONS:
        path = REPO / rel
        if not path.exists():
            issues.append(f"MISSING  {rel}")
            cells.append(md_cell(f"---\n# {title}\n⟨missing: {rel}⟩"))
            continue
        nb = json.loads(path.read_text(encoding="utf-8"))
        meta = meta or nb.get("metadata", {})
        code = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
        no_out = sum(1 for c in code if not c.get("outputs"))
        errors = sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error")
        if no_out:
            issues.append(f"{no_out:3d}/{len(code)} code cells WITHOUT outputs  {rel}")
        if errors:
            issues.append(f"{errors:3d} cells with ERROR outputs  {rel}")
        placeholders = sum("⟨" in "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
        if placeholders:
            issues.append(f"{placeholders:3d} unfinished ⟨…⟩ text cells  {rel}")
        cells.append(md_cell(f"---\n# {title}\n*Source: `{rel}`*"))
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "markdown":
                cell.pop("outputs", None)
                cell.pop("execution_count", None)
    
        cell.setdefault("id", f"{Path(rel).stem}-{idx}")

    cells.extend(nb["cells"])
    cells.append(md_cell(CLOSING))
    meta = {k: v for k, v in (meta or {}).items() if k in ("kernelspec", "language_info")}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", action="store_true", help="export the merged notebook with jupyter nbconvert")
    ap.add_argument("--zip", action="store_true", help="build submission/Group232_Assignment1B.zip")
    a = ap.parse_args()

    nb, issues = merge()
    FINAL_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Merged {len(SECTIONS)} sections -> {FINAL_NB.relative_to(REPO)} ({len(nb['cells'])} cells)")
    print("QA:", "OK" if not issues else "\n  " + "\n  ".join(issues))

    html = FINAL_NB.with_suffix(".html")
    if a.html:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(FINAL_NB)], check=True)
        print(f"HTML -> {html.relative_to(REPO)}  (open it and check that outputs, tables and figures appear)")

    if a.zip:
        files = [FINAL_NB, html, REPO / "data" / "instruction" / "instruction_dataset.jsonl",
                 *sorted((REPO / "data" / "domain_corpus").glob("*.txt"))]
        missing = [str(f.relative_to(REPO)) for f in files if not f.exists()]
        if missing:
            sys.exit(f"Cannot zip, missing: {missing}")
        ZIP_PATH.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                arc = f"domain_corpus/{f.name}" if f.parent.name == "domain_corpus" else f.name
                z.write(f, arc)
        print(f"Zip -> {ZIP_PATH.relative_to(REPO)}: {[i.filename for i in zipfile.ZipFile(ZIP_PATH).infolist()]}")


if __name__ == "__main__":
    main()
