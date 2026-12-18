
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import nbformat


REPO = Path(__file__).resolve().parents[1]

SECTIONS = [
    ("Part A - Domain Corpus", "notebooks/01_partA_corpus.ipynb"),
    ("Part A - Baseline", "notebooks/03_partA_baseline.ipynb"),
    ("Part B - Instruction Dataset", "notebooks/02_partB_dataset.ipynb"),
    ("Part B - Fine-tuning and Evaluation", "notebooks/04_partB2_B3_training_eval_final.ipynb"),
    ("Part C - Decoding", "notebooks/05_partC_C1_C2_decoding.ipynb"),
    ("Part C - Quantization and Cost", "notebooks/06_partC_C3_quant_cost.ipynb"),
]

FINAL_NOTEBOOK = REPO / "notebooks/Group232_Assignment1B_final.ipynb"
FINAL_HTML = REPO / "notebooks/Group232_Assignment1B_final.html"
ZIP_PATH = REPO / "submission/Group232_Assignment1B.zip"

TITLE = """
# Assignment 1B - Group 232

**Domain-Specific Troubleshooting Assistant**

## Team Members

1. **AYUSH KUMAR GUPTA** — Member 1: Data and Corpus Lead
2. **MEENAKSHI VASHISTHA** — Member 2: Training and Evaluation Lead
3. **PRAKARTI PANAGARIA** — Member 3: Inference and Decoding Lead
4. **SANKARAGOMATHY E** — Member 4: Optimization, Cost and Integration Lead

This notebook combines the work completed across Parts A, B, and C.
"""

CLOSING = """
---

# Final Summary

The project assembled a domain corpus from 7 retained English technical guides and created 351 instruction-response pairs for the troubleshooting assistant.

Adapter B improved held-out NLL from 1.6266 to 1.4057, although rubric evaluation identified an increased risk of unsupported commands.

For inference, temperature 0.3 achieved an overall rubric score of 3.83, with a correctness score of 4.00 and one unsupported claim.

Speculative decoding did not improve performance on the Colab T4, reaching only 0.66x the target-only speed at its best tested setting.

The C3 benchmark recommends BF16 when response quality and throughput are priorities, with 2.895 GB peak VRAM, 19.103 tokens/s, and an estimated Rs. 50.89 per million generated tokens.

The main limitation is that these cost and performance estimates come from batch-size-one T4 measurements and may differ under production workloads.
"""


def md_cell(text: str, cell_id: str) -> dict:
    """Create a valid Markdown notebook cell."""
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": text.strip("\n"),
    }


def clean_source_cell(cell: dict, cell_id: str) -> dict:
    """Copy and sanitize a source notebook cell."""
    cleaned = copy.deepcopy(cell)

    # Markdown cells must not contain code-cell-only fields.
    if cleaned.get("cell_type") == "markdown":
        cleaned.pop("outputs", None)
        cleaned.pop("execution_count", None)

    # Give every cell a unique, valid ID.
    cleaned["id"] = cell_id

    return cleaned


def merge() -> tuple[dict, list[str]]:
    cells = [md_cell(TITLE, "cover")]
    issues = []
    metadata = {}

    for section_index, (title, relative_path) in enumerate(SECTIONS):
        path = REPO / relative_path

        if not path.exists():
            issues.append(f"MISSING notebook: {relative_path}")
            cells.append(
                md_cell(
                    f"---\n# {title}\n\nMissing notebook: `{relative_path}`",
                    f"missing-section-{section_index}",
                )
            )
            continue

        source_nb = json.loads(path.read_text(encoding="utf-8"))

        if not metadata:
            metadata = source_nb.get("metadata", {})

        cells.append(
            md_cell(
                f"---\n# {title}\n\n*Source: `{relative_path}`*",
                f"section-heading-{section_index}",
            )
        )

        code_cells = [
            cell
            for cell in source_nb.get("cells", [])
            if cell.get("cell_type") == "code"
            and "".join(cell.get("source", [])).strip()
        ]

        no_output_count = sum(
            1 for cell in code_cells if not cell.get("outputs")
        )

        error_count = sum(
            1
            for cell in code_cells
            for output in cell.get("outputs", [])
            if output.get("output_type") == "error"
        )

        if no_output_count:
            issues.append(
                f"{no_output_count}/{len(code_cells)} code cells without outputs: "
                f"{relative_path}"
            )

        if error_count:
            issues.append(
                f"{error_count} code cells with error outputs: {relative_path}"
            )

        placeholder_count = sum(
            1
            for cell in source_nb.get("cells", [])
            if cell.get("cell_type") == "markdown"
            and "⟨" in "".join(cell.get("source", []))
        )

        if placeholder_count:
            issues.append(
                f"{placeholder_count} unfinished placeholder cells: "
                f"{relative_path}"
            )

        for cell_index, cell in enumerate(source_nb.get("cells", [])):
            cell_id = f"section-{section_index}-cell-{cell_index}"
            cells.append(clean_source_cell(cell, cell_id))

    cells.append(md_cell(CLOSING, "closing-summary"))

    # Retain only standard notebook metadata.
    metadata = {
        key: value
        for key, value in metadata.items()
        if key in ("kernelspec", "language_info")
    }

    notebook = {
        "cells": cells,
        "metadata": metadata,
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    return notebook, issues


def validate_notebook(notebook: dict) -> None:
    """Validate notebook structure before saving or exporting."""
    try:
        nbformat.validate(nbformat.from_dict(notebook))
    except Exception as error:
        raise RuntimeError(
            f"Notebook validation failed: {error}"
        ) from error


def save_notebook(notebook: dict) -> None:
    FINAL_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)

    validate_notebook(notebook)

    FINAL_NOTEBOOK.write_text(
        json.dumps(notebook, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"Merged {len(SECTIONS)} sections -> "
        f"{FINAL_NOTEBOOK.relative_to(REPO)} "
        f"({len(notebook['cells'])} cells)"
    )


def export_html() -> None:
    # Validate the saved notebook again before HTML conversion.
    saved_notebook = nbformat.read(str(FINAL_NOTEBOOK), as_version=4)
    nbformat.validate(saved_notebook)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "html",
            str(FINAL_NOTEBOOK),
            "--output",
            FINAL_HTML.name,
            "--output-dir",
            str(FINAL_HTML.parent),
        ],
        check=True,
    )

    if not FINAL_HTML.exists() or FINAL_HTML.stat().st_size == 0:
        raise RuntimeError("HTML export failed: output file is missing or empty.")

    print(f"HTML -> {FINAL_HTML.relative_to(REPO)}")



def create_zip() -> None:
    required_files = [
        FINAL_NOTEBOOK,
        FINAL_HTML,
        REPO / "data/instruction/instruction_dataset.jsonl",
    ]

    missing = [path for path in required_files if not path.exists()]

    if missing:
        missing_list = "\n".join(str(path.relative_to(REPO)) for path in missing)
        raise FileNotFoundError(
            f"Cannot create submission ZIP. Missing required files:\n{missing_list}"
        )

    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(
        ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:

        archive.write(FINAL_NOTEBOOK, arcname=FINAL_NOTEBOOK.name)
        archive.write(FINAL_HTML, arcname=FINAL_HTML.name)

        dataset = REPO / "data/instruction/instruction_dataset.jsonl"
        archive.write(dataset, arcname="instruction_dataset.jsonl")

        # Include all retained corpus text files.
        corpus_dir = REPO / "data/domain_corpus"
        if corpus_dir.exists():
            for file_path in sorted(corpus_dir.rglob("*.txt")):
                archive.write(
                    file_path,
                    arcname=f"domain_corpus/{file_path.name}",
                )

        # Include supporting results and evaluation evidence.
        results_dir = REPO / "results"
        if results_dir.exists():
            for file_path in sorted(results_dir.rglob("*")):
                if file_path.is_file() and file_path.name != ".gitkeep":
                    archive.write(
                        file_path,
                        arcname=f"results/{file_path.relative_to(results_dir).as_posix()}",
                    )

        # Include configuration and documentation.
        for relative in ["config/config.yaml", "README.md"]:
            file_path = REPO / relative
            if file_path.exists():
                archive.write(file_path, arcname=relative)

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        bad_file = archive.testzip()

        if bad_file:
            raise RuntimeError(f"ZIP integrity check failed: {bad_file}")

        print("ZIP contents:")
        for name in archive.namelist():
            print(f"  {name}")

    print(f"ZIP -> {ZIP_PATH.relative_to(REPO)}")



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge and package Group 232 Assignment 1B notebooks."
    )

    parser.add_argument(
        "--html",
        action="store_true",
        help="Export the merged notebook to HTML.",
    )

    parser.add_argument(
        "--zip",
        action="store_true",
        help="Create the final submission ZIP.",
    )

    args = parser.parse_args()

    notebook, issues = merge()
    save_notebook(notebook)

    print("\nQA report:")

    if issues:
        for issue in issues:
            print(f"WARNING: {issue}")
    else:
        print("No missing notebooks, code errors, or placeholders detected.")

    if args.html or args.zip:
        export_html()

    if args.zip:
        create_zip()

    print("\nPackaging process completed.")


if __name__ == "__main__":
    main()
