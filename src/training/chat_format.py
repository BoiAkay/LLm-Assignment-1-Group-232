"""Chat-template formatting with assistant-only loss: one definition shared by baseline, training and evaluation."""
import json
from pathlib import Path

import torch

IGNORE = -100
END_OF_TURN = "<|im_end|>"


def load_pairs(path):
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows and all(set(r) == {"instruction", "response"} for r in rows), f"{path}: rows need exactly instruction and response"
    return rows


def prompt_text(tok, instruction):
    """Baseline template: one user turn, no system message of our own, generation prompt appended."""
    return tok.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)


def encode_pair(tok, instruction, response, max_length=512):
    """Token ids and labels where only the answer and its end-of-turn token carry loss; the prompt is masked."""
    prompt = tok(prompt_text(tok, instruction), add_special_tokens=False)["input_ids"]
    answer = tok(response.strip() + END_OF_TURN, add_special_tokens=False)["input_ids"]
    return {"input_ids": (prompt + answer)[:max_length],
            "labels": ([IGNORE] * len(prompt) + answer)[:max_length],
            "truncated": len(prompt) + len(answer) > max_length}


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, tok, rows, max_length=512):
        self.items = [encode_pair(tok, r["instruction"], r["response"], max_length) for r in rows]
        self.n_truncated = sum(i["truncated"] for i in self.items)
        self.n_loss_tokens = sum(t != IGNORE for i in self.items for t in i["labels"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return {"input_ids": self.items[i]["input_ids"], "labels": self.items[i]["labels"]}


class Collator:
    """Right-pads a batch; padded label positions are ignored, the real end-of-turn label is kept."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k], labels[i, :k], mask[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def preview(tok, row, max_length=512):
    """One training example: rendered chat text, number of masked prompt tokens and the text that carries loss."""
    enc = encode_pair(tok, row["instruction"], row["response"], max_length)
    keep = [t for t in enc["labels"] if t != IGNORE]
    rendered = tok.apply_chat_template([{"role": "user", "content": row["instruction"]},
                                        {"role": "assistant", "content": row["response"]}], tokenize=False)
    return {"rendered": rendered, "masked_tokens": len(enc["labels"]) - len(keep), "loss_tokens": len(keep), "loss_text": tok.decode(keep)}
