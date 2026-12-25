import json
import os
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

URL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"
FILE = "hellaswag_val.jsonl"
N_VAL = 10_042
RANDOM_CHANCE = 0.25
REFERENCES = [
    {"model": "GPT-2 124M", "acc": 0.2859, "acc_norm": 0.2955,
     "method": "zero-shot, completion scored by mean log-likelihood (same as here)",
     "source": "karpathy/build-nanogpt, hellaswag.py"},
    {"model": "GPT-2 124M", "acc": 0.2892, "acc_norm": 0.3114,
     "method": "zero-shot multiple choice, EleutherAI lm-evaluation-harness",
     "source": "karpathy/build-nanogpt, hellaswag.py"},
]


def download(dest_dir, retries: int = 5, timeout: float = 60.0) -> Path:
    dest = Path(dest_dir) / FILE
    if dest.exists() and sum(1 for _ in dest.open()) == N_VAL:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(URL, timeout=timeout) as r:
                tmp.write_bytes(r.read())
            break
        except OSError as e:
            if attempt == retries:
                raise
            print(f"HellaSwag download failed ({e!r}); retrying in 30s")
            time.sleep(30)
    n = sum(1 for _ in tmp.open())
    if n != N_VAL:
        raise RuntimeError(f"{URL} has {n} examples, expected {N_VAL}")
    os.replace(tmp, dest)
    return dest


def load(path) -> list[dict]:
    with open(path) as f:
        return [{"ctx": ex["ctx"], "endings": ex["endings"], "label": int(ex["label"])}
                for ex in map(json.loads, f)]


def fixed_subset(n_total: int, size: int, seed: int = 0) -> list[int]:
    if size >= n_total:
        return list(range(n_total))
    return sorted(np.random.default_rng(seed).choice(n_total, size, replace=False).tolist())


def render(tok, ex: dict, block_size: int) -> list[tuple[list[int], int]]:
    """Token rows (context + ending) and the number of ending tokens, for the four endings of an example."""
    ctx = tok.encode(ex["ctx"])
    rows = []
    for ending in ex["endings"]:
        end = tok.encode(" " + ending)
        ids = (ctx + end)[-block_size:]
        rows.append((ids, min(len(end), len(ids) - 1)))
    return rows


@torch.no_grad()
def evaluate(model, tok, examples: list[dict], device="cpu", amp=nullcontext, batch_examples: int = 8) -> dict:
    """Zero-shot accuracy: acc picks the ending with the highest total log-likelihood, acc_norm the one with the
    highest mean log-likelihood per ending token. Padded vocabulary entries are excluded from the softmax."""
    was_training = model.training
    model.eval()
    real = model.cfg.real_vocab_size
    correct = correct_norm = 0
    for i in range(0, len(examples), batch_examples):
        chunk = examples[i:i + batch_examples]
        rows = [r for ex in chunk for r in render(tok, ex, model.cfg.block_size)]
        width = max(len(ids) for ids, _ in rows)
        x = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width - 1, dtype=torch.bool)
        for j, (ids, n_end) in enumerate(rows):
            x[j, :len(ids)] = torch.tensor(ids)
            mask[j, len(ids) - 1 - n_end:len(ids) - 1] = True
        x, mask = x.to(device), mask.to(device)
        with amp():
            logits, _ = model(x)
        logp = F.log_softmax(logits[..., :real].float(), dim=-1)[:, :-1]
        token_lp = logp.gather(-1, x[:, 1:, None]).squeeze(-1) * mask
        total = token_lp.sum(1).view(len(chunk), 4)
        mean = (token_lp.sum(1) / mask.sum(1)).view(len(chunk), 4)
        labels = torch.tensor([ex["label"] for ex in chunk], device=device)
        correct += (total.argmax(1) == labels).sum().item()
        correct_norm += (mean.argmax(1) == labels).sum().item()
    model.train(was_training)
    n = len(examples)
    return {"n": n, "acc": correct / n, "acc_norm": correct_norm / n}
