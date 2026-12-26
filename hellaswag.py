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


HF_REPO = "Rowan/hellaswag"
HF_FILES = [("main", "data/validation-00000-of-00001.parquet"),
            ("refs/convert/parquet", "default/validation/0000.parquet")]


class Unavailable(RuntimeError):
    pass


def http_status(e: BaseException) -> int | None:
    status = getattr(e, "code", None)
    if not isinstance(status, int):
        status = getattr(getattr(e, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def permanent(e: BaseException) -> bool:
    status = http_status(e)
    if status is not None and 400 <= status < 500 and status not in (408, 429):
        return True
    return isinstance(e, ValueError) or type(e).__name__ in (
        "EntryNotFoundError", "RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError")


def normalize(records) -> list[dict]:
    out = []
    for i, r in enumerate(records):
        ctx, endings, label = r.get("ctx"), r.get("endings"), r.get("label")
        if not isinstance(ctx, str) or not ctx:
            raise ValueError(f"example {i}: missing or empty 'ctx'")
        endings = list(endings) if endings is not None else None
        if not endings or len(endings) != 4 or not all(isinstance(e, str) for e in endings):
            raise ValueError(f"example {i}: 'endings' must be a list of 4 strings")
        try:
            label = int(label)
        except (TypeError, ValueError):
            raise ValueError(f"example {i}: 'label' {label!r} is not an integer") from None
        if not 0 <= label < 4:
            raise ValueError(f"example {i}: 'label' {label} is not in 0..3")
        out.append({"ctx": ctx, "endings": endings, "label": label})
    if len(out) != N_VAL:
        raise ValueError(f"{len(out)} examples, expected {N_VAL}")
    return out


def fetch_github(timeout: float = 60.0) -> list[dict]:
    with urllib.request.urlopen(URL, timeout=timeout) as r:
        return [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]


def fetch_hub(revision: str, filename: str) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(HF_REPO, filename, repo_type="dataset", revision=revision)
    return pq.read_table(path, columns=["ctx", "endings", "label"]).to_pylist()


def sources():
    return [(f"GitHub rowanz/hellaswag ({URL})", fetch_github)] + [
        (f"Hugging Face {HF_REPO} ({rev}: {name})", lambda rev=rev, name=name: fetch_hub(rev, name))
        for rev, name in HF_FILES]


def download(dest_dir, retries: int = 2, wait: float = 10.0) -> Path:
    """Write the validation split to dest_dir as JSON lines, from the first source that works. Client errors
    (such as 404) and invalid content are not retried; other errors are retried `retries` times."""
    dest = Path(dest_dir) / FILE
    if dest.exists():
        try:
            normalize(map(json.loads, dest.open()))
            return dest
        except ValueError:
            pass
    errors = []
    for name, fetch in sources():
        for attempt in range(retries + 1):
            try:
                examples = normalize(fetch())
            except Exception as e:
                if permanent(e) or attempt == retries:
                    errors.append(f"{name}: {e!r}")
                    print(f"HellaSwag: {name} failed ({e!r})")
                    break
                print(f"HellaSwag: {name} failed ({e!r}); retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_text("".join(json.dumps(ex) + "\n" for ex in examples))
            os.replace(tmp, dest)
            print(f"HellaSwag: {len(examples):,} validation examples from {name}")
            return dest
    raise Unavailable("HellaSwag could not be downloaded: " + "; ".join(errors))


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
    highest mean log-likelihood per ending token. The softmax is over the tokenizer's text vocabulary only:
    padded rows and chat tokens are excluded, so a base model and its fine-tuned version are scored the same way."""
    was_training = model.training
    model.eval()
    real = min(model.cfg.real_vocab_size, tok.vocab_size)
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


def posthoc_sources(run_dir: Path) -> list[tuple[str, Path]]:
    from sample import resolve_source
    out = [("snapshot", p) for p in sorted(run_dir.glob("snapshot_*.pt"))]
    try:
        out.append(("final", resolve_source(run_dir)))
    except FileNotFoundError:
        pass
    return out


def posthoc(run_dir, data_dir=None, file=None, subset: int = 1000, seed: int = 0, batch: int = 8,
            device: str = "auto", out=None) -> Path:
    """Evaluate HellaSwag after training: the fixed subset on every snapshot and the latest regular checkpoint,
    all examples on the latest regular checkpoint. Rows already in the output file are skipped."""
    import csv
    from sample import load_model, load_tokenizer, pick_device
    run_dir = Path(run_dir)
    out = Path(out) if out else run_dir / "hellaswag_posthoc.csv"
    done = set()
    if out.exists():
        with out.open() as f:
            done = {(int(r["step"]), int(r["n"])) for r in csv.DictReader(f)}
    device, dtype = pick_device(device)
    amp = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype is not None else nullcontext
    examples = load_path = None
    fields = ["step", "tokens", "n", "acc", "acc_norm", "source"]
    for kind, path in posthoc_sources(run_dir):
        model, cfg, info = load_model(path, device)
        if examples is None:
            data_dir = data_dir or info.get("data_dir")
            load_path = file or download(data_dir)
            examples = load(load_path)
            sub = [examples[i] for i in fixed_subset(len(examples), subset, seed)]
            tok = load_tokenizer(data_dir, info)
        sets = [sub] + ([examples] if kind == "final" and len(examples) > len(sub) else [])
        for exs in sets:
            if (info["step"], len(exs)) in done:
                continue
            t0 = time.time()
            r = evaluate(model, tok, exs, device, amp, batch)
            new = not out.exists()
            with out.open("a", newline="") as f:
                w = csv.DictWriter(f, fields)
                if new:
                    w.writeheader()
                w.writerow({"step": info["step"], "tokens": info.get("tokens") or "", "n": r["n"],
                            "acc": f"{r['acc']:.5f}", "acc_norm": f"{r['acc_norm']:.5f}", "source": path.name})
            done.add((info["step"], len(exs)))
            print(f"{path.name} (step {info['step']}): {r['n']:,} examples, acc {r['acc']:.4f}, "
                  f"acc_norm {r['acc_norm']:.4f} ({time.time() - t0:.0f}s)")
            final_json = run_dir / "final.json"
            if exs is examples and final_json.exists():
                final = json.loads(final_json.read_text())
                if final.get("step") == info["step"] and "hellaswag" not in final:
                    final["hellaswag"] = r
                    final_json.write_text(json.dumps(final, indent=2))
        del model
    return out


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="HellaSwag on the snapshots and the final checkpoint of a run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-dir", default=None, help="default: the data directory stored in the checkpoints")
    p.add_argument("--file", default=None, help="HellaSwag JSON lines; default: downloaded into --data-dir")
    p.add_argument("--subset", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="default: RUN_DIR/hellaswag_posthoc.csv")
    a = p.parse_args(argv)
    posthoc(a.run_dir, a.data_dir, a.file, a.subset, a.seed, a.batch, a.device, a.out)


if __name__ == "__main__":
    main()
