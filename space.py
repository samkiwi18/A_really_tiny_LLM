import argparse
import shutil
from pathlib import Path

import torch

from model import GPT, get_config

GB = 1e9
TOKENS_PER_DOC = 1100
PARQUET_FILE_BYTES = 2.2e9
MARGIN_BYTES = 1 * GB
LOG_BYTES = 0.05 * GB


def n_params(preset: str) -> int:
    with torch.device("meta"):
        return GPT(get_config(preset)).num_params()


def plan(max_tokens: float, preset: str = "small", batch_tokens: int = 524_288, keep_every: int = 1000,
         holdout_docs: int = 10_000, downloads_ahead: int = 2) -> dict:
    """Bytes written on Drive and on local disk by data preparation, a full training run and the export."""
    n = n_params(preset)
    steps = int(max_tokens // batch_tokens)
    ckpt = n * (4 + 4 + 4) + 0.01 * GB
    shards = 2 * max_tokens
    val = 2 * holdout_docs * TOKENS_PER_DOC
    drive = {
        "training shards": shards,
        "validation shard": val,
        "checkpoints (last + one being written + decay)": 3 * ckpt,
        f"bf16 snapshots ({steps // keep_every if keep_every else 0} x {2 * n / GB:.2f} GB)":
            (steps // keep_every if keep_every else 0) * 2 * n,
        "export (fp32 safetensors) and release zip": 2 * 4 * n,
        "logs and samples": LOG_BYTES,
    }
    local = {
        "training shards (all, if training lags behind)": shards,
        "validation shard": val,
        f"parquet downloads ({downloads_ahead} files)": downloads_ahead * PARQUET_FILE_BYTES,
    }
    return {"params": n, "steps": steps, "drive": drive, "local": local}


def existing_bytes(*dirs) -> int:
    total = 0
    for d in dirs:
        if d and Path(d).exists():
            total += sum(p.stat().st_size for p in Path(d).rglob("*") if p.is_file())
    return total


def free_bytes(path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def report(title: str, items: dict, present: int, free: int) -> bool:
    total = sum(items.values())
    remaining = max(0, total - present)
    width = max(map(len, items)) + 2
    print(title)
    for name, size in items.items():
        print(f"  {name:<{width}}{size / GB:8.2f} GB")
    print(f"  {'total':<{width}}{total / GB:8.2f} GB")
    print(f"  {'already written':<{width}}{present / GB:8.2f} GB")
    print(f"  {'still needed':<{width}}{remaining / GB:8.2f} GB")
    print(f"  {'free':<{width}}{free / GB:8.2f} GB")
    ok = remaining + MARGIN_BYTES <= free
    print(f"  -> {'fits' if ok else 'DOES NOT FIT'} (margin {MARGIN_BYTES / GB:.0f} GB)")
    return ok


def check(drive_data_dir, run_dir, local_data_dir, max_tokens: float, preset: str = "small",
          batch_tokens: int = 524_288, keep_every: int = 1000, export_dir=None) -> dict:
    p = plan(max_tokens, preset, batch_tokens, keep_every)
    print(f"model {preset}: {p['params'] / 1e6:.1f}M parameters | budget {max_tokens / 1e9:.2f}B tokens "
          f"= {p['steps']:,} steps of {batch_tokens:,} tokens")
    ok_drive = report(f"Drive ({drive_data_dir}, {run_dir})", p["drive"],
                      existing_bytes(drive_data_dir, run_dir, export_dir), free_bytes(drive_data_dir))
    ok_local = report(f"local disk ({local_data_dir})", p["local"],
                      existing_bytes(local_data_dir), free_bytes(local_data_dir))
    if not (ok_drive and ok_local):
        where = " and ".join(n for n, ok in (("Drive", ok_drive), ("local disk", ok_local)) if not ok)
        raise SystemExit(f"not enough space on {where} for a budget of {max_tokens / 1e9:.2f}B tokens: "
                         "free some space or lower --max-tokens")
    return p


def build_parser():
    p = argparse.ArgumentParser(description="Disk space needed on Drive and local disk for a FineWeb-Edu run.")
    p.add_argument("--drive-data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--local-data-dir", required=True)
    p.add_argument("--export-dir", default=None)
    p.add_argument("--max-tokens", type=float, default=10e9)
    p.add_argument("--model", default="small")
    p.add_argument("--batch-tokens", type=int, default=524_288)
    p.add_argument("--keep-every", type=int, default=1000)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    check(a.drive_data_dir, a.run_dir, a.local_data_dir, a.max_tokens, a.model, a.batch_tokens, a.keep_every,
          a.export_dir)


if __name__ == "__main__":
    main()
