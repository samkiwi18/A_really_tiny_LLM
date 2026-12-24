import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: [float(r[k]) if r[k] not in ("", "nan") else float("nan") for r in rows] for k in rows[0]}


def plot_run(run_dir: str | Path, out_path: str | Path | None = None, title: str | None = None):
    run_dir = Path(run_dir)
    train, val = read_csv(run_dir / "train.csv"), read_csv(run_dir / "val.csv")
    if not train:
        raise FileNotFoundError(f"no training log in {run_dir}")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(train["step"], train["loss"], label="train", lw=1)
    if val:
        ax.plot(val["step"], val["val_loss"], "o-", label="validation", ms=3)
    ax.set_title("Loss")
    ax.set_ylabel("cross-entropy (nats)")
    ax.legend()
    tail = [v for v in train["loss"][len(train["loss"]) // 10:]]
    if tail:
        ax.set_ylim(min(tail + val.get("val_loss", [])) * 0.95, max(tail) * 1.1)
    axes[0, 1].plot(train["step"], train["lr"], lw=1)
    axes[0, 1].set_title("Learning rate")
    axes[1, 0].plot(train["step"], train["grad_norm"], lw=1)
    axes[1, 0].set_title("Gradient norm (before clipping)")
    axes[1, 0].set_yscale("log")
    axes[1, 1].plot(train["step"], [t / 1e3 for t in train["tok_per_s"]], lw=1)
    axes[1, 1].set_title("Throughput")
    axes[1, 1].set_ylabel("k tokens/s")
    for a in axes.flat:
        a.set_xlabel("step")
        a.grid(alpha=0.3)
    fig.suptitle(title or run_dir.name)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120)
    return fig


def main():
    p = argparse.ArgumentParser(description="Plot training curves from train.csv / val.csv.")
    p.add_argument("run_dir")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or Path(args.run_dir) / "curves.png"
    plot_run(args.run_dir, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
