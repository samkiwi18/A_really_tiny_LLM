"""Figures of the README, generated from the logs of the three runs (tiny, small, sft)."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hellaswag import RANDOM_CHANCE, REFERENCES
from plot import read_csv


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def mark_decay(ax, start: int):
    ax.axvspan(start, ax.get_xlim()[1], color="0.9", zorder=0)
    ax.axvline(start, color="0.4", ls="--", lw=1)


def loss_panel(ax, run_dir: Path, unit: str):
    train, val = read_csv(run_dir / "train.csv"), read_csv(run_dir / "val.csv")
    ax.plot(train["step"], train["loss"], lw=0.8, label="training")
    ax.plot(val["step"], val["val_loss"], "o-", ms=2.5, lw=1, label="validation")
    tail = train["loss"][len(train["loss"]) // 10:]
    ax.set_ylim(min(tail + val["val_loss"]) * 0.95, max(tail) * 1.08)
    ax.set_xlabel("step")
    ax.set_ylabel(f"loss (nats per {unit})")
    ax.grid(alpha=0.3)


def pretraining_figure(run_dir: Path, out: Path, title: str, hellaswag: bool):
    cfg = read_json(run_dir / "config.json")
    fig, axes = plt.subplots(1, 2 if hellaswag else 1, figsize=(12 if hellaswag else 7, 4), squeeze=False)
    ax = axes[0, 0]
    loss_panel(ax, run_dir, "token")
    ax.set_xlim(0, cfg["max_steps"])
    mark_decay(ax, cfg["decay_start"])
    ax.plot([], [], color="0.4", ls="--", lw=1, label=f"decay from step {cfg['decay_start']:,}")
    ax.legend()
    ax.set_title("Loss")
    if hellaswag:
        with open(run_dir / "hellaswag.csv") as f:
            rows = list(csv.DictReader(f))
        sub = [r for r in rows if int(r["n"]) < 10042]
        full = [r for r in rows if int(r["n"]) >= 10042]
        ax = axes[0, 1]
        steps = [int(r["step"]) for r in sub]
        acc = [float(r["acc_norm"]) for r in sub]
        se = [math.sqrt(a * (1 - a) / int(r["n"])) for a, r in zip(acc, sub)]
        ax.plot(steps, acc, "o-", ms=3, label=f"this model, {int(sub[0]['n']):,}-example subset")
        ax.fill_between(steps, [a - s for a, s in zip(acc, se)], [a + s for a, s in zip(acc, se)], alpha=0.2)
        for r in full:
            ax.plot(int(r["step"]), float(r["acc_norm"]), "s", ms=6, color="C3",
                    label=f"this model, all {int(r['n']):,} examples")
        ref = REFERENCES[0]
        ax.axhline(ref["acc_norm"], color="C2", ls="--", lw=1, label=f"{ref['model']} ({ref['acc_norm']})")
        ax.axhline(RANDOM_CHANCE, color="0.5", ls=":", lw=1, label=f"chance ({RANDOM_CHANCE})")
        ax.set_xlim(0, cfg["max_steps"] * 1.02)
        mark_decay(ax, cfg["decay_start"])
        ax.set_xlabel("step")
        ax.set_ylabel("acc_norm")
        ax.set_title("HellaSwag (zero-shot, shaded: ±1 standard error)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def sft_figure(run_dir: Path, out: Path):
    cfg = read_json(run_dir / "config.json")
    with open(run_dir / "hellaswag.csv") as f:
        hs = {r["model"]: float(r["acc_norm"]) for r in csv.DictReader(f)}
    val = read_csv(run_dir / "val.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [2, 1, 1]})
    ax = axes[0]
    loss_panel(ax, run_dir, "assistant token")
    ax.set_ylim(None, max(val["val_loss"]) * 1.05)
    for e in range(cfg["steps_per_epoch"], cfg["max_steps"], cfg["steps_per_epoch"]):
        ax.axvline(e, color="0.4", ls="--", lw=1, label="end of the first epoch")
    ax.legend()
    ax.set_title("Fine-tuning loss (linear decay from step "
                 f"{cfg['warmup_steps']} to {cfg['max_steps']:,})")
    ax = axes[1]
    v = [val["val_loss"][0], val["val_loss"][-1]]
    bars = ax.bar(["base model\n(step 0)", "fine-tuned"], v, color=["C0", "C1"])
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, max(v) * 1.15)
    ax.set_ylabel("nats per assistant token")
    ax.set_title(f"Validation loss ({int(val['targets'][0]):,} test tokens)")
    ax = axes[2]
    bars = ax.bar(["base model", "fine-tuned"], [hs["base"], hs["sft"]], color=["C0", "C1"])
    ax.bar_label(bars, fmt="%.4f")
    ref = REFERENCES[0]
    ax.axhline(ref["acc_norm"], color="C2", ls="--", lw=1, label=f"{ref['model']} ({ref['acc_norm']})")
    ax.axhline(RANDOM_CHANCE, color="0.5", ls=":", lw=1, label=f"chance ({RANDOM_CHANCE})")
    ax.set_ylim(0.2, 0.37)
    ax.set_ylabel("acc_norm")
    ax.set_title("HellaSwag, 10,042 examples")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    for a in axes[1:]:
        a.grid(alpha=0.3, axis="y")
    fig.suptitle("v2.1: supervised fine-tuning of the v2.0 model on smol-smoltalk")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate the README figures from the run logs")
    p.add_argument("--tiny", required=True, help="run directory of the TinyStories model (v1.0)")
    p.add_argument("--small", required=True, help="run directory of the FineWeb-Edu pretraining (v2.0)")
    p.add_argument("--sft", required=True, help="run directory of the fine-tuning (v2.1)")
    p.add_argument("--out", default="docs")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pretraining_figure(Path(a.tiny), out / "v1.0_loss.png", "v1.0: 30M parameters, TinyStories", False)
    pretraining_figure(Path(a.small), out / "v2.0_training.png", "v2.0: 124M parameters, FineWeb-Edu", True)
    sft_figure(Path(a.sft), out / "v2.1_fine_tuning.png")
    for name in ("v1.0_loss.png", "v2.0_training.png", "v2.1_fine_tuning.png"):
        print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
