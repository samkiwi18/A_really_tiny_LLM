import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import save_file

from sample import read_weights

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_meta.json", "meta.json")


def export(source, data_dir, out_dir) -> Path:
    state, cfg, info = read_weights(source)
    data_dir = Path(data_dir or info.get("data_dir") or "")
    if not (data_dir / "meta.json").exists():
        raise SystemExit("tokenizer not found: pass --data-dir (the data directory used for training)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().to("cpu").contiguous().clone() for k, v in state.items() if k != "lm_head.weight"}
    save_file(weights, out / "model.safetensors", metadata={"format": "pt", "step": str(info["step"])})
    meta = json.loads((data_dir / "meta.json").read_text())
    config = {"architecture": "GPT", "model": cfg.to_dict(), "tied_embeddings": True,
              "step": info["step"], "tokens": info["tokens"], "source": info["name"],
              "tokenizer": meta["tokenizer"], "eot_id": meta["eot_id"]}
    if meta.get("chat"):
        config["chat"] = meta["chat"]
        meta = {k: meta[k] for k in ("dataset", "tokenizer", "vocab_size", "eot_id", "chat", "block_size")
                if k in meta}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in TOKENIZER_FILES:
        if name == "meta.json" and config.get("chat"):
            (out / name).write_text(json.dumps(meta, indent=2))
        elif (data_dir / name).exists():
            shutil.copyfile(data_dir / name, out / name)
    size = (out / "model.safetensors").stat().st_size
    print(f"exported {info['name']} (step {info['step']}) to {out}: model.safetensors {size / 1e6:.1f} MB, "
          f"{', '.join(sorted(p.name for p in out.iterdir() if p.name != 'model.safetensors'))}")
    return out


def main():
    p = argparse.ArgumentParser(description="Export a checkpoint as safetensors weights, config and tokenizer.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="export the latest regular checkpoint in this directory")
    src.add_argument("--ckpt", help="a checkpoint file (also ckpt_decay_*.pt)")
    p.add_argument("--data-dir", help="data directory with the tokenizer used for training")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    export(args.ckpt or args.run_dir, args.data_dir, args.out)


if __name__ == "__main__":
    main()
