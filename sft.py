"""Supervised fine-tuning of a pretrained GPT-2-tokenizer model on chat data (see sft_data.py)."""
import argparse
import json
import math
import os
import random
import shutil
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from chat import IGNORE_INDEX, ChatFormat
from data import Tokenizer
from model import GPT, ModelConfig, add_tokens
from sft_data import SFTData, SFTLoader, epoch_batches, micro_batches, read_json, split_files
from train import (CheckpointWriter, CSVLog, WSDSchedule, choose_micro_batch, format_duration, list_checkpoints,
                   rng_state, set_rng_state, setup_device, try_compile)

DEFAULTS = dict(batch_size=64, epochs=2.0, lr=1e-4, warmup_frac=0.03, final_lr=0.0, seed=0, bucket=64,
                pad_multiple=64, beta1=0.9, beta2=0.95, grad_clip=1.0)
SAMPLE_PROMPTS = ["What is photosynthesis?", "Give me three tips for staying focused while studying."]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Supervised fine-tuning with the chat format")
    p.add_argument("--init", default=None, help="pretrained weights: a checkpoint, a run directory (its latest "
                                                "regular checkpoint) or an exported folder; not needed to resume")
    p.add_argument("--data-dir", required=True, help="SFT data prepared by sft_data.py (Drive)")
    p.add_argument("--stage-dir", default=None, help="local copy of --data-dir, made if missing")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--local-ckpt-dir", default=None, help="write checkpoints here first, copy to --run-dir "
                                                          "in the background")
    for k in ("batch_size", "seed", "bucket", "pad_multiple"):
        p.add_argument("--" + k.replace("_", "-"), type=int, default=None)
    for k in ("epochs", "lr", "warmup_frac", "final_lr", "beta1", "beta2", "grad_clip"):
        p.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="default: epochs x steps per epoch")
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--ckpt-interval-min", type=float, default=20.0)
    p.add_argument("--keep-last", type=int, default=1)
    p.add_argument("--halt-at-step", type=int, default=None)
    p.add_argument("--sample-prompt", nargs="+", default=SAMPLE_PROMPTS)
    p.add_argument("--sample-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--no-hellaswag", action="store_true", help="skip HellaSwag before and after fine-tuning")
    p.add_argument("--hellaswag-file", default=None)
    p.add_argument("--hellaswag-batch", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--peak-tflops", type=float, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    return p


def stage(data_dir: Path, stage_dir: Path | None) -> Path:
    if stage_dir is None:
        return data_dir
    stage_dir.mkdir(parents=True, exist_ok=True)
    for name in ["meta.json"] + split_files("train") + split_files("val"):
        src, dst = data_dir / name, stage_dir / name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size or name == "meta.json":
            shutil.copyfile(src, dst)
    return stage_dir


def token_loss_sum(logits, y, real_vocab_size: int):
    real = logits[..., :real_vocab_size].float()
    return F.cross_entropy(real.reshape(-1, real_vocab_size), y.reshape(-1), ignore_index=IGNORE_INDEX,
                           reduction="sum")


def backward_batch(model, data: SFTData, indices, micro: int, device, amp, scale=lambda t: t,
                   pad_multiple: int = 1) -> tuple[torch.Tensor, int, int, int]:
    """Accumulate the gradient of the mean loss over all assistant tokens of a global batch: the summed token
    losses of every micro-batch are divided by the number of assistant tokens of the whole batch. Returns the
    summed loss, the number of assistant tokens, of real input positions and of padded positions."""
    n_targets = int(data.n_targets[indices].sum())
    real_vocab = model.cfg.real_vocab_size
    total = torch.zeros((), device=device)
    real = positions = 0
    for m in micro_batches(indices, micro):
        x, y = data.batch(m, pad_multiple)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with amp():
            logits, _ = model(x)
        s = token_loss_sum(logits, y, real_vocab)
        scale(s / n_targets).backward()
        total += s.detach()
        real += int((data.lengths[m] - 1).sum())
        positions += x.numel()
    return total, n_targets, real, positions


@torch.no_grad()
def eval_loss(model, data: SFTData, batches, micro: int, device, amp, pad_multiple: int = 1) -> tuple[float, int]:
    model.eval()
    total, count = torch.zeros((), device=device, dtype=torch.float64), 0
    for b in batches:
        for m in micro_batches(b, micro):
            x, y = data.batch(m, pad_multiple)
            with amp():
                logits, _ = model(x.to(device))
            total += token_loss_sum(logits, y.to(device), model.cfg.real_vocab_size).double()
            count += int(data.n_targets[m].sum())
    model.train()
    return total.item() / max(count, 1), count


@torch.no_grad()
def chat_samples(model, tok, fmt: ChatFormat, prompts, max_new_tokens, temperature, top_k, device, dtype,
                 seed) -> list[str]:
    from sample import Settings, generate_from, make_generator
    model.eval()
    s = Settings(max_new_tokens, temperature, top_k, None, 1, seed)
    out = []
    for i, prompt in enumerate(prompts):
        prefix = fmt.prompt(tok, [{"role": "user", "content": prompt}])
        ids = generate_from(model, tok, prefix, s, make_generator(device, seed + i), device, dtype,
                            stop={fmt.end_id, fmt.eot_id})
        out.append(f"USER: {prompt}\nASSISTANT: {tok.decode(ids)}")
    model.train()
    return out


def hellaswag_eval(model, tok, args, device, amp, data_dir: Path):
    import hellaswag
    path = args.hellaswag_file or hellaswag.download(data_dir)
    t0 = time.time()
    r = hellaswag.evaluate(model, tok, hellaswag.load(path), device, amp, args.hellaswag_batch)
    r["seconds"] = time.time() - t0
    return r


def load_init(source):
    from sample import read_weights
    state, cfg, info = read_weights(source)
    return state, cfg, info


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    dev = setup_device(args)
    device, dtype = dev["device"], dev["dtype"]
    use_fp16 = dtype == torch.float16

    def amp():
        return torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else nullcontext()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    existing = list_checkpoints(run_dir)
    ckpt_path = existing[-1][2] if existing else None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path else None
    old = ckpt["train_config"] if ckpt else {}
    explicit = {k for k in DEFAULTS if getattr(args, k) is not None}
    for k, v in DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, old.get(k, v))
    if ckpt is None and args.init is None:
        raise SystemExit(f"no checkpoint in {run_dir}: pass --init with the pretrained model")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    drive_data = Path(args.data_dir)
    data_dir = stage(drive_data, Path(args.stage_dir) if args.stage_dir else None)
    meta = read_json(data_dir / "meta.json")
    fmt = ChatFormat.from_meta(meta)
    tok = Tokenizer.from_meta(meta)
    train_data, val_data = SFTData(data_dir, "train"), SFTData(data_dir, "val")

    init_info = old.get("init_info")
    if ckpt:
        cfg = ModelConfig.from_dict(ckpt["model_config"])
        model = GPT(cfg)
        model.load_state_dict(ckpt["model"])
    else:
        state, cfg, info = load_init(args.init)
        if cfg.real_vocab_size != tok.vocab_size or cfg.vocab_size < fmt.real_vocab_size:
            raise SystemExit(f"{args.init} is not a GPT-2-tokenizer model with room for the chat tokens "
                             f"(vocabulary {cfg.real_vocab_size}/{cfg.vocab_size})")
        if cfg.block_size + 1 < int(train_data.lengths.max()):
            raise SystemExit(f"the data holds conversations of {int(train_data.lengths.max())} tokens, longer "
                             f"than the context of {cfg.block_size}")
        model = GPT(cfg)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or set(missing) - {"lm_head.weight"}:
            raise SystemExit(f"weights do not match the model: missing {missing}, unexpected {unexpected}")
        init_info = {"source": str(args.init), "name": info["name"], "step": info["step"], "tokens": info["tokens"]}
        add_tokens(model, fmt.real_vocab_size)
    args.init_info = init_info
    model.to(device)
    T = cfg.block_size

    loader = SFTLoader(train_data, args.batch_size, args.seed, args.bucket)
    if args.max_steps is not None:
        max_steps = args.max_steps
    elif ckpt and "max_steps" in ckpt:
        max_steps = ckpt["max_steps"]
    else:
        max_steps = math.ceil(args.epochs * loader.steps_per_epoch)
    warmup = max(1, round(args.warmup_frac * max_steps))
    schedule = WSDSchedule(args.lr, warmup, warmup, max_steps, args.final_lr)

    if args.micro_batch:
        micro = args.micro_batch
    elif device == "cuda":
        micro = choose_micro_batch("small", dev["mem"], T, args.batch_size)
    else:
        micro = min(args.batch_size, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=0.0,
                                  fused=device == "cuda")
    scaler = torch.amp.GradScaler(device, enabled=use_fp16)
    step, train_time, seen = 0, 0.0, {"conversations": 0, "tokens": 0, "targets": 0}
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        loader.load_state_dict(ckpt["train_loader"])
        set_rng_state(ckpt["rng"])
        step, train_time, seen = ckpt["step"], ckpt["train_time"], ckpt["seen"]
        changed = {k: (old.get(k), getattr(args, k)) for k in explicit if old.get(k) != getattr(args, k)}
        print(f"resumed from {ckpt_path.name} at step {step}" + (f"; changed settings: {changed}" if changed else ""))
        prev = (ckpt.get("device"), ckpt.get("micro_batch"))
        if prev[0] and prev != (dev["name"], micro):
            print(f"previous session: {prev[0]}, micro-batch {prev[1]}; now: {dev['name']}, micro-batch {micro} "
                  f"(same {args.batch_size} conversations per step)")
        del ckpt

    print(f"device: {dev['name']} | dtype: {str(dtype).removeprefix('torch.')}"
          + (f" | peak {dev['peak'] / 1e12:.1f} TFLOPS" if dev["peak"] else ""))
    print(f"init: {init_info['name']} (pretraining step {init_info['step']}) | {model.num_params() / 1e6:.1f}M "
          f"params | chat vocabulary {fmt.real_vocab_size} of {cfg.vocab_size} rows")
    print(f"data: {len(train_data):,} training conversations ({int(train_data.n_targets.sum()):,} assistant tokens), "
          f"{len(val_data):,} validation conversations")
    print(f"batch: {args.batch_size} conversations = micro-batch {micro} x {math.ceil(args.batch_size / micro)} | "
          f"steps: {max_steps} ({max_steps / loader.steps_per_epoch:.2f} epochs of {loader.steps_per_epoch}) | "
          f"lr {args.lr:g}, warmup {warmup}, linear decay to {args.final_lr:g}")
    (run_dir / "config.json").write_text(json.dumps(
        {"model": cfg.to_dict(), "train": vars(args), "micro_batch": micro, "max_steps": max_steps,
         "warmup_steps": warmup, "steps_per_epoch": loader.steps_per_epoch, "device": dev["name"],
         "chat": fmt.to_meta(), "data": {k: meta["splits"][k] for k in ("train", "val")}}, indent=2, default=str))

    resumed_at = step if step > 0 else None
    train_log = CSVLog(run_dir / "train.csv", ["step", "epoch", "conversations", "tokens", "loss", "lr", "grad_norm",
                                               "tok_per_s", "padding", "mfu", "elapsed_s"], resumed_at)
    val_log = CSVLog(run_dir / "val.csv", ["step", "val_loss", "targets", "elapsed_s"], resumed_at)
    hs_log = CSVLog(run_dir / "hellaswag.csv", ["step", "model", "n", "acc", "acc_norm"], resumed_at)
    samples_path = run_dir / "samples.txt"
    val_batches = epoch_batches(val_data.lengths, args.eval_batch_size, 0, 0, args.bucket)
    fixed_val = val_batches[:args.eval_batches]
    writer = CheckpointWriter(run_dir, args.local_ckpt_dir, args.keep_last)

    if step == 0 and not args.no_hellaswag:
        base = GPT(ModelConfig.from_dict({**cfg.to_dict(), "real_vocab_size": tok.vocab_size})).to(device)
        base.load_state_dict(model.state_dict())
        base.eval()
        try:
            r = hellaswag_eval(base, tok, args, device, amp, drive_data)
            hs_log.write({"step": 0, "model": "base", "n": r["n"], "acc": f"{r['acc']:.5f}",
                          "acc_norm": f"{r['acc_norm']:.5f}"})
            print(f"HellaSwag, base model: acc {r['acc']:.4f} | acc_norm {r['acc_norm']:.4f} ({r['seconds']:.0f}s)")
        except Exception as e:
            print(f"warning: HellaSwag is unavailable ({e}); fine-tuning continues without it")
            args.no_hellaswag = True
        del base

    try:
        compiled, is_compiled = try_compile(model, (micro, args.pad_multiple), device, amp,
                                            enabled=not args.no_compile and device == "cuda")
    except torch.OutOfMemoryError:
        raise SystemExit(f"out of GPU memory with micro-batch {micro}: pass a smaller --micro-batch")
    if is_compiled:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    print(f"torch.compile: {'on' if is_compiled else 'off'}")
    params = list(model.parameters())

    def checkpoint():
        t0 = time.time()
        name = writer.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(), "step": step, "train_loader": loader.state_dict(),
                            "rng": rng_state(), "model_config": cfg.to_dict(), "train_config": vars(args),
                            "train_time": train_time, "seen": seen, "tokens": seen["tokens"], "device": dev["name"],
                            "micro_batch": micro, "max_steps": max_steps}, "regular")
        print(f"saved {name} in {time.time() - t0:.1f}s")
        return time.time() - t0

    def run_eval():
        t0 = time.time()
        loss, n = eval_loss(model, val_data, fixed_val, micro, device, amp, args.pad_multiple)
        val_log.write({"step": step, "val_loss": f"{loss:.5f}", "targets": n, "elapsed_s": f"{train_time:.1f}"})
        texts = chat_samples(model, tok, fmt, args.sample_prompt, args.sample_tokens, args.temperature, args.top_k,
                             device, dtype if device == "cuda" else None, args.seed + step)
        with samples_path.open("a") as f:
            f.write(f"=== step {step} | val loss {loss:.4f}\n" + "\n---\n".join(texts) + "\n\n")
        print(f"step {step} | val loss {loss:.4f} ({n:,} assistant tokens)")
        for t in texts:
            print("  " + t[:300].replace("\n", " | "))
        return time.time() - t0

    flops_per_position = model.flops_per_token()
    step_times, eval_times = [], []
    last_ckpt = time.time()
    t_interval, paused = time.time(), 0.0
    acc = {"loss": torch.zeros((), device=device), "targets": 0, "real": 0, "positions": 0, "steps": 0}
    session_start = step
    if step == 0:
        eval_times.append(run_eval())
        t_interval = time.time()

    while step < max_steps:
        lr = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = loader.next_batch()
        loss_sum, n_targets, real, positions = backward_batch(compiled, train_data, indices, micro, device, amp,
                                                              scaler.scale, args.pad_multiple)
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        seen["conversations"] += len(indices)
        seen["tokens"] += real
        seen["targets"] += n_targets
        acc["loss"] += loss_sum
        acc["targets"] += n_targets
        acc["real"] += real
        acc["positions"] += positions
        acc["steps"] += 1

        if step % args.log_interval == 0 or step == max_steps or step == session_start + 1:
            if device == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            dt = now - t_interval - paused
            train_time += now - t_interval
            loss_val = acc["loss"].item() / acc["targets"]
            if not math.isfinite(loss_val):
                raise RuntimeError(f"loss is {loss_val} at step {step}")
            tok_s = acc["real"] / dt
            mfu = flops_per_position * acc["positions"] / dt / dev["peak"] if dev["peak"] else float("nan")
            padding = 1 - acc["real"] / acc["positions"]
            if step - acc["steps"] > session_start:
                step_times.append(dt / acc["steps"])
            eta = format_duration((max_steps - step) * statistics.median(step_times)) if step_times else "?"
            epoch = step / loader.steps_per_epoch
            print(f"step {step}/{max_steps} | epoch {epoch:.2f} | loss {loss_val:.4f} | lr {lr:.2e} | "
                  f"norm {grad_norm.item():.3f} | {tok_s / 1e3:.0f}k tok/s | padding {padding:.1%} | "
                  f"mfu {mfu:.1%} | eta {eta}")
            train_log.write({"step": step, "epoch": f"{epoch:.4f}", "conversations": seen["conversations"],
                             "tokens": seen["tokens"], "loss": f"{loss_val:.5f}", "lr": f"{lr:.6e}",
                             "grad_norm": f"{grad_norm.item():.5f}", "tok_per_s": f"{tok_s:.1f}",
                             "padding": f"{padding:.5f}", "mfu": f"{mfu:.5f}", "elapsed_s": f"{train_time:.1f}"})
            acc = {"loss": torch.zeros((), device=device), "targets": 0, "real": 0, "positions": 0, "steps": 0}
            t_interval, paused = time.time(), 0.0

        extra = 0.0
        if step % args.eval_interval == 0 or step == max_steps:
            e = run_eval()
            eval_times.append(e)
            extra += e
        if step == max_steps:
            t0 = time.time()
            full, n = eval_loss(model, val_data, val_batches, micro, device, amp, args.pad_multiple)
            final = {"step": step, "val_loss_full": full, "val_targets": n, "val_conversations": len(val_data),
                     "seen": seen, "init": init_info}
            print(f"full validation split: loss {full:.4f} over {n:,} assistant tokens")
            if not args.no_hellaswag:
                try:
                    r = hellaswag_eval(model, tok, args, device, amp, drive_data)
                    hs_log.write({"step": step, "model": "sft", "n": r["n"], "acc": f"{r['acc']:.5f}",
                                  "acc_norm": f"{r['acc_norm']:.5f}"})
                    final["hellaswag"] = r
                    print(f"HellaSwag, fine-tuned model: acc {r['acc']:.4f} | acc_norm {r['acc_norm']:.4f}")
                except Exception as e:
                    print(f"warning: HellaSwag is unavailable ({e})")
            (run_dir / "final.json").write_text(json.dumps(final, indent=2))
            extra += time.time() - t0
        halt = args.halt_at_step is not None and step >= args.halt_at_step
        if step == max_steps or halt or time.time() - last_ckpt >= args.ckpt_interval_min * 60:
            extra += checkpoint()
            last_ckpt = time.time()
        paused += extra
        if halt:
            print(f"halted at step {step} as requested")
            break

    writer.close()
    if step_times:
        st = statistics.median(step_times)
        ev = statistics.median(eval_times) if eval_times else 0.0
        n_evals = max_steps // args.eval_interval
        print(f"steady state: {st:.3f}s/step")
        print(f"estimated duration for {max_steps} steps on {dev['name']}: "
              f"{format_duration(max_steps * st + n_evals * ev)} (training {format_duration(max_steps * st)} + "
              f"{n_evals} evals x {ev:.1f}s), plus checkpoints, compilation, HellaSwag and the final evaluation")
    if writer.freed:
        print(f"reminder: {writer.freed / 1e9:.1f} GB of rotated checkpoints were deleted from {run_dir}; on Google "
              "Drive they stay in the trash until it is emptied")
    return step


if __name__ == "__main__":
    main()
