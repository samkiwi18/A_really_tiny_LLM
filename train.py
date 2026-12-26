import argparse
import csv
import json
import math
import os
import queue
import random
import re
import shutil
import statistics
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from data import ShardLoader, Tokenizer, read_json, shard_files, stage_shards
from model import GPT, ModelConfig, get_config

PEAK_FLOPS = [
    (r"RTX PRO 6000.*Server", 480e12),
    (r"RTX PRO 6000.*Max-Q", 438.9e12),
    (r"RTX PRO 6000", 503.8e12),
    (r"H100", 989.4e12),
    (r"A100", 312e12),
    (r"\bL4\b", 121e12),
    (r"\bT4\b", 65e12),
]

TOKENS_PER_GB = {"tiny": 800, "small": 400}


def peak_flops_for(name: str) -> float | None:
    for pattern, flops in PEAK_FLOPS:
        if re.search(pattern, name):
            return flops
    return None


def choose_micro_batch(preset: str, mem_bytes: float, seq_len: int, global_seqs: int) -> int:
    budget_seqs = TOKENS_PER_GB.get(preset, TOKENS_PER_GB["small"]) * mem_bytes / 1e9 / seq_len
    b = 1
    while b * 2 <= min(budget_seqs, global_seqs) and global_seqs % (b * 2) == 0:
        b *= 2
    return b


class WSDSchedule:
    def __init__(self, peak_lr: float, warmup_steps: int, decay_start: int, max_steps: int, final_lr: float = 0.0):
        assert 0 <= warmup_steps <= decay_start <= max_steps, "need warmup <= decay_start <= max_steps"
        self.peak_lr, self.warmup_steps = peak_lr, warmup_steps
        self.decay_start, self.max_steps, self.final_lr = decay_start, max_steps, final_lr

    @classmethod
    def from_fraction(cls, peak_lr, warmup_steps, max_steps, decay_frac, final_lr=0.0):
        decay_start = max(warmup_steps, max_steps - round(decay_frac * max_steps))
        return cls(peak_lr, warmup_steps, decay_start, max_steps, final_lr)

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        if step < self.decay_start:
            return self.peak_lr
        if step >= self.max_steps:
            return self.final_lr
        frac = (self.max_steps - step) / (self.max_steps - self.decay_start)
        return self.final_lr + (self.peak_lr - self.final_lr) * frac


class CSVLog:
    def __init__(self, path: Path, fields: list[str], keep_until_step: int | None):
        self.path, self.fields = path, fields
        rows = []
        if keep_until_step is not None and path.exists():
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) <= keep_until_step]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def write(self, row: dict):
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


CKPT_RE = re.compile(r"ckpt_(decay_)?(\d+)\.pt$")


def list_checkpoints(run_dir: Path) -> list[tuple[int, bool, Path]]:
    found = []
    for p in run_dir.glob("ckpt_*.pt"):
        m = CKPT_RE.search(p.name)
        if m:
            found.append((int(m.group(2)), bool(m.group(1)), p))
    return sorted(found)


def checkpoint_name(step: int, kind: str) -> str:
    return {"regular": f"ckpt_{step:07d}.pt", "decay": f"ckpt_decay_{step:07d}.pt",
            "snapshot": f"snapshot_{step:07d}.pt"}[kind]


def rotate(run_dir: Path, keep_last: int) -> int:
    regular = [p for _, perm, p in list_checkpoints(run_dir) if not perm]
    freed = 0
    for old in regular[:-keep_last]:
        freed += old.stat().st_size
        old.unlink(missing_ok=True)
    return freed


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_copy(src: Path, dst: Path, retries: int = 5, wait: float = 30.0):
    for attempt in range(retries + 1):
        try:
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            return
        except OSError as e:
            if attempt == retries:
                raise
            print(f"copy of {src.name} to {dst.parent} failed ({e!r}); retrying in {wait:.0f}s")
            time.sleep(wait)


class CheckpointWriter:
    """Writes checkpoints and snapshots into run_dir (Drive). With a local directory, each file is written there
    first and copied to run_dir by a background thread; it counts as saved, and older regular checkpoints are
    rotated out, only once the copy is complete, so run_dir always holds complete files only."""

    def __init__(self, run_dir: Path, local_dir: Path | None, keep_last: int):
        self.run_dir, self.keep_last = Path(run_dir), keep_last
        self.local_dir = Path(local_dir) if local_dir else None
        self.freed, self.error, self.copy_s = 0, None, 0.0
        if self.local_dir:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            for stale in self.local_dir.glob("*.pt*"):
                stale.unlink()
            self.q = queue.Queue()
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def save(self, obj: dict, kind: str) -> str:
        if self.error:
            raise RuntimeError(f"copying a checkpoint to {self.run_dir} failed: {self.error!r}")
        name = checkpoint_name(obj["step"], kind)
        if self.local_dir is None:
            atomic_save(obj, self.run_dir / name)
            self._done(kind)
            return name
        atomic_save(obj, self.local_dir / name)
        self.q.put((name, kind))
        return name + " (copying to Drive in the background)"

    def _done(self, kind: str):
        if kind == "regular":
            self.freed += rotate(self.run_dir, self.keep_last)

    def _run(self):
        while (item := self.q.get()) is not None:
            name, kind = item
            src = self.local_dir / name
            try:
                if self.error is None:
                    t0 = time.time()
                    atomic_copy(src, self.run_dir / name)
                    self.copy_s += time.time() - t0
                    self._done(kind)
            except Exception as e:
                self.error = e
            finally:
                src.unlink(missing_ok=True)

    def close(self):
        if self.local_dir:
            self.q.put(None)
            self.thread.join()
        if self.error:
            raise RuntimeError(f"copying a checkpoint to {self.run_dir} failed: {self.error!r}")


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def make_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    for name in ("flash", "mem_efficient", "cudnn"):
        enable = getattr(torch.backends.cuda, f"enable_{name}_sdp", None)
        if enable is not None:
            enable(False)
    torch.backends.cuda.enable_math_sdp(True)


def setup_device(args):
    if args.device == "cpu" or not torch.cuda.is_available():
        return dict(device="cpu", name="cpu", dtype=torch.float32, peak=None, mem=None)
    props = torch.cuda.get_device_properties(0)
    bf16 = (props.major, props.minor) >= (8, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    peak = args.peak_tflops * 1e12 if args.peak_tflops else peak_flops_for(props.name)
    return dict(device="cuda", name=props.name, dtype=torch.bfloat16 if bf16 else torch.float16,
                peak=peak, mem=props.total_memory)


@torch.no_grad()
def evaluate(model, loader, batches: int, device, amp) -> float:
    model.eval()
    loader.reset()
    total = torch.zeros((), device=device)
    for _ in range(batches):
        x, y = loader.next_batch(device)
        with amp():
            _, loss = model(x, y)
        total += loss.float()
    model.train()
    return total.item() / batches


def bits_per_char(loss: float, chars_per_token: float | None) -> float:
    return loss / math.log(2) / chars_per_token if chars_per_token else float("nan")


@torch.no_grad()
def generate_samples(model, tok: Tokenizer, prompt: str, n: int, max_new_tokens: int, temperature: float,
                     top_k: int, device, amp, seed: int) -> list[str]:
    model.eval()
    prefix = [tok.eot_id] + tok.encode(prompt)
    idx = torch.tensor([prefix] * n, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    with amp():
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, generator=gen)
    model.train()
    texts = []
    for row in out.tolist():
        body = row[1:]
        tail = body[len(prefix) - 1:]
        if tok.eot_id in tail:
            body = body[:len(prefix) - 1 + tail.index(tok.eot_id)]
        texts.append(tok.decode(body))
    return texts


def try_compile(model, batch_shape, device, amp, enabled: bool):
    if not enabled:
        return model, False
    try:
        compiled = torch.compile(model, dynamic=False)
        x = torch.zeros(batch_shape, dtype=torch.long, device=device)
        with amp():
            _, loss = compiled(x, x)
        loss.backward()
        model.zero_grad(set_to_none=True)
        return compiled, True
    except torch.OutOfMemoryError:
        raise
    except Exception as e:
        msg = str(e).strip().splitlines()[0][:300] if str(e).strip() else ""
        print(f"WARNING: torch.compile failed ({type(e).__name__}: {msg}); training continues without it")
        model.zero_grad(set_to_none=True)
        torch._dynamo.reset()
        return model, False


PRESET_DEFAULTS = {
    "tiny": dict(batch_tokens=131072, max_tokens=0.7e9, lr=1e-3, warmup_steps=300, keep_last=2, keep_every=0,
                 sample_prompt=["Once upon a time"], snapshot_dtype="float32", hellaswag_every=0),
    "small": dict(batch_tokens=524288, max_tokens=10e9, lr=6e-4, warmup_steps=715, keep_last=1, keep_every=1000,
                  sample_prompt=["The theory of relativity", "In 1492,", "Photosynthesis is"],
                  snapshot_dtype="bfloat16", hellaswag_every=1000),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the GPT model with WSD schedule and resumable checkpoints.")
    p.add_argument("--model", default=None, choices=list(PRESET_DEFAULTS),
                   help="preset; also selects the defaults marked [preset] (default: tiny, or the checkpoint's)")
    p.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE", help="model config overrides")
    p.add_argument("--data-dir", required=True, help="data directory (for FineWeb-Edu: the one on Drive)")
    p.add_argument("--stage-dir", default=None,
                   help="local disk directory: shards are copied (TinyStories) or staged lazily (FineWeb-Edu) here")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--local-ckpt-dir", default=None,
                   help="write checkpoints here first and copy them to --run-dir in the background")
    p.add_argument("--resume-from", default=None, help="checkpoint to resume from instead of the latest in run-dir")
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    p.add_argument("--peak-tflops", type=float, default=None, help="override the GPU peak used for MFU")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--data-wait-timeout", type=float, default=4 * 3600,
                   help="seconds to wait for a shard still in preparation")

    p.add_argument("--batch-tokens", type=int, default=None, help="[preset] tokens per optimizer step")
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--max-tokens", type=float, default=None, help="[preset] training token budget")
    p.add_argument("--max-steps", type=int, default=None, help="overrides --max-tokens")
    p.add_argument("--lr", type=float, default=None, help="[preset] peak learning rate")
    p.add_argument("--final-lr", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=None, help="[preset]")
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--samples", type=int, default=2, help="samples per prompt")
    p.add_argument("--sample-prompt", nargs="+", default=None, help="[preset] prompts for the periodic samples")
    p.add_argument("--sample-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--hellaswag-every", type=int, default=None,
                   help="[preset] HellaSwag on a fixed subset every N steps, on the full set at the end (0: off)")
    p.add_argument("--hellaswag-subset", type=int, default=1000)
    p.add_argument("--hellaswag-file", default=None, help="default: downloaded once into --data-dir")
    p.add_argument("--hellaswag-batch", type=int, default=8, help="examples per forward pass")

    p.add_argument("--ckpt-interval-min", type=float, default=20.0)
    p.add_argument("--keep-last", type=int, default=None, help="[preset] regular checkpoints kept")
    p.add_argument("--keep-every", type=int, default=None,
                   help="[preset] also save a weights-only snapshot_XXXXXXX.pt every N steps, never deleted (0: off)")
    p.add_argument("--snapshot-dtype", default=None, choices=["float32", "bfloat16"], help="[preset]")
    p.add_argument("--halt-at-step", type=int, default=None, help="save a checkpoint and stop at this step")
    p.add_argument("--estimate-tokens", type=float, default=None,
                   help="token budget for the duration estimate (default: the planned run)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.deterministic:
        make_deterministic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = setup_device(args)
    device, dtype = dev["device"], dev["dtype"]
    use_fp16 = dtype == torch.float16

    def amp():
        return torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else nullcontext()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.resume_from) if args.resume_from else None
    if ckpt_path is None:
        existing = list_checkpoints(run_dir)
        ckpt_path = existing[-1][2] if existing else None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path else None
    if ckpt and "optimizer" not in ckpt:
        raise SystemExit(f"{ckpt_path.name} holds only model weights and cannot be resumed")
    if ckpt and args.resume_from:
        newer = [p.name for s, perm, p in list_checkpoints(run_dir) if not perm and s > ckpt["step"]]
        if newer:
            raise SystemExit(f"{run_dir} already holds later checkpoints {newer}: "
                             "use a new --run-dir when resuming from an earlier checkpoint")
    old = ckpt["train_config"] if ckpt else {}
    explicit_max_steps = args.max_steps is not None
    args.model = args.model or old.get("model") or "tiny"
    for key, value in PRESET_DEFAULTS[args.model].items():
        if getattr(args, key) is None:
            setattr(args, key, old.get(key, value) if ckpt else value)

    meta = read_json(Path(args.data_dir) / "meta.json") or {}
    stream = meta.get("tokenizer") == "gpt2"
    if stream:
        from fineweb import ShardStream, available_sequences, state_path
        drive_data = Path(args.data_dir)
        local_data = Path(args.stage_dir) if args.stage_dir else drive_data
        remote = drive_data if local_data.resolve() != drive_data.resolve() else None
        tok = Tokenizer.from_data_dir(drive_data)
    else:
        data_dir = stage_shards(args.data_dir, args.stage_dir) if args.stage_dir else Path(args.data_dir)
        train_files, val_files = shard_files(data_dir, "train"), shard_files(data_dir, "val")
        tok = Tokenizer.from_data_dir(data_dir)

    if ckpt:
        cfg = ModelConfig.from_dict(ckpt["model_config"])
    else:
        cfg = get_config(args.model, **parse_overrides(args.override))
    if tok.vocab_size != cfg.real_vocab_size:
        raise SystemExit(f"the tokenizer has {tok.vocab_size} tokens but the model expects {cfg.real_vocab_size}: "
                         f"pass --override vocab_size={tok.vocab_size}")
    T = cfg.block_size

    global_seqs = args.batch_tokens // T
    assert global_seqs >= 1, "--batch-tokens smaller than one sequence"
    if args.micro_batch:
        micro = args.micro_batch
    elif device == "cuda":
        micro = choose_micro_batch(args.model, dev["mem"], T, global_seqs)
    else:
        micro = min(global_seqs, 4)
    assert global_seqs % micro == 0, f"micro-batch {micro} must divide {global_seqs} sequences per step"
    accum = global_seqs // micro
    tokens_per_step = global_seqs * T

    data_note = None
    if explicit_max_steps:
        max_steps = args.max_steps
    elif ckpt and "max_steps" in ckpt:
        max_steps = ckpt["max_steps"]
    elif stream:
        max_steps = int(args.max_tokens // tokens_per_step)
    else:
        max_steps = math.ceil(args.max_tokens / tokens_per_step)
    if stream:
        seqs, source = available_sequences(local_data, remote, T)
        data_note = f"data: {seqs:,} sequences of {T} tokens available ({source})"
        fixed = ckpt and "max_steps" in ckpt and not explicit_max_steps
        if not fixed and seqs // global_seqs < max_steps:
            data_note += f"; max_steps lowered from {max_steps:,} to {seqs // global_seqs:,} to fit the data"
            max_steps = seqs // global_seqs
    schedule = WSDSchedule.from_fraction(args.lr, args.warmup_steps, max_steps, args.decay_frac, args.final_lr)

    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizer(args.lr, args.weight_decay, (args.beta1, args.beta2), device)
    scaler = torch.amp.GradScaler(device, enabled=use_fp16)
    chars_per_token = None
    if stream:
        train_loader = ShardStream(local_data, remote, "train", micro, T, seed=args.seed,
                                   wait_timeout=args.data_wait_timeout)
        val_loader = ShardStream(local_data, remote, "val", args.eval_batch_size, T, shuffle=False,
                                 delete_used=False, wait_timeout=args.data_wait_timeout)
        val_state = read_json(state_path(remote or local_data, "val")) or read_json(state_path(local_data, "val"))
        if not val_state or not val_state["done"]:
            raise SystemExit("the validation split is not prepared yet: run the prepare command first")
        chars_per_token = val_state["chars"] / val_state["tokens"]
        val_seqs = sum((r["tokens"] - 1) // T for r in val_state["shards"])
        train_tokens = seqs * T
    else:
        train_loader = ShardLoader(train_files, micro, T, seed=args.seed)
        val_loader = ShardLoader(val_files, args.eval_batch_size, T, shuffle=False)
        train_tokens = train_loader.total_tokens

    step, train_time = 0, 0.0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        train_loader.load_state_dict(ckpt["train_loader"])
        set_rng_state(ckpt["rng"])
        step, train_time = ckpt["step"], ckpt["train_time"]
        changed = {k: (old.get(k), v) for k, v in vars(args).items()
                   if k in ("batch_tokens", "lr", "warmup_steps", "decay_frac", "max_tokens", "max_steps",
                            "weight_decay", "seed") and old.get(k) != v}
        print(f"resumed from {ckpt_path.name} at step {step}" + (f"; changed settings: {changed}" if changed else ""))
        prev = (ckpt.get("device"), ckpt.get("micro_batch"))
        if prev[0] and prev != (dev["name"], micro):
            print(f"previous session: {prev[0]}, micro-batch {prev[1]}; now: {dev['name']}, micro-batch {micro} "
                  f"(same {tokens_per_step:,} tokens per step)")
        del ckpt

    n_params = model.num_params()
    print(f"device: {dev['name']} | dtype: {str(dtype).removeprefix('torch.')} | "
          f"peak: {dev['peak'] / 1e12:.1f} TFLOPS" if dev["peak"] else
          f"device: {dev['name']} | dtype: {str(dtype).removeprefix('torch.')} | peak: unknown (MFU not reported)")
    print(f"model: {n_params / 1e6:.1f}M params | vocab {cfg.vocab_size}"
          + (f" (real {cfg.real_vocab_size})" if cfg.padded else "") + f" | ctx {T}")
    if data_note:
        print(data_note)
    print(f"batch: {tokens_per_step:,} tokens = {micro} x {T} x {accum} accum | "
          f"steps: {max_steps} ({max_steps * tokens_per_step / 1e9:.3f}B tokens, "
          f"{max_steps * tokens_per_step / train_tokens:.2f} epochs)")
    print(f"schedule: warmup {schedule.warmup_steps}, constant until {schedule.decay_start}, "
          f"linear decay to {schedule.final_lr} at {max_steps}")
    (run_dir / "config.json").write_text(json.dumps(
        {"model": cfg.to_dict(), "train": vars(args), "micro_batch": micro, "grad_accum": accum,
         "max_steps": max_steps, "decay_start": schedule.decay_start, "device": dev["name"],
         "chars_per_token": chars_per_token}, indent=2))

    resumed_at = step if step > 0 else None
    train_log = CSVLog(run_dir / "train.csv",
                       ["step", "tokens", "loss", "lr", "grad_norm", "tok_per_s", "mfu", "elapsed_s"], resumed_at)
    val_log = CSVLog(run_dir / "val.csv", ["step", "tokens", "val_loss", "bpc", "elapsed_s"], resumed_at)
    samples_path = run_dir / "samples.txt"
    hs_all = hs_subset = hs_log = None
    if args.hellaswag_every:
        import hellaswag
        try:
            hs_all = hellaswag.load(args.hellaswag_file or hellaswag.download(args.data_dir))
        except Exception as e:
            print(f"warning: HellaSwag is unavailable ({e}); training continues without the HellaSwag evaluation. "
                  f"To compute it afterwards on the snapshots and the final checkpoint: "
                  f"python hellaswag.py --run-dir {run_dir} --data-dir {args.data_dir}")
        else:
            hs_subset = [hs_all[i] for i in hellaswag.fixed_subset(len(hs_all), args.hellaswag_subset)]
            hs_log = CSVLog(run_dir / "hellaswag.csv", ["step", "tokens", "n", "acc", "acc_norm", "elapsed_s"],
                            resumed_at)
    writer = CheckpointWriter(run_dir, args.local_ckpt_dir, args.keep_last)

    try:
        compiled, is_compiled = try_compile(model, (micro, T), device, amp,
                                            enabled=(not args.no_compile and device == "cuda"))
    except torch.OutOfMemoryError:
        raise SystemExit(f"out of GPU memory with micro-batch {micro}: pass a smaller --micro-batch "
                         f"(it must divide {global_seqs})")
    print(f"torch.compile: {'on' if is_compiled else 'off'}")
    params = [p for p in model.parameters()]

    def checkpoint(kind="regular"):
        t0 = time.time()
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "train_loader": train_loader.state_dict(), "rng": rng_state(),
                 "model_config": cfg.to_dict(), "train_config": vars(args), "train_time": train_time,
                 "tokens": step * tokens_per_step, "device": dev["name"], "micro_batch": micro,
                 "max_steps": max_steps}
        name = writer.save(state, kind)
        print(f"saved {name} in {time.time() - t0:.1f}s")
        return time.time() - t0

    def snapshot():
        t0 = time.time()
        weights = model.state_dict()
        if args.snapshot_dtype == "bfloat16":
            weights = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in weights.items()}
            weights["lm_head.weight"] = weights["tok_emb.weight"]
        name = writer.save({"model": weights, "step": step, "model_config": cfg.to_dict(),
                            "train_config": vars(args), "tokens": step * tokens_per_step}, "snapshot")
        print(f"saved {name} in {time.time() - t0:.1f}s")
        return time.time() - t0

    def run_eval():
        t0 = time.time()
        val_loss = evaluate(model, val_loader, args.eval_batches, device, amp)
        texts = []
        for i, prompt in enumerate(args.sample_prompt):
            texts += generate_samples(model, tok, prompt, args.samples, args.sample_tokens, args.temperature,
                                      args.top_k, device, amp, seed=args.seed + step + 1000 * i)
        bpc = bits_per_char(val_loss, chars_per_token)
        val_log.write({"step": step, "tokens": step * tokens_per_step, "val_loss": f"{val_loss:.5f}",
                       "bpc": f"{bpc:.5f}" if chars_per_token else "", "elapsed_s": f"{train_time:.1f}"})
        with samples_path.open("a") as f:
            f.write(f"=== step {step} | val loss {val_loss:.4f}\n" + "\n---\n".join(texts) + "\n\n")
        print(f"step {step} | val loss {val_loss:.4f}" + (f" | {bpc:.4f} bits/char" if chars_per_token else ""))
        for i, text in enumerate(texts):
            print(f"  sample {i + 1}: {text[:400]!r}")
        return time.time() - t0

    def run_hellaswag(examples):
        t0 = time.time()
        r = hellaswag.evaluate(model, tok, examples, device, amp, args.hellaswag_batch)
        hs_log.write({"step": step, "tokens": step * tokens_per_step, "n": r["n"], "acc": f"{r['acc']:.5f}",
                      "acc_norm": f"{r['acc_norm']:.5f}", "elapsed_s": f"{train_time:.1f}"})
        print(f"step {step} | HellaSwag ({r['n']:,} examples) acc {r['acc']:.4f} | acc_norm {r['acc_norm']:.4f}")
        return r, time.time() - t0

    step_times, eval_times, hs_times = [], [], []
    last_ckpt = time.time()
    t_interval, interval_steps, paused = time.time(), 0, 0.0
    loss_acc = torch.zeros((), device=device)
    session_start_step = step

    while step < max_steps:
        lr = schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for _ in range(accum):
            x, y = train_loader.next_batch(device)
            with amp():
                _, loss = compiled(x, y)
            loss = loss / accum
            loss_acc += loss.detach()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        interval_steps += 1

        if step % args.log_interval == 0 or step == max_steps or step == session_start_step + 1:
            if device == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            dt = now - t_interval - paused
            train_time += now - t_interval
            loss_val = loss_acc.item() / interval_steps
            if not math.isfinite(loss_val):
                raise RuntimeError(f"loss is {loss_val} at step {step}")
            tok_s = interval_steps * tokens_per_step / dt
            mfu = model.estimate_mfu(tok_s, dev["peak"]) if dev["peak"] else float("nan")
            if step - interval_steps > session_start_step:
                step_times.append(dt / interval_steps)
            eta = format_duration((max_steps - step) * statistics.median(step_times)) if step_times else "?"
            print(f"step {step}/{max_steps} | loss {loss_val:.4f} | lr {lr:.2e} | norm {grad_norm.item():.3f} | "
                  f"{tok_s / 1e3:.0f}k tok/s | mfu {mfu:.1%} | eta {eta}")
            train_log.write({"step": step, "tokens": step * tokens_per_step, "loss": f"{loss_val:.5f}",
                             "lr": f"{lr:.6e}", "grad_norm": f"{grad_norm.item():.5f}", "tok_per_s": f"{tok_s:.1f}",
                             "mfu": f"{mfu:.5f}", "elapsed_s": f"{train_time:.1f}"})
            loss_acc.zero_()
            t_interval, interval_steps, paused = time.time(), 0, 0.0

        extra = 0.0
        if step % args.eval_interval == 0 or step == max_steps:
            e = run_eval()
            eval_times.append(e)
            extra += e
        if hs_log and step < max_steps and step % args.hellaswag_every == 0:
            _, e = run_hellaswag(hs_subset)
            hs_times.append(e)
            extra += e
        if step == max_steps and stream:
            t0 = time.time()
            full_loss = evaluate(model, val_loader, val_seqs // args.eval_batch_size, device, amp)
            final = {"step": step, "tokens": step * tokens_per_step, "val_loss_full": full_loss,
                     "val_sequences": val_seqs // args.eval_batch_size * args.eval_batch_size,
                     "chars_per_token": chars_per_token, "bpc_full": bits_per_char(full_loss, chars_per_token)}
            print(f"full validation set: loss {full_loss:.4f} | {final['bpc_full']:.4f} bits/char")
            if hs_log:
                final["hellaswag"], _ = run_hellaswag(hs_all)
            (run_dir / "final.json").write_text(json.dumps(final, indent=2))
            extra += time.time() - t0
        if step == schedule.decay_start and schedule.decay_start < max_steps:
            extra += checkpoint("decay")
        if args.keep_every and step % args.keep_every == 0:
            extra += snapshot()
        halt = args.halt_at_step is not None and step >= args.halt_at_step
        if step == max_steps or halt or time.time() - last_ckpt >= args.ckpt_interval_min * 60:
            extra += checkpoint()
            last_ckpt = time.time()
        paused += extra
        if halt:
            print(f"halted at step {step} as requested")
            break

    t0 = time.time()
    writer.close()
    if args.local_ckpt_dir:
        print(f"checkpoints copied to {run_dir} (waited {time.time() - t0:.0f}s at the end, "
              f"{writer.copy_s:.0f}s of copying in the background)")
    if step_times:
        if args.estimate_tokens or not stream:
            target_tokens = args.estimate_tokens or args.max_tokens
            target_steps = math.ceil(target_tokens / tokens_per_step)
        else:
            target_steps = max_steps
            target_tokens = max_steps * tokens_per_step
        st = statistics.median(step_times)
        ev = statistics.median(eval_times) if eval_times else 0.0
        hs = statistics.median(hs_times) if hs_times else 0.0
        n_evals = target_steps // args.eval_interval
        n_hs = target_steps // args.hellaswag_every if hs_log else 0
        total = target_steps * st + n_evals * ev + n_hs * hs
        print(f"steady state: {st:.3f}s/step, {tokens_per_step / st / 1e3:.0f}k tok/s"
              + (f", mfu {model.estimate_mfu(tokens_per_step / st, dev['peak']):.1%}" if dev["peak"] else ""))
        print(f"estimated duration for {target_tokens / 1e9:.2f}B tokens ({target_steps} steps) on {dev['name']}: "
              f"{format_duration(total)} (training {format_duration(target_steps * st)} + "
              f"{n_evals} evals x {ev:.1f}s" + (f" + {n_hs} HellaSwag x {hs:.1f}s" if n_hs else "")
              + "), plus checkpoints and compilation")
    if writer.freed:
        print(f"reminder: {writer.freed / 1e9:.1f} GB of rotated checkpoints were deleted from {run_dir}; on Google "
              "Drive they stay in the trash and count against the quota until the trash is emptied")
    try:
        from plot import plot_run
        plot_run(run_dir, run_dir / "curves.png")
    except Exception as e:
        print(f"could not plot curves: {e}")
    return step


if __name__ == "__main__":
    main()
