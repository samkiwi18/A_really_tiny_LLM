import argparse
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from data import Tokenizer
from model import GPT, ModelConfig, mask_padded_vocab
from train import list_checkpoints


@dataclass
class Settings:
    max_new_tokens: int = 300
    temperature: float = 0.8
    top_k: int | None = 50
    top_p: float | None = None
    repetition_penalty: float = 1.0
    num_samples: int = 1
    seed: int = 1337
    best_of: int = 1
    show_candidates: bool = False
    lens: int = 0

    def describe(self) -> str:
        return " | ".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self))


def pick_device(device: str = "auto"):
    if device == "cpu" or not torch.cuda.is_available():
        return "cpu", None
    bf16 = torch.cuda.get_device_capability(0) >= (8, 0)
    return "cuda", (torch.bfloat16 if bf16 else None)


def resolve_source(source) -> Path:
    source = Path(source)
    if source.is_dir() and not (source / "model.safetensors").exists():
        regular = [p for _, permanent, p in list_checkpoints(source) if not permanent]
        if not regular:
            raise FileNotFoundError(f"no regular checkpoint (ckpt_XXXXXXX.pt) in {source}")
        return regular[-1]
    if not source.exists():
        raise FileNotFoundError(source)
    return source


def read_weights(source) -> tuple[dict, ModelConfig, dict]:
    source = resolve_source(source)
    if source.is_dir():
        from safetensors.torch import load_file
        meta = json.loads((source / "config.json").read_text())
        state = load_file(source / "model.safetensors")
        info = {"name": source.name, "path": source, "kind": "export", "step": meta.get("step"),
                "tokens": meta.get("tokens"), "data_dir": None}
        return state, ModelConfig.from_dict(meta["model"]), info
    ckpt = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    train_cfg = ckpt.get("train_config", {})
    dirs = [d for d in (train_cfg.get("stage_dir"), train_cfg.get("data_dir")) if d]
    data_dir = next((d for d in dirs if (Path(d) / "meta.json").exists()), dirs[0] if dirs else None)
    info = {"name": source.name, "path": source, "kind": "checkpoint", "step": ckpt["step"],
            "tokens": ckpt.get("tokens"), "data_dir": data_dir}
    return state, ModelConfig.from_dict(ckpt["model_config"]), info


def load_model(source, device: str = "cpu"):
    state, cfg, info = read_weights(source)
    model = GPT(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:
        raise RuntimeError(f"weights do not match the model: missing {missing}, unexpected {unexpected}")
    return model.to(device).eval(), cfg, info


def load_tokenizer(data_dir, info: dict) -> Tokenizer:
    candidates = [data_dir] if data_dir else []
    if info["kind"] == "export":
        candidates.append(info["path"])
    if info.get("data_dir"):
        candidates.append(info["data_dir"])
    for d in candidates:
        if d and (Path(d) / "meta.json").exists():
            return Tokenizer.from_data_dir(d)
    raise FileNotFoundError("tokenizer not found: pass --data-dir (the data directory used for training)")


class StreamPrinter:
    def __init__(self, tok: Tokenizer, out):
        self.tok, self.out, self.printed = tok, out, ""

    def update(self, ids, final: bool = False):
        text = self.tok.decode(ids)
        if not final:
            text = text.rstrip("\ufffd")
        if text.startswith(self.printed):
            self.out.write(text[len(self.printed):])
            self.out.flush()
            self.printed = text


def generate_one(model, tok: Tokenizer, prompt: str, s: Settings, generator, device: str, dtype=None,
                 out=None) -> list[int]:
    return generate_from(model, tok, [tok.eot_id] + tok.encode(prompt), s, generator, device, dtype, out)


def generate_from(model, tok: Tokenizer, prefix: list[int], s: Settings, generator, device: str, dtype=None,
                  out=None, stop: set[int] | None = None) -> list[int]:
    """New token ids after `prefix`, up to the first stop token (default: <|endoftext|>), which is not included.
    With s.best_of > 1, the candidate with the highest mean log-probability (see best_of_n)."""
    stop = {tok.eot_id} if stop is None else stop
    if s.best_of > 1:
        return best_of_n(model, tok, prefix, s, generator, device, dtype, out, stop)
    return sample_candidate(model, tok, prefix, s, generator, device, dtype, out, stop)[0]


def sample_candidate(model, tok: Tokenizer, prefix: list[int], s: Settings, generator, device: str, dtype,
                     out, stop: set[int]) -> tuple[list[int], int | None]:
    """New token ids after `prefix` and the stop token that ended them (None if max_new_tokens was reached)."""
    idx = torch.tensor([prefix], dtype=torch.long, device=device)
    amp = torch.autocast(device_type="cuda", dtype=dtype) if dtype is not None else nullcontext()
    printer = StreamPrinter(tok, out) if out is not None else None
    new = []
    with amp:
        for t in model.generate_stream(idx, s.max_new_tokens, temperature=s.temperature, top_k=s.top_k,
                                       top_p=s.top_p, repetition_penalty=s.repetition_penalty, generator=generator):
            t = int(t[0, 0])
            if t in stop:
                end = t
                break
            new.append(t)
            if printer:
                printer.update(new)
        else:
            end = None
    if printer:
        printer.update(new, final=True)
    return new, end


@torch.no_grad()
def score_candidate(model, prefix: list[int], new: list[int], end: int | None, device: str, dtype=None) -> float:
    """Mean log-probability of `new`, and of the stop token `end` if given, after `prefix`, at temperature 1 with no
    top-k or top-p filtering. Only the last block_size + 1 tokens are used as context."""
    targets = new + ([end] if end is not None else [])
    if not targets:
        return float("-inf")
    seq = (prefix + targets)[-(model.cfg.block_size + 1):]
    n = min(len(targets), len(seq) - 1)
    amp = torch.autocast(device_type="cuda", dtype=dtype) if dtype is not None else nullcontext()
    with amp:
        logits, _ = model(torch.tensor([seq[:-1]], dtype=torch.long, device=device))
    logits = mask_padded_vocab(logits[0, -n:].float(), model.cfg.real_vocab_size)
    logp = F.log_softmax(logits, dim=-1)
    target = torch.tensor(seq[-n:], dtype=torch.long, device=device)
    return logp.gather(1, target[:, None]).mean().item()


def best_of_n(model, tok: Tokenizer, prefix: list[int], s: Settings, generator, device: str, dtype=None, out=None,
              stop: set[int] | None = None, candidates: list | None = None) -> list[int]:
    """Sample s.best_of candidates one after the other and return the one with the highest mean log-probability
    (score_candidate); ties go to the first. The chosen candidate is written to `out` once it is known, after all
    candidates with their scores if s.show_candidates. `candidates`, if given, receives (ids, end, score) tuples."""
    stop = {tok.eot_id} if stop is None else stop
    found = []
    for _ in range(s.best_of):
        new, end = sample_candidate(model, tok, prefix, s, generator, device, dtype, None, stop)
        found.append((new, end, score_candidate(model, prefix, new, end, device, dtype)))
    best = max(range(len(found)), key=lambda i: (found[i][2], -i))
    if candidates is not None:
        candidates.extend(found)
    if out is not None:
        if s.show_candidates:
            for i, (new, _, score) in enumerate(found):
                mark = " (chosen)" if i == best else ""
                out.write(f"\n[candidate {i + 1}/{len(found)}, score {score:.3f}{mark}] {tok.decode(new)}")
            out.write("\n[chosen]\n")
        out.write(tok.decode(found[best][0]))
        out.flush()
    return found[best][0]


def chat_reply(model, tok: Tokenizer, messages: list[dict], s: Settings, generator, device: str, dtype=None,
               out=None, ids: dict | None = None) -> tuple[str, list[dict]]:
    """The next assistant message, and the conversation it answers after dropping the oldest exchanges that do not
    fit in the context together with room for the reply. `ids`, if given, receives the token ids of the prompt
    ("prefix") and of the reply ("new")."""
    from chat import fit_context
    fmt = tok.chat
    if fmt is None:
        raise ValueError("this model has no chat format: it is not a fine-tuned chat model")
    block = model.cfg.block_size
    kept, _ = fit_context(fmt, tok, messages, block - min(s.max_new_tokens, block // 2))
    prefix = fmt.prompt(tok, kept)
    room = replace(s, max_new_tokens=min(s.max_new_tokens, block - len(prefix)))
    new = generate_from(model, tok, prefix, room, generator, device, dtype, out, stop=set(fmt.special) | {fmt.eot_id})
    if ids is not None:
        ids.update(prefix=prefix, new=new)
    return tok.decode(new), kept


def write_lens(model, tok: Tokenizer, prefix: list[int], new: list[int], s: Settings, device: str, dtype, out):
    from logit_lens import lens_table
    out.write("\n" + lens_table(model, tok, prefix, new, s.lens, device, dtype) + "\n")


def make_generator(device: str, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def run_prompt(model, tok, prompt: str, s: Settings, generator, device, dtype, out=sys.stdout,
               stream: bool = True) -> list[str]:
    texts = []
    for i in range(s.num_samples):
        if s.num_samples > 1:
            out.write(f"\n--- sample {i + 1}/{s.num_samples} ---\n")
        out.write(prompt)
        out.flush()
        ids = generate_one(model, tok, prompt, s, generator, device, dtype, out=out if stream else None)
        text = tok.decode(ids)
        if not stream:
            out.write(text)
        out.write("\n")
        if s.lens:
            write_lens(model, tok, [tok.eot_id] + tok.encode(prompt), ids, s, device, dtype, out)
        out.flush()
        texts.append(prompt + text)
    return texts


HELP = """commands:
  :temp X        temperature (0 = greedy)
  :topk N|off    top-k filtering
  :topp P|off    nucleus sampling (0 < P <= 1)
  :rep X|off     repetition penalty (>= 1.0)
  :max N         maximum number of new tokens
  :n N           samples per prompt
  :best N        best-of-N: sample N candidates, keep the most likely
  :candidates on|off   also print every best-of-N candidate with its score
  :lens on|off|N logit lens: top-1 prediction of every layer for the first N tokens (on = 8)
  :seed N        reseed the random generator
  :show          current settings
  :help          this message
  :quit          exit
any other line is used as a prompt"""


def apply_command(line: str, s: Settings) -> str | None:
    parts = line[1:].split()
    if not parts:
        return "empty command, :help for the list"
    cmd, args = parts[0].lower(), parts[1:]
    off = bool(args) and args[0].lower() in ("off", "none", "0")
    try:
        if cmd in ("q", "quit", "exit"):
            return "quit"
        if cmd == "help":
            return HELP
        if cmd == "show":
            return s.describe()
        if not args:
            return f":{cmd} needs a value, :help for the list"
        if cmd == "lens":
            value = args[0].lower()
            if value in ("on", "off"):
                s.lens = 8 if value == "on" else 0
            elif value.isdigit():
                s.lens = int(value)
            else:
                return ":lens takes on, off or a number of tokens"
            return s.describe()
        if cmd == "candidates":
            if args[0].lower() not in ("on", "off"):
                return ":candidates takes on or off"
            s.show_candidates = args[0].lower() == "on"
            return s.describe()
        if cmd in ("temp", "temperature"):
            s.temperature = float(args[0])
        elif cmd in ("topk", "top_k"):
            s.top_k = None if off else int(args[0])
        elif cmd in ("topp", "top_p"):
            if args[0].lower() in ("off", "none"):
                s.top_p = None
            elif 0 < float(args[0]) <= 1:
                s.top_p = float(args[0])
            else:
                return "top-p must be in (0, 1]"
        elif cmd in ("rep", "repetition_penalty"):
            if off:
                s.repetition_penalty = 1.0
            elif float(args[0]) >= 1.0:
                s.repetition_penalty = float(args[0])
            else:
                return "repetition penalty must be >= 1.0"
        elif cmd in ("max", "max_new_tokens"):
            s.max_new_tokens = int(args[0])
        elif cmd in ("best", "best_of"):
            s.best_of = max(1, int(args[0]))
        elif cmd == "n":
            s.num_samples = max(1, int(args[0]))
        elif cmd == "seed":
            s.seed = int(args[0])
            return "reseed"
        else:
            return f"unknown command :{cmd}, :help for the list"
    except ValueError:
        return f"invalid value for :{cmd}: {args[0]!r}"
    return s.describe()


def repl(model, tok, s: Settings, device, dtype, read=input, out=sys.stdout):
    generator = make_generator(device, s.seed)
    out.write(f"{s.describe()}\ntype a prompt, or :help for commands\n")
    while True:
        try:
            line = read("> ")
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            return
        if not line.strip():
            continue
        if line.startswith(":"):
            msg = apply_command(line.strip(), s)
            if msg == "quit":
                return
            if msg == "reseed":
                generator = make_generator(device, s.seed)
                msg = s.describe()
            out.write(msg + "\n")
            continue
        try:
            run_prompt(model, tok, line, s, generator, device, dtype, out=out)
        except KeyboardInterrupt:
            out.write("\n[interrupted]\n")


CHAT_HELP = """commands:
  :reset         clear the conversation
  :history       show the conversation
  :best N        best-of-N: sample N candidate replies, keep the most likely
  :candidates on|off   also print every candidate with its score
  :lens on|off|N logit lens on the first N tokens of each reply (on = 8)
  :temp X
  :topk N|off,
  :topp P|off
  :rep X|off
  :max N
  :seed N
  :show
  :help
  :quit
any other line is a user message; the oldest exchanges are dropped when the conversation exceeds the context"""


def chat_repl(model, tok, s: Settings, device, dtype, system: str | None = None, read=input, out=sys.stdout):
    generator = make_generator(device, s.seed)
    start = [{"role": "system", "content": system}] if system else []
    history = list(start)
    out.write(f"{s.describe()}\ntype a message, or :help for commands\n")
    while True:
        try:
            line = read("user> ")
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            return history
        if not line.strip():
            continue
        if line.startswith(":"):
            cmd = line.strip().lower()
            if cmd == ":reset":
                history = list(start)
                out.write("conversation cleared\n")
                continue
            if cmd == ":history":
                for m in history:
                    out.write(f"[{m['role']}] {m['content']}\n")
                continue
            msg = CHAT_HELP if cmd == ":help" else apply_command(line.strip(), s)
            if msg == "quit":
                return history
            if msg == "reseed":
                generator = make_generator(device, s.seed)
                msg = s.describe()
            out.write(msg + "\n")
            continue
        if s.best_of > 1:
            out.write(f"[sampling {s.best_of} candidates]\n")
        out.write("assistant> ")
        out.flush()
        ids = {}
        try:
            reply, kept = chat_reply(model, tok, history + [{"role": "user", "content": line}], s, generator,
                                     device, dtype, out=out, ids=ids)
        except KeyboardInterrupt:
            out.write("\n[interrupted]\n")
            continue
        except ValueError as e:
            out.write(f"[{e}]\n")
            continue
        dropped = len(history) + 1 - len(kept)
        if dropped:
            out.write(f"\n[{dropped} oldest messages dropped to fit the context]")
        history = kept + [{"role": "assistant", "content": reply}]
        out.write("\n")
        if s.lens:
            write_lens(model, tok, ids["prefix"], ids["new"], s, device, dtype, out)


def compare(sources, data_dir, prompt: str, s: Settings, device, dtype, out=sys.stdout, stream=True):
    loaded = []
    for src in sources:
        _, _, info = read_weights(src)
        loaded.append((info["step"] if info["step"] is not None else -1, src))
    results = []
    for step, src in sorted(loaded, key=lambda x: x[0]):
        model, cfg, info = load_model(src, device)
        tok = load_tokenizer(data_dir, info)
        out.write(f"\n=== {info['name']} (step {info['step']:,}) ===\n" if info["step"] is not None
                  else f"\n=== {info['name']} ===\n")
        texts = run_prompt(model, tok, prompt, s, make_generator(device, s.seed), device, dtype, out=out,
                           stream=stream)
        results.append((info, texts))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return results


def build_parser():
    p = argparse.ArgumentParser(description="Generate text with a trained model.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--run-dir", help="use the latest regular checkpoint in this directory")
    src.add_argument("--ckpt", help="a checkpoint file (also ckpt_decay_*.pt) or an exported folder")
    src.add_argument("--compare", nargs="+", metavar="CKPT", help="same prompt and seed with several checkpoints")
    p.add_argument("--data-dir", help="data directory with the tokenizer used for training")
    p.add_argument("--prompt", default=None)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--chat", action="store_true", help="multi-turn chat with a fine-tuned model")
    p.add_argument("--system", default=None, help="system message for --chat")
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50, help="0 disables top-k")
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=1.0, help=">= 1.0 (1.0 disables repetition penalty)")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--best-of", type=int, default=1,
                   help="sample N candidates per reply or sample and keep the one with the highest mean log-probability")
    p.add_argument("--show-candidates", action="store_true", help="with --best-of, print every candidate and its score")
    p.add_argument("--lens", type=int, default=0, metavar="N",
                   help="after each sample or reply, logit lens on its first N tokens (0: off)")
    p.add_argument("--seed", type=int, default=None, help="default: random, printed for reproducibility")
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    p.add_argument("--no-stream", action="store_true", help="print each sample only when complete")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.top_p is not None and not 0 < args.top_p <= 1:
        raise SystemExit("--top-p must be in (0, 1]")
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little") % 2**31
    if args.best_of < 1:
        raise SystemExit("--best-of must be at least 1")
    if args.repetition_penalty < 1.0:
        raise SystemExit("--repetition-penalty must be >= 1.0")
    s = Settings(args.max_new_tokens, args.temperature, args.top_k or None, args.top_p, args.repetition_penalty,
                 args.num_samples, seed, args.best_of, args.show_candidates, max(0, args.lens))
    device, dtype = pick_device(args.device)

    if args.compare:
        compare(args.compare, args.data_dir, args.prompt or "Once upon a time", s, device, dtype,
                stream=not args.no_stream)
        return
    source = args.ckpt or args.run_dir
    if not source:
        raise SystemExit("pass --run-dir, --ckpt or --compare")
    model, cfg, info = load_model(source, device)
    tok = load_tokenizer(args.data_dir, info)
    step = f"step {info['step']:,}" if info["step"] is not None else "unknown step"
    print(f"loaded {info['name']} ({step}, {model.num_params() / 1e6:.1f}M params) on {device}"
          f"{' with bf16 autocast' if dtype else ''} | seed {seed}", file=sys.stderr)
    if args.chat:
        if tok.chat is None:
            raise SystemExit(f"{info['name']} has no chat format: --chat needs a fine-tuned model")
        chat_repl(model, tok, s, device, dtype, system=args.system)
    elif args.interactive or args.prompt is None:
        repl(model, tok, s, device, dtype)
    else:
        run_prompt(model, tok, args.prompt, s, make_generator(device, seed), device, dtype,
                   stream=not args.no_stream)


if __name__ == "__main__":
    main()
