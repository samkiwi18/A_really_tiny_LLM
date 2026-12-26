import argparse
import json
import os
import queue
import shutil
import threading
import time
from fnmatch import fnmatch
from itertools import islice
from pathlib import Path

import numpy as np
import torch

EOT = "<|endoftext|>"
SHARD_TOKENS = 100_000_000
READ_TIMEOUT = 300.0
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

DATASETS = {
    "tinystories": dict(path="roneneldan/TinyStories", name=None, text="text", tokenizer="bpe",
                        splits={"train": "train", "val": "validation"}, holdout_docs=None,
                        files={"train": "data/train-*.parquet", "val": "data/validation-*.parquet"}),
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", text="text", tokenizer="gpt2",
                        splits={"train": "train", "val": "train"}, holdout_docs=10_000,
                        files={"train": "sample/10BT/*.parquet", "val": "sample/10BT/*.parquet"}),
}


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


OFFLINE_MINI_VOCAB = 512


def gpt2_encoding():
    """The GPT-2 encoding. For tests, LLM_OFFLINE_GPT2=1 gives an offline stand-in with the same number of ids and
    the same EOT id, and LLM_OFFLINE_GPT2=mini a stand-in with a vocabulary of OFFLINE_MINI_VOCAB ids."""
    import tiktoken
    mode = os.environ.get("LLM_OFFLINE_GPT2")
    if not mode:
        return tiktoken.get_encoding("gpt2")
    ranks = {bytes([i]): i for i in range(256)}
    if mode == "mini":
        n_vocab = OFFLINE_MINI_VOCAB
        chars = b" etaoinshrdlucmfwypvbgkjqxz.,"
        pairs = (bytes([a, b]) for a in chars for b in chars)
    else:
        n_vocab = 50257
        pairs = (bytes([a, b]) for a in range(256) for b in range(256))
    ranks.update((pair, 256 + i) for i, pair in zip(range(n_vocab - 1 - 256), pairs))
    return tiktoken.Encoding(f"gpt2-offline-{mode}", pat_str=GPT2_PATTERN, mergeable_ranks=ranks,
                             special_tokens={EOT: n_vocab - 1})


class Tokenizer:
    def __init__(self, kind: str, path: str | Path | None = None, special: dict[int, str] | None = None):
        self.kind = kind
        self.special = dict(special or {})
        self.chat = None
        if kind == "gpt2":
            self._enc = gpt2_encoding()
            self.eot_id = self._enc.eot_token
            self.vocab_size = self._enc.n_vocab
        elif kind == "bpe":
            from tokenizers import Tokenizer as HFTokenizer
            self._tok = HFTokenizer.from_file(str(path))
            self.eot_id = self._tok.token_to_id(EOT)
            self.vocab_size = self._tok.get_vocab_size()
        else:
            raise ValueError(f"unknown tokenizer kind {kind!r}")

    @classmethod
    def from_data_dir(cls, data_dir: str | Path) -> "Tokenizer":
        data_dir = Path(data_dir)
        meta = read_json(data_dir / "meta.json") or {}
        kind = meta.get("tokenizer", "bpe")
        return cls.from_meta(meta, data_dir / "tokenizer.json" if kind == "bpe" else None)

    @classmethod
    def from_meta(cls, meta: dict, path: str | Path | None = None) -> "Tokenizer":
        from chat import ChatFormat
        chat = ChatFormat.from_meta(meta)
        tok = cls(meta.get("tokenizer", "bpe"), path, chat.special if chat else None)
        tok.chat = chat
        return tok

    def encode_batch(self, texts: list[str], num_threads: int | None = None) -> list[list[int]]:
        texts = [t.replace(EOT, "") for t in texts]
        if self.kind == "gpt2":
            return self._enc.encode_ordinary_batch(texts, num_threads=num_threads or os.cpu_count() or 1)
        return [e.ids for e in self._tok.encode_batch(texts, add_special_tokens=False)]

    def encode(self, text: str) -> list[int]:
        return self.encode_batch([text])[0]

    def decode(self, ids) -> str:
        ids = [int(i) for i in ids]
        if self.special:
            parts, run = [], []
            for i in ids + [None]:
                if i is None or i in self.special:
                    if run:
                        parts.append(self._decode_plain(run))
                        run = []
                    if i is not None:
                        parts.append(self.special[i])
                else:
                    run.append(i)
            return "".join(parts)
        return self._decode_plain(ids)

    def _decode_plain(self, ids: list[int]) -> str:
        if self.kind == "gpt2":
            return self._enc.decode([i for i in ids if i < self.vocab_size])
        return self._tok.decode(ids, skip_special_tokens=False)


def train_bpe(texts, vocab_size: int, out_path: str | Path, length: int | None = None) -> Tokenizer:
    from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, trainers
    tok = HFTokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer, length=length)
    tok.save(str(out_path))
    return Tokenizer("bpe", out_path)


def split_range(spec: dict, split: str, max_docs: int | None) -> tuple[int, int | None]:
    holdout = spec["holdout_docs"]
    offset, limit = 0, None
    if holdout is not None:
        offset, limit = (0, holdout) if split == "val" else (holdout, None)
    if max_docs is not None:
        limit = max_docs if limit is None else min(limit, max_docs)
    return offset, limit


def hub_files(spec: dict, split: str) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(spec["path"], repo_type="dataset")
    found = sorted(f for f in files if fnmatch(f, spec["files"][split]))
    if not found:
        raise FileNotFoundError(f"no file matching {spec['files'][split]} in {spec['path']}")
    return found


def iter_parquet(spec: dict, split: str, skip: int, limit: int | None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for name in hub_files(spec, split):
        if limit is not None and limit <= 0:
            return
        pf = pq.ParquetFile(hf_hub_download(spec["path"], name, repo_type="dataset"))
        if skip >= pf.metadata.num_rows:
            skip -= pf.metadata.num_rows
            continue
        for batch in pf.iter_batches(batch_size=1024, columns=[spec["text"]]):
            texts = batch.column(0).to_pylist()[skip:]
            skip = max(0, skip - batch.num_rows)
            if limit is not None:
                texts = texts[:limit]
                limit -= len(texts)
            yield from texts
            if limit is not None and limit <= 0:
                return


def iter_stream(spec: dict, split: str, skip: int, limit: int | None):
    from datasets import load_dataset
    ds = load_dataset(spec["path"], name=spec["name"], split=spec["splits"][split], streaming=True)
    if skip:
        ds = ds.skip(skip)
    if limit is not None:
        ds = ds.take(limit)
    for row in ds:
        yield row[spec["text"]]


def with_timeout(iterable, timeout: float | None):
    if not timeout:
        yield from iterable
        return
    q = queue.Queue(maxsize=4096)

    def produce():
        try:
            for item in iterable:
                q.put(("item", item))
            q.put(("end", None))
        except BaseException as e:
            q.put(("error", e))

    threading.Thread(target=produce, daemon=True).start()
    while True:
        try:
            kind, value = q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no data received for {timeout:.0f}s") from None
        if kind == "end":
            return
        if kind == "error":
            raise value
        yield value


def iter_docs(dataset: str, split: str, start: int = 0, max_docs: int | None = None,
              source: str = "auto", timeout: float | None = READ_TIMEOUT):
    """Documents of a split. Bounded reads download whole parquet files; unbounded ones stream."""
    spec = DATASETS[dataset]
    offset, limit = split_range(spec, split, max_docs)
    if limit is not None:
        limit = max(0, limit - start)
    if source == "auto":
        source = "stream" if limit is None else "parquet"
    reader = iter_parquet if source == "parquet" else iter_stream
    yield from with_timeout(reader(spec, split, offset + start, limit), timeout)


def batched(iterable, n: int):
    it = iter(iterable)
    while batch := list(islice(it, n)):
        yield batch


def prepare_split(docs_from, tokenizer: Tokenizer, out_dir: str | Path, split: str,
                  shard_tokens: int = SHARD_TOKENS, batch_docs: int = 1024, log_every: float = 30.0) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert tokenizer.vocab_size <= 2 ** 16, "uint16 shards need vocab_size <= 65536"
    state_path = out_dir / f"{split}_state.json"
    state = read_json(state_path, {"docs_done": 0, "shards": [], "done": False})
    if state["done"]:
        print(f"[{split}] already complete: {len(state['shards'])} shards")
        return state

    pending, pending_tokens, docs_seen = [], 0, state["docs_done"]
    t0, last_log, new_tokens = time.time(), time.time(), 0

    def flush():
        nonlocal pending, pending_tokens
        name = f"{split}_{len(state['shards']):06d}.bin"
        tmp = out_dir / (name + ".tmp")
        np.concatenate(pending).tofile(tmp)
        os.replace(tmp, out_dir / name)
        state["shards"].append({"file": name, "tokens": int(pending_tokens)})
        state["docs_done"] = docs_seen
        write_json(state_path, state)
        print(f"[{split}] wrote {name}: {pending_tokens:,} tokens, {docs_seen:,} docs so far")
        pending, pending_tokens = [], 0

    for texts in batched(docs_from(state["docs_done"]), batch_docs):
        for ids in tokenizer.encode_batch(texts):
            arr = np.empty(len(ids) + 1, dtype=np.uint16)
            arr[0] = tokenizer.eot_id
            arr[1:] = ids
            pending.append(arr)
            pending_tokens += arr.size
            new_tokens += arr.size
        docs_seen += len(texts)
        if pending_tokens >= shard_tokens:
            flush()
        if time.time() - last_log > log_every:
            rate = new_tokens / (time.time() - t0)
            print(f"[{split}] {docs_seen:,} docs, {rate / 1e6:.2f}M tok/s")
            last_log = time.time()

    if pending:
        flush()
    state["docs_done"] = docs_seen
    state["done"] = True
    write_json(state_path, state)
    total = sum(s["tokens"] for s in state["shards"])
    print(f"[{split}] done: {docs_seen:,} docs, {total:,} tokens in {len(state['shards'])} shards")
    return state


def shard_files(data_dir: str | Path, split: str) -> list[Path]:
    return sorted(Path(data_dir).glob(f"{split}_*.bin"))


def stage_shards(src_dir: str | Path, dst_dir: str | Path) -> Path:
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    extras = ("meta.json", "tokenizer.json", "tokenizer_meta.json")
    files = sorted(src_dir.glob("*.bin")) + [src_dir / n for n in extras if (src_dir / n).exists()]
    t0, copied = time.time(), 0
    for src in files:
        dst = dst_dir / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        copied += src.stat().st_size
    print(f"staged {src_dir} -> {dst_dir}: {copied / 1e9:.2f} GB copied in {time.time() - t0:.0f}s")
    return dst_dir


class ShardLoader:
    def __init__(self, files, batch_size: int, seq_len: int, seed: int = 0, shuffle: bool = True):
        self.files = [Path(f) for f in files]
        assert self.files, "no shard files"
        self.B, self.T = batch_size, seq_len
        self.seed, self.shuffle = seed, shuffle
        self._maps = {}
        need = self.B * self.T + 1
        for i in range(len(self.files)):
            assert len(self._map(i)) >= need + self.T, f"{self.files[i]} is too small for batch {self.B}x{self.T}"
        self.reset()

    def _map(self, i: int):
        if i not in self._maps:
            self._maps[i] = np.memmap(self.files[i], dtype=np.uint16, mode="r")
        return self._maps[i]

    def _epoch_plan(self, epoch: int):
        rng = np.random.default_rng([self.seed, epoch])
        order = rng.permutation(len(self.files)) if self.shuffle else np.arange(len(self.files))
        start = int(rng.integers(0, self.T)) if self.shuffle else 0
        return order, start

    def reset(self):
        self.epoch, self.shard_pos = 0, 0
        self._order, self.offset = self._epoch_plan(0)

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "shard_pos": self.shard_pos, "offset": self.offset,
                "files": [f.name for f in self.files]}

    def load_state_dict(self, state: dict):
        if state.get("files") and state["files"] != [f.name for f in self.files]:
            print("warning: shard list differs from the checkpoint, data position may not match")
        self.epoch, self.shard_pos = state["epoch"], state["shard_pos"]
        self._order, _ = self._epoch_plan(self.epoch)
        self.offset = state["offset"]

    @property
    def total_tokens(self) -> int:
        return sum(len(self._map(i)) for i in range(len(self.files)))

    def next_batch(self, device: str | torch.device = "cpu"):
        need = self.B * self.T + 1
        data = self._map(int(self._order[self.shard_pos]))
        if self.offset + need > len(data):
            self.shard_pos += 1
            if self.shard_pos == len(self.files):
                self.epoch += 1
                self.shard_pos = 0
                self._order, self.offset = self._epoch_plan(self.epoch)
            else:
                self.offset = 0
            data = self._map(int(self._order[self.shard_pos]))
        buf = torch.from_numpy(data[self.offset:self.offset + need].astype(np.int64))
        self.offset += self.B * self.T
        x, y = buf[:-1].view(self.B, self.T), buf[1:].view(self.B, self.T)
        if torch.device(device).type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y


def cmd_tokenizer(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "tokenizer.json").exists() and not args.force:
        tok = Tokenizer("bpe", out / "tokenizer.json")
        print(f"{out / 'tokenizer.json'} already exists ({tok.vocab_size} tokens), keeping it; use --force to retrain")
        return
    if args.force and shard_files(out, "train") + shard_files(out, "val"):
        raise SystemExit(f"{out} already holds shards encoded with the current tokenizer: delete them first")
    t0 = time.time()
    tok = train_bpe(iter_docs(args.dataset, "train", max_docs=args.max_docs, source=args.source,
                              timeout=args.timeout), args.vocab_size,
                    out / "tokenizer.json", length=args.max_docs)
    write_json(out / "tokenizer_meta.json", {"dataset": args.dataset, "vocab_size": tok.vocab_size,
                                             "train_docs": args.max_docs, "eot_id": tok.eot_id})
    docs = "all" if args.max_docs is None else f"{args.max_docs:,}"
    print(f"trained BPE with {tok.vocab_size} tokens on {docs} documents in {time.time() - t0:.0f}s, eot id {tok.eot_id}")
    sample = "Once upon a time, there was a little girl named Lily."
    ids = tok.encode(sample)
    print(f"{len(ids)} tokens: {[tok.decode([i]) for i in ids]}")


def run_census(out: Path, copies=()) -> dict:
    import fineweb
    census = read_json(out / "census.json")
    if census is None:
        t0 = time.time()
        census = fineweb.census()
        print(f"census from the token_count column in {time.time() - t0:.0f}s ({census['files']} files)")
    print(f"census (token_count + one {EOT} per document): "
          f"train {census['train']['docs']:,} documents, {census['train']['tokens']:,} tokens; "
          f"validation (held out) {census['val']['docs']:,} documents, {census['val']['tokens']:,} tokens")
    for d in (out, *copies):
        Path(d).mkdir(parents=True, exist_ok=True)
        write_json(Path(d) / "census.json", census)
    return census


def cmd_census(args):
    run_census(Path(args.dir))


def cmd_check_fineweb(args):
    import fineweb
    fineweb.check_subset(args.docs, args.examples)


def cmd_prepare_fineweb(args):
    import fineweb
    import space
    local, drive = Path(args.out), Path(args.drive) if args.drive else None
    if args.run_dir:
        space.check(drive or local, args.run_dir, local, args.max_tokens, args.model, args.batch_tokens,
                    args.keep_every)
    gpt2 = Tokenizer("gpt2")
    meta = {"dataset": args.dataset, "tokenizer": "gpt2", "vocab_size": gpt2.vocab_size, "eot_id": gpt2.eot_id,
            "dtype": "uint16",
            "shard_tokens": args.shard_tokens, "max_tokens": int(args.max_tokens),
            "holdout_docs": DATASETS[args.dataset]["holdout_docs"]}
    for d in filter(None, (local, drive)):
        d.mkdir(parents=True, exist_ok=True)
        old = read_json(d / "meta.json")
        if old and any(old.get(k) != meta[k] for k in ("dataset", "tokenizer", "shard_tokens", "holdout_docs")):
            raise SystemExit(f"{d} already holds data prepared with different settings: {old}")
        write_json(d / "meta.json", meta)
    census = run_census(drive or local, [local])
    if census["train"]["tokens"] < args.max_tokens:
        print(f"the dataset holds about {census['train']['tokens']:,} training tokens, below the budget of "
              f"{int(args.max_tokens):,}: preparation will stop when the data runs out")
    for split in args.splits:
        for attempt in range(args.retries + 1):
            try:
                fineweb.prepare(local, drive, split, args.max_tokens if split == "train" else None,
                                args.shard_tokens, args.workers, args.download_dir)
                break
            except Exception as e:
                if attempt == args.retries:
                    raise
                print(f"[{split}] error: {e!r}; resuming in 30s ({attempt + 1}/{args.retries})")
                time.sleep(30)
    cmd_info(argparse.Namespace(dir=drive or local))


def cmd_prepare(args):
    if DATASETS[args.dataset]["tokenizer"] == "gpt2":
        return cmd_prepare_fineweb(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "tokenizer.json").exists():
        raise SystemExit(f"missing {out / 'tokenizer.json'}: run the tokenizer command first")
    tok = Tokenizer("bpe", out / "tokenizer.json")
    meta = {"dataset": args.dataset, "tokenizer": tok.kind, "vocab_size": tok.vocab_size, "eot_id": tok.eot_id,
            "dtype": "uint16", "shard_tokens": args.shard_tokens, "max_docs": args.max_docs}
    old = read_json(out / "meta.json")
    if old and any(old.get(k) != meta[k] for k in ("dataset", "tokenizer", "vocab_size", "max_docs")):
        raise SystemExit(f"{out} already holds data prepared with different settings: {old}")
    write_json(out / "meta.json", meta)
    for split in args.splits:
        max_docs = args.max_docs if split == "train" else args.max_val_docs
        for attempt in range(args.retries + 1):
            try:
                prepare_split(lambda start: iter_docs(args.dataset, split, start, max_docs, args.source,
                                                      args.timeout), tok, out, split,
                              args.shard_tokens, args.batch_docs)
                break
            except Exception as e:
                if attempt == args.retries:
                    raise
                print(f"[{split}] error: {e!r}; resuming in 30s ({attempt + 1}/{args.retries})")
                time.sleep(30)
    cmd_info(argparse.Namespace(dir=out))


def cmd_stage(args):
    stage_shards(args.src, args.dst)


def cmd_info(args):
    d = Path(args.dir)
    meta = read_json(d / "meta.json", {})
    print(json.dumps(meta, indent=2))
    tok_meta = read_json(d / "tokenizer_meta.json")
    if tok_meta:
        print(f"tokenizer: {tok_meta['vocab_size']} tokens trained on "
              f"{'all' if tok_meta['train_docs'] is None else format(tok_meta['train_docs'], ',')} documents")
    for split in ("train", "val"):
        state = read_json(d / f"{split}_state.json")
        if not state:
            continue
        tokens = sum(s["tokens"] for s in state["shards"])
        docs = state["docs_done"] if "docs_done" in state else state["docs"]
        line = (f"{split}: {len(state['shards'])} shards, {docs:,} docs, {tokens:,} tokens "
                f"({tokens / max(docs, 1):.1f} tokens/doc")
        if state.get("chars"):
            line += f", {state['chars'] / max(tokens, 1):.3f} chars/token"
        print(line + f"), complete={state['done']}")
        census = read_json(d / "census.json")
        if census and state["done"]:
            c = census[split]["tokens"]
            print(f"  census {c:,} tokens vs actual {tokens:,}: difference {tokens - c:+,} ({(tokens - c) / c:+.4%})"
                  + ("" if state.get("exhausted", True) else " (preparation stopped at the budget)"))
        for i, ses in enumerate(state.get("sessions", [])):
            print(f"  session {i + 1}: {ses['tokens']:,} tokens in {ses['seconds']:.0f}s "
                  f"({ses['tokens'] / max(ses['seconds'], 1e-9) / 1e6:.2f}M tok/s, {ses['workers']} workers, "
                  f"{ses.get('download_wait_s', 0):.0f}s waiting for downloads"
                  + (f", {ses['copied_gb']:.2f} GB copied to Drive in {ses['copy_s']:.0f}s" if "copy_s" in ses
                     else "") + ")")
    files = shard_files(d, "val") or shard_files(d, "train")
    if files and meta:
        tok = Tokenizer.from_data_dir(d)
        data = np.memmap(files[0], dtype=np.uint16, mode="r")
        print("first 64 tokens of", files[0].name, "->", repr(tok.decode(data[:64])))


def cmd_check(args):
    d = Path(args.dir)
    meta = read_json(d / "meta.json")
    if not meta:
        raise SystemExit(f"{d} has no meta.json: run the prepare command first")
    tok = Tokenizer.from_data_dir(d)
    docs = list(iter_docs(meta["dataset"], "val", max_docs=args.docs, source=args.source, timeout=args.timeout))
    encoded = tok.encode_batch(docs)
    bad = [i for i, (text, ids) in enumerate(zip(docs, encoded)) if tok.decode(ids) != text.replace(EOT, "")]
    n_tokens, n_chars = sum(map(len, encoded)), sum(map(len, docs))
    print(f"round trip: {len(docs) - len(bad)}/{len(docs)} documents decode exactly")
    print(f"{n_tokens:,} tokens for {n_chars:,} characters: {n_chars / n_tokens:.2f} chars/token, "
          f"{n_tokens / len(docs):.1f} tokens/doc")
    for i in bad[:3]:
        print(f"mismatch in doc {i}:\n  original: {docs[i][:200]!r}\n  decoded:  {tok.decode(encoded[i])[:200]!r}")

    files = shard_files(d, "train")
    if not files:
        return
    data = np.memmap(files[0], dtype=np.uint16, mode="r")
    head = np.asarray(data[:min(len(data), 200_000)])
    bounds = np.append(np.flatnonzero(head == tok.eot_id), len(head))[:args.examples + 1]
    print(f"\nfirst {len(bounds) - 1} documents of {files[0].name}:")
    for a, b in zip(bounds, bounds[1:]):
        print(f"--- {b - a - 1} tokens ---")
        print(tok.decode(head[a + 1:b]))
    first = head[bounds[0] + 1:bounds[0] + 31]
    print("\nfirst 30 tokens split:", [tok.decode([i]) for i in first])


def add_source_args(p):
    p.add_argument("--source", default="auto", choices=["auto", "parquet", "stream"],
                   help="auto: download parquet files for bounded reads (--max-docs), stream otherwise")
    p.add_argument("--timeout", type=float, default=READ_TIMEOUT,
                   help="seconds without a new document before the read is abandoned and retried (0: none)")


def main():
    p = argparse.ArgumentParser(description="Dataset preparation: BPE training, sharded tokenization, staging.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tokenizer", help="train a byte-level BPE tokenizer")
    t.add_argument("--dataset", default="tinystories", choices=DATASETS)
    t.add_argument("--out", required=True)
    t.add_argument("--vocab-size", type=int, default=8192)
    t.add_argument("--max-docs", type=int, default=None, help="train on the first N documents (default: all)")
    t.add_argument("--force", action="store_true", help="retrain even if tokenizer.json exists")
    add_source_args(t)
    t.set_defaults(fn=cmd_tokenizer)

    r = sub.add_parser("prepare", help="stream, tokenize and write uint16 shards")
    r.add_argument("--dataset", default="tinystories", choices=DATASETS)
    r.add_argument("--out", required=True)
    r.add_argument("--splits", nargs="+", default=["val", "train"], choices=["train", "val"])
    r.add_argument("--max-docs", type=int, default=None)
    r.add_argument("--max-val-docs", type=int, default=None)
    r.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS)
    r.add_argument("--batch-docs", type=int, default=1024)
    r.add_argument("--retries", type=int, default=5)
    r.add_argument("--drive", default=None, help="fineweb-edu: copy each shard to this directory (Google Drive)")
    r.add_argument("--max-tokens", type=float, default=10e9, help="fineweb-edu: training tokens to prepare")
    r.add_argument("--workers", type=int, default=None, help="fineweb-edu: tokenizer processes (default: all cores)")
    r.add_argument("--download-dir", default=None, help="fineweb-edu: where parquet files are downloaded")
    r.add_argument("--run-dir", default=None,
                   help="fineweb-edu: training run directory; checks the disk space for the whole run first")
    r.add_argument("--model", default="small", help="fineweb-edu: model preset for the space check")
    r.add_argument("--batch-tokens", type=int, default=524_288)
    r.add_argument("--keep-every", type=int, default=1000)
    add_source_args(r)
    r.set_defaults(fn=cmd_prepare)

    n = sub.add_parser("census", help="fineweb-edu: token counts per split from the token_count column")
    n.add_argument("--dir", required=True)
    n.set_defaults(fn=cmd_census)

    f = sub.add_parser("check-fineweb", help="fineweb-edu: tokenize the first documents and compare with token_count")
    f.add_argument("--docs", type=int, default=1000)
    f.add_argument("--examples", type=int, default=2)
    f.set_defaults(fn=cmd_check_fineweb)

    s = sub.add_parser("stage", help="copy shards from Drive to local disk")
    s.add_argument("--src", required=True)
    s.add_argument("--dst", required=True)
    s.set_defaults(fn=cmd_stage)

    i = sub.add_parser("info", help="summarize a prepared data directory")
    i.add_argument("--dir", required=True)
    i.set_defaults(fn=cmd_info)

    c = sub.add_parser("check", help="round-trip check on validation documents and decoded examples")
    c.add_argument("--dir", required=True)
    c.add_argument("--docs", type=int, default=1000)
    c.add_argument("--examples", type=int, default=3)
    add_source_args(c)
    c.set_defaults(fn=cmd_check)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
