"""Supervised fine-tuning data: smol-smoltalk conversations tokenized once with the chat format."""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import numpy as np

from chat import IGNORE_INDEX, ChatFormat

DATASET = "HuggingFaceTB/smol-smoltalk"
FILES = {"train": "data/train-*.parquet", "val": "data/test-*.parquet"}
SPLIT_NAMES = {"train": "train", "val": "test"}
BLOCK_SIZE = 1024
SUBSET = 100_000
CHUNK = 1000
BUCKET = 64
DOWNLOAD_RETRIES = 5
FORMAT_VERSION = 1


def read_json(path: Path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def write_json(path: Path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def hub_files(split: str) -> list[str]:
    from data import hub_files as list_files
    return list_files({"path": DATASET, "files": FILES}, split)


def download_file(name: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(DATASET, name, repo_type="dataset", local_dir=dest_dir))


def fetch(name: str, dest_dir: Path) -> Path:
    from hellaswag import permanent
    for attempt in range(DOWNLOAD_RETRIES + 1):
        try:
            return download_file(name, dest_dir)
        except Exception as e:
            if permanent(e) or attempt == DOWNLOAD_RETRIES:
                raise
            print(f"download of {name} failed ({e!r}); retrying in 30s")
            time.sleep(30)


def select(counts: list[int], n: int | None, seed: int) -> np.ndarray:
    total = sum(counts)
    if n is None or n >= total:
        return np.arange(total)
    return np.sort(np.random.default_rng(seed).choice(total, n, replace=False))


def read_selected(paths: list[Path], counts: list[int], idx: np.ndarray):
    import pyarrow as pa
    import pyarrow.parquet as pq
    start = 0
    for path, count in zip(paths, counts):
        local = idx[(idx >= start) & (idx < start + count)] - start
        if len(local):
            names = pq.ParquetFile(path).schema_arrow.names
            columns = ["messages"] + (["source"] if "source" in names else [])
            table = pq.read_table(path, columns=columns).take(pa.array(local))
            sources = table.column("source").to_pylist() if "source" in columns else [""] * len(local)
            yield from zip((local + start).tolist(), table.column("messages").to_pylist(), sources)
        start += count


_worker = {}


def _init_worker(offline=None):
    from data import Tokenizer
    if offline is not None:
        os.environ["LLM_OFFLINE_GPT2"] = offline
    tok = Tokenizer("gpt2")
    _worker.update(tok=tok, fmt=ChatFormat.gpt2(tok.eot_id), mode=os.environ.get("LLM_OFFLINE_GPT2"))


def _valid(fmt: ChatFormat, messages) -> bool:
    try:
        fmt.check(list(messages or []))
    except (ValueError, AttributeError, TypeError):
        return False
    return any(m["role"] == "assistant" for m in messages)


def render_chunk(conversations: list, block_size: int) -> list[tuple]:
    """(status, has_system, turns, ids, target) for each conversation; status is ok, long or invalid."""
    if not _worker or _worker["mode"] != os.environ.get("LLM_OFFLINE_GPT2"):
        _init_worker()
    tok, fmt = _worker["tok"], _worker["fmt"]
    valid = [_valid(fmt, msgs) for msgs in conversations]
    texts = [m["content"] for msgs, ok in zip(conversations, valid) if ok for m in msgs]
    contents = tok.encode_batch(texts, num_threads=1) if texts else []
    out, k = [], 0
    for msgs, ok in zip(conversations, valid):
        has_system = bool(msgs) and isinstance(msgs[0], dict) and msgs[0].get("role") == "system"
        if not ok:
            out.append(("invalid", has_system, len(msgs or []), None, None))
            continue
        ids, target = fmt.assemble(msgs, contents[k:k + len(msgs)])
        k += len(msgs)
        if len(ids) > block_size + 1:
            out.append(("long", has_system, len(msgs), None, None))
        else:
            out.append(("ok", has_system, len(msgs), np.array(ids, dtype=np.uint16),
                        np.array(target, dtype=np.uint8)))
    return out


def split_files(split: str) -> list[str]:
    return [f"{split}_tokens.bin", f"{split}_target.bin", f"{split}_offsets.npy", f"{split}_rows.npy",
            f"{split}_source.npy"]


def config(subset, seed, block_size, val_max, eot_id: int) -> dict:
    return {"dataset": DATASET, "subset": subset, "seed": seed, "block_size": block_size, "val_max": val_max,
            "chat": ChatFormat.gpt2(eot_id).to_meta(), "format_version": FORMAT_VERSION}


def check_space(out: Path, drive: Path | None, n_conversations: int, download_dir: Path):
    need = n_conversations * (BLOCK_SIZE + 1) * 3 + 64 * n_conversations
    places = [("local disk", out, need + 1.2e9)] + ([("Drive", drive, need)] if drive else [])
    for where, path, required in places:
        path.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(path).free
        print(f"{where} ({path}): at most {required / 1e9:.2f} GB needed (parquet files and every conversation at "
              f"the full context), {free / 1e9:.1f} GB free")
        if free < required:
            raise SystemExit(f"not enough space on {where}: {required / 1e9:.2f} GB needed, {free / 1e9:.1f} GB free")


def prepare_split(split: str, out: Path, paths: list[Path], n: int | None, seed: int, block_size: int,
                  workers: int, log_every: int = 10) -> dict:
    import pyarrow.parquet as pq
    t0 = time.time()
    counts = [pq.ParquetFile(p).metadata.num_rows for p in paths]
    idx = select(counts, n, seed)
    rows, sources, offsets = [], [], [0]
    source_names: dict[str, int] = {}
    stats = {"rows_in_split": sum(counts), "selected": len(idx), "kept": 0, "dropped_long": 0,
             "dropped_invalid": 0, "with_system": 0, "with_system_kept": 0, "turns": 0, "tokens": 0,
             "target_tokens": 0}
    per_source: dict[str, dict] = {}

    def chunks():
        buf = []
        for item in read_selected(paths, counts, idx):
            buf.append(item)
            if len(buf) == CHUNK:
                yield buf
                buf = []
        if buf:
            yield buf

    pool = None
    if workers > 0:
        ctx = get_context("forkserver" if "forkserver" in get_all_start_methods() else "spawn")
        if ctx.get_start_method() == "forkserver":
            ctx.set_forkserver_preload(["sft_data"])
        pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                                   initargs=(os.environ.get("LLM_OFFLINE_GPT2"),))
    try:
        with open(out / f"{split}_tokens.bin", "wb") as ftok, open(out / f"{split}_target.bin", "wb") as ftgt:
            pending = []
            done = 0

            def consume(meta, results):
                nonlocal done
                for (row, _, source), (status, has_system, turns, ids, target) in zip(meta, results):
                    s = per_source.setdefault(source, {"selected": 0, "kept": 0, "with_system": 0})
                    s["selected"] += 1
                    s["with_system"] += has_system
                    stats["with_system"] += has_system
                    if status != "ok":
                        stats["dropped_" + status] += 1
                        continue
                    s["kept"] += 1
                    stats["kept"] += 1
                    stats["with_system_kept"] += has_system
                    stats["turns"] += turns
                    stats["tokens"] += len(ids)
                    stats["target_tokens"] += int(target.sum())
                    ftok.write(ids.tobytes())
                    ftgt.write(target.tobytes())
                    offsets.append(offsets[-1] + len(ids))
                    rows.append(row)
                    sources.append(source_names.setdefault(source, len(source_names)))
                done += len(meta)
                if log_every and (done // CHUNK) % log_every == 0:
                    rate = done / max(time.time() - t0, 1e-9)
                    print(f"[{split}] {done:,}/{len(idx):,} conversations, {rate:,.0f}/s")

            for chunk in chunks():
                convos = [msgs for _, msgs, _ in chunk]
                if pool is None:
                    consume(chunk, render_chunk(convos, block_size))
                    continue
                pending.append((chunk, pool.submit(render_chunk, convos, block_size)))
                while len(pending) > 2 * workers:
                    meta, fut = pending.pop(0)
                    consume(meta, fut.result())
            for meta, fut in pending:
                consume(meta, fut.result())
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    np.save(out / f"{split}_offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(out / f"{split}_rows.npy", np.array(rows, dtype=np.int64))
    np.save(out / f"{split}_source.npy", np.array(sources, dtype=np.int16))
    lengths = np.diff(np.array(offsets))
    stats.update({
        "sources": sorted(source_names, key=source_names.get), "per_source": per_source,
        "length_mean": float(lengths.mean()) if len(lengths) else 0.0,
        "length_median": float(np.median(lengths)) if len(lengths) else 0.0,
        "length_p95": float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
        "length_max": int(lengths.max()) if len(lengths) else 0,
        "seconds": time.time() - t0, "workers": workers})
    print(f"[{split}] {stats['kept']:,} of {stats['selected']:,} conversations kept, {stats['dropped_long']:,} "
          f"longer than {block_size} tokens and {stats['dropped_invalid']:,} invalid dropped; "
          f"{stats['with_system']:,} with a system message; {stats['tokens']:,} tokens "
          f"({stats['target_tokens'] / max(stats['tokens'], 1):.1%} assistant targets) in {stats['seconds']:.0f}s")
    return stats


def copy_atomic(src: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def prepare(out, drive=None, subset: int | None = SUBSET, seed: int = 0, workers: int | None = None,
            download_dir=None, block_size: int = BLOCK_SIZE, val_max: int | None = None,
            keep_parquet: bool = False) -> dict:
    """Tokenize a seeded random subset of the train split and the test split (as validation) into `out`, copy
    the result to `drive`, and write meta.json last. A directory already prepared with the same settings is kept."""
    out = Path(out)
    drive = Path(drive) if drive else None
    from data import Tokenizer
    gpt2 = Tokenizer("gpt2")
    cfg = config(subset, seed, block_size, val_max, gpt2.eot_id)
    for d in ([drive] if drive else []) + [out]:
        meta = read_json(d / "meta.json")
        if meta and meta.get("config") == cfg and all((d / f).exists() for s in ("train", "val")
                                                       for f in split_files(s)):
            print(f"SFT data already prepared in {d} with these settings")
            return meta
    workers = (os.cpu_count() or 1) if workers is None else workers
    download_dir = Path(download_dir) if download_dir else out / "parquet"
    names = {split: hub_files(split) for split in ("train", "val")}
    check_space(out, drive, (subset or 500_000) + (val_max or 30_000), download_dir)
    for d in [out] + ([drive] if drive else []):
        (d / "meta.json").unlink(missing_ok=True)
    meta = {"dataset": DATASET, "tokenizer": "gpt2", "vocab_size": gpt2.vocab_size, "eot_id": gpt2.eot_id,
            "chat": cfg["chat"], "block_size": block_size, "ignore_index": IGNORE_INDEX, "config": cfg,
            "splits": {}}
    for split in ("train", "val"):
        t0 = time.time()
        paths = [fetch(name, download_dir) for name in names[split]]
        print(f"[{split}] {len(paths)} parquet files of {DATASET} ({SPLIT_NAMES[split]} split) downloaded in "
              f"{time.time() - t0:.0f}s")
        n = subset if split == "train" else val_max
        meta["splits"][split] = prepare_split(split, out, paths, n, seed, block_size, workers)
        meta["splits"][split]["download_s"] = time.time() - t0 - meta["splits"][split]["seconds"]
        if not keep_parquet:
            for p in paths:
                p.unlink(missing_ok=True)
    if drive:
        t0 = time.time()
        for split in ("train", "val"):
            for f in split_files(split):
                copy_atomic(out / f, drive / f)
        print(f"copied to {drive} in {time.time() - t0:.0f}s")
    for d in [out] + ([drive] if drive else []):
        write_json(d / "meta.json", meta)
    if not keep_parquet:
        shutil.rmtree(download_dir, ignore_errors=True)
    return meta


class SFTData:
    def __init__(self, data_dir, split: str):
        d = Path(data_dir)
        self.meta = read_json(d / "meta.json")
        if self.meta is None:
            raise FileNotFoundError(f"no SFT data in {d} (meta.json missing)")
        self.offsets = np.load(d / f"{split}_offsets.npy")
        n_tokens = int(self.offsets[-1])
        self.tokens = np.memmap(d / f"{split}_tokens.bin", dtype=np.uint16, mode="r", shape=(n_tokens,))
        self.target = np.memmap(d / f"{split}_target.bin", dtype=np.uint8, mode="r", shape=(n_tokens,))
        self.rows = np.load(d / f"{split}_rows.npy")
        self.source = np.load(d / f"{split}_source.npy")
        self.lengths = np.diff(self.offsets)
        self.n_targets = np.add.reduceat(self.target, self.offsets[:-1], dtype=np.int64) if len(self) else \
            np.zeros(0, dtype=np.int64)
        self.pad_id = int(self.meta["eot_id"])

    def __len__(self):
        return len(self.lengths)

    def item(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return np.asarray(self.tokens[a:b]), np.asarray(self.target[a:b]).astype(bool)

    def batch(self, indices, pad_multiple: int = 1) -> tuple:
        """Inputs and labels padded to the longest conversation of the batch, rounded up to a multiple of
        pad_multiple; padding gets IGNORE_INDEX."""
        import torch
        width = padded_width(self.lengths[indices], pad_multiple)
        x = torch.full((len(indices), width), self.pad_id, dtype=torch.long)
        y = torch.full((len(indices), width), IGNORE_INDEX, dtype=torch.long)
        for j, i in enumerate(indices):
            ids, target = self.item(int(i))
            ids_t = torch.from_numpy(ids.astype(np.int64))
            x[j, :len(ids) - 1] = ids_t[:-1]
            y[j, :len(ids) - 1] = torch.where(torch.from_numpy(target[1:]), ids_t[1:], IGNORE_INDEX)
        return x, y


def epoch_batches(lengths: np.ndarray, batch_size: int, seed: int, epoch: int, bucket: int = BUCKET,
                  shuffle: bool = True) -> list[np.ndarray]:
    """Batches of one epoch: the conversations are shuffled, split into groups of `bucket` batches, sorted by
    length within each group and cut into batches, whose order is then shuffled. bucket=1 gives random batches."""
    n = len(lengths)
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(n) if shuffle else np.arange(n)
    span = batch_size * bucket
    batches = []
    for s in range(0, n, span):
        group = order[s:s + span]
        group = group[np.argsort(-lengths[group], kind="stable")]
        batches += [group[i:i + batch_size] for i in range(0, len(group), batch_size)]
    if shuffle:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


def padded_width(lengths: np.ndarray, pad_multiple: int = 1) -> int:
    width = int(lengths.max()) - 1
    return -(-width // pad_multiple) * pad_multiple


def micro_batches(indices: np.ndarray, micro: int) -> list[np.ndarray]:
    return [indices[i:i + micro] for i in range(0, len(indices), micro)]


class SFTLoader:
    """Global batches of a fixed number of conversations, in an order fixed by the seed and the epoch. The
    position is counted in batches, so resuming gives the same batches whatever the micro-batch size."""

    def __init__(self, data: SFTData, batch_size: int, seed: int = 0, bucket: int = BUCKET, shuffle: bool = True):
        self.data, self.batch_size, self.seed, self.bucket, self.shuffle = data, batch_size, seed, bucket, shuffle
        self.epoch = self.pos = 0
        self._cache = None

    @property
    def steps_per_epoch(self) -> int:
        return -(-len(self.data) // self.batch_size)

    def batches(self, epoch: int) -> list[np.ndarray]:
        if self._cache is None or self._cache[0] != epoch:
            self._cache = (epoch, epoch_batches(self.data.lengths, self.batch_size, self.seed, epoch, self.bucket,
                                                self.shuffle))
        return self._cache[1]

    def next_batch(self) -> np.ndarray:
        batches = self.batches(self.epoch)
        if self.pos >= len(batches):
            self.epoch, self.pos = self.epoch + 1, 0
            batches = self.batches(self.epoch)
        b = batches[self.pos]
        self.pos += 1
        return b

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "pos": self.pos, "batch_size": self.batch_size, "seed": self.seed,
                "bucket": self.bucket, "n": len(self.data)}

    def load_state_dict(self, state: dict):
        now = self.state_dict()
        for k in ("batch_size", "seed", "bucket", "n"):
            if state[k] != now[k]:
                raise ValueError(f"data loader {k} changed: checkpoint {state[k]}, now {now[k]}")
        self.epoch, self.pos = state["epoch"], state["pos"]


def padding_stats(lengths: np.ndarray, batch_size: int, micro: int, seed: int = 0, bucket: int = BUCKET,
                  pad_multiple: int = 1) -> dict:
    """Fraction of padding positions over one epoch, with each micro-batch padded to its longest conversation."""
    real = padded = 0
    for b in epoch_batches(lengths, batch_size, seed, 0, bucket):
        for m in micro_batches(b, micro):
            width = padded_width(lengths[m], pad_multiple)
            padded += width * len(m)
            real += int((lengths[m] - 1).sum())
    return {"positions": padded, "real": real, "padding_fraction": 1 - real / max(padded, 1)}


def info(data_dir, batch_size: int = 64, micro: int = 16, seed: int = 0):
    meta = read_json(Path(data_dir) / "meta.json")
    if meta is None:
        raise SystemExit(f"no SFT data in {data_dir}")
    for split, s in meta["splits"].items():
        print(f"{split}: {s['kept']:,} conversations kept of {s['selected']:,} selected "
              f"({s['rows_in_split']:,} in the {SPLIT_NAMES[split]} split); dropped: {s['dropped_long']:,} longer "
              f"than {meta['block_size']} tokens, {s['dropped_invalid']:,} invalid; with a system message: "
              f"{s['with_system']:,} selected, {s['with_system_kept']:,} kept")
        print(f"  {s['tokens']:,} tokens, {s['target_tokens'] / max(s['tokens'], 1):.1%} assistant targets; "
              f"length mean {s['length_mean']:.0f}, median {s['length_median']:.0f}, 95th percentile "
              f"{s['length_p95']:.0f}, max {s['length_max']}; {s['turns'] / max(s['kept'], 1):.1f} messages per "
              f"conversation; {s['seconds']:.0f}s with {s['workers']} processes")
        lengths = SFTData(data_dir, split).lengths
        for b, label in ((BUCKET, f"length bucketing ({BUCKET} batches per group)"), (1, "random batches")):
            p = padding_stats(lengths, batch_size, micro, seed, b)
            print(f"  padding with {label}, batch {batch_size}, micro-batch {micro}: {p['padding_fraction']:.1%}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Prepare the smol-smoltalk SFT data")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--out", required=True, help="local directory")
    pr.add_argument("--drive", default=None, help="persistent copy (Google Drive)")
    pr.add_argument("--subset", type=int, default=SUBSET, help="conversations of the train split; 0 = all")
    pr.add_argument("--val-max", type=int, default=0, help="conversations of the test split; 0 = all")
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--workers", type=int, default=None)
    pr.add_argument("--download-dir", default=None)
    pr.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    pr.add_argument("--keep-parquet", action="store_true")
    inf = sub.add_parser("info")
    inf.add_argument("--dir", required=True)
    inf.add_argument("--batch-size", type=int, default=64)
    inf.add_argument("--micro-batch", type=int, default=16)
    a = p.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.out, a.drive, a.subset or None, a.seed, a.workers, a.download_dir, a.block_size,
                a.val_max or None, a.keep_parquet)
    else:
        info(a.dir, a.batch_size, a.micro_batch)


if __name__ == "__main__":
    main()
