import io
import math
import os
import queue
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path

import numpy as np
import torch

from data import DATASETS, EOT, SHARD_TOKENS, gpt2_encoding, hub_files, read_json, write_json

DATASET = "fineweb-edu"
DOWNLOAD_RETRIES = 5
RESULT_TIMEOUT = 600.0


def state_path(d: Path, split: str) -> Path:
    return Path(d) / f"{split}_state.json"


def new_state() -> dict:
    return {"next": [0, 0], "shards": [], "docs": 0, "tokens": 0, "chars": 0, "done": False, "exhausted": False,
            "sessions": []}


def load_state(local_dir: Path, drive_dir: Path | None, split: str) -> dict:
    local = read_json(state_path(local_dir, split))
    if local is not None:
        return local
    remote = read_json(state_path(drive_dir, split)) if drive_dir else None
    return remote if remote is not None else new_state()


def download_file(spec: dict, name: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(spec["path"], name, repo_type="dataset", local_dir=dest_dir))


class RangeFile(io.RawIOBase):
    """A read-only file of known size whose content is only the byte ranges fetched beforehand."""

    def __init__(self, ranges: dict[int, bytes], size: int):
        self.ranges, self.size, self.pos = sorted(ranges.items()), size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        for start, data in self.ranges:
            if start <= self.pos and self.pos + n <= start + len(data):
                buf[:n] = data[self.pos - start:self.pos - start + n]
                self.pos += n
                return n
        raise OSError(f"bytes {self.pos}..{self.pos + n} were not fetched")


def read_ranges(fs, path: str, columns: list[str], row_groups: list[int] | None = None):
    """Columns of a remote parquet file, fetching only the footer and the chunks of those columns."""
    import pyarrow.parquet as pq
    size = fs.size(path)
    footer_len = int.from_bytes(fs.cat_file(path, start=size - 8, end=size)[:4], "little")
    footer_start = max(0, size - max(8 + footer_len, 1 << 16))
    ranges = {footer_start: fs.cat_file(path, start=footer_start, end=size)}
    md = pq.read_metadata(RangeFile(ranges, size))
    schema = md.schema.to_arrow_schema()
    row_groups = list(range(md.num_row_groups)) if row_groups is None else row_groups
    starts, ends = [], []
    for rg in row_groups:
        for column in columns:
            c = md.row_group(rg).column(schema.get_field_index(column))
            start = min(o for o in (c.dictionary_page_offset, c.data_page_offset) if o)
            starts.append(start)
            ends.append(start + c.total_compressed_size)
    ranges.update(zip(starts, fs.cat_ranges([path] * len(starts), starts, ends)))
    return pq.ParquetFile(RangeFile(ranges, size), pre_buffer=False).read_row_groups(row_groups, columns=columns)


def column_from_ranges(fs, path: str, column: str) -> np.ndarray:
    return read_ranges(fs, path, [column]).column(0).to_numpy()


def read_subset(spec: dict, name: str, row_groups: list[int]):
    from huggingface_hub import HfFileSystem
    return read_ranges(HfFileSystem(), f"datasets/{spec['path']}/{name}", ["text", "token_count"], row_groups)


def check_subset(n_docs: int = 1000, examples: int = 2) -> dict:
    """Tokenize the first documents of the first file as the preparation does and compare with the dataset's
    token_count column; check the exact encode-decode round trip."""
    from data import Tokenizer
    spec = DATASETS[DATASET]
    name = hub_files(spec, "train")[0]
    t0 = time.time()
    texts, counts, rg = [], [], 0
    while len(texts) < n_docs:
        table = read_subset(spec, name, [rg])
        texts += table.column("text").to_pylist()
        counts += table.column("token_count").to_pylist()
        rg += 1
    texts, counts = texts[:n_docs], counts[:n_docs]
    read_s = time.time() - t0
    tok = Tokenizer("gpt2")
    t0 = time.time()
    encoded = tok.encode_batch(texts)
    encode_s = time.time() - t0
    cleaned = [t.replace(EOT, "") for t in texts]
    bad_round_trip = [i for i, (t, ids) in enumerate(zip(cleaned, encoded)) if tok.decode(ids) != t]
    differ = [i for i, (ids, c) in enumerate(zip(encoded, counts)) if len(ids) != c]
    with_eot = [i for i, t in enumerate(texts) if EOT in t]
    n_tokens, n_chars = sum(map(len, encoded)) + len(texts), sum(map(len, cleaned))
    print(f"{len(texts):,} documents of {name} read in {read_s:.1f}s and tokenized in {encode_s:.2f}s")
    print(f"round trip: {len(texts) - len(bad_round_trip)}/{len(texts)} documents decode exactly")
    print(f"token count equal to the dataset's token_count for {len(texts) - len(differ)}/{len(texts)} documents"
          + (f" (differing: {differ[:10]}; containing {EOT}: {with_eot[:10]})" if differ else ""))
    print(f"{n_tokens:,} tokens including one {EOT} per document, {n_chars:,} characters: "
          f"{n_chars / n_tokens:.3f} characters per token, {n_tokens / len(texts):.0f} tokens per document")
    for i in range(min(examples, len(texts))):
        print(f"--- document {i}: {len(encoded[i])} tokens ---\n{texts[i][:600]}")
    print("first 30 tokens of document 0:", [tok.decode([t]) for t in encoded[0][:30]])
    return {"docs": len(texts), "round_trip_errors": len(bad_round_trip), "count_mismatches": len(differ),
            "chars_per_token": n_chars / n_tokens}


def read_token_counts(spec: dict, name: str) -> np.ndarray:
    from huggingface_hub import HfFileSystem
    return column_from_ranges(HfFileSystem(), f"datasets/{spec['path']}/{name}", "token_count")


def census(threads: int = 8) -> dict:
    """GPT-2 tokens per split from the dataset's token_count column (plus one end-of-text token per document),
    read without downloading the text."""
    spec = DATASETS[DATASET]
    names = hub_files(spec, "train")
    with ThreadPoolExecutor(threads) as ex:
        counts = list(ex.map(lambda n: read_token_counts(spec, n), names))
    holdout = spec["holdout_docs"]
    val = counts[0][:holdout]
    train = [counts[0][holdout:]] + counts[1:]
    out = {"files": len(names),
           "val": {"docs": int(len(val)), "tokens": int(val.sum() + len(val))},
           "train": {"docs": int(sum(map(len, train))), "tokens": int(sum(c.sum() + len(c) for c in train))}}
    return out


def available_sequences(local_dir, drive_dir, seq_len: int, shard_tokens: int = SHARD_TOKENS,
                        margin: float = 0.002) -> tuple[int, str]:
    """Training sequences of seq_len tokens the data provides: exact once preparation is complete, otherwise a
    conservative estimate from the census."""
    states = [read_json(state_path(d, "train")) for d in (local_dir, drive_dir) if d]
    done = [s for s in states if s and s["done"]]
    if done:
        return sum((r["tokens"] - 1) // seq_len for r in done[0]["shards"]), "prepared shards"
    info = next((read_json(Path(d) / "census.json") for d in (drive_dir, local_dir)
                 if d and (Path(d) / "census.json").exists()), None)
    if info is None:
        raise SystemExit("neither a complete preparation nor census.json found: run the prepare command first")
    tokens = info["train"]["tokens"] * (1 - margin)
    shards = math.ceil(tokens / shard_tokens)
    return int(tokens // seq_len) - shards, f"census estimate (minus {margin:.1%})"


class Downloader:
    """Downloads parquet files in order in a background thread, at most `ahead` of them on disk at once."""

    def __init__(self, spec: dict, names: list[str], dest_dir: Path, first: int, ahead: int = 2):
        self.spec, self.names, self.dest_dir = spec, names, Path(dest_dir)
        self.paths, self.errors, self.ready = {}, {}, {i: threading.Event() for i in range(len(names))}
        self.slots = threading.Semaphore(ahead)
        self.wait_s, self.download_s = 0.0, 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(first,), daemon=True)
        self.thread.start()

    def _run(self, first: int):
        for i in range(first, len(self.names)):
            while not self.slots.acquire(timeout=1.0):
                if self.stop.is_set():
                    return
            if self.stop.is_set():
                return
            t0 = time.time()
            for attempt in range(DOWNLOAD_RETRIES + 1):
                try:
                    self.paths[i] = download_file(self.spec, self.names[i], self.dest_dir)
                    break
                except Exception as e:
                    if attempt == DOWNLOAD_RETRIES:
                        self.errors[i] = e
                    else:
                        print(f"download of {self.names[i]} failed ({e!r}); retrying in 30s")
                        time.sleep(30)
            self.download_s += time.time() - t0
            if self.stop.is_set() and i in self.paths:
                self.paths.pop(i).unlink(missing_ok=True)
            self.ready[i].set()
            if i in self.errors:
                return

    def get(self, i: int) -> Path:
        t0 = time.time()
        self.ready[i].wait()
        self.wait_s += time.time() - t0
        if i in self.errors:
            raise self.errors[i]
        return self.paths[i]

    def release(self, i: int):
        path = self.paths.pop(i, None)
        if path is not None:
            path.unlink(missing_ok=True)
            self.slots.release()

    def close(self):
        self.stop.set()
        for i in list(self.paths):
            self.release(i)


def row_groups(path: Path) -> list[int]:
    import pyarrow.parquet as pq
    md = pq.ParquetFile(path).metadata
    return [md.row_group(i).num_rows for i in range(md.num_row_groups)]


class TaskSource:
    """Row groups of a split in order, from `start`: (file, row group, first row, end row, last of file)."""

    def __init__(self, split: str, holdout: int, downloader: Downloader, start: tuple[int, int]):
        self.split, self.holdout, self.dl = split, holdout, downloader
        self.fi, self.first_rg = start
        self.tasks = deque()
        self.exhausted = split == "val" and self.fi > 0

    def _open(self, fi: int):
        path = self.dl.get(fi)
        sizes = row_groups(path)
        if fi == 0 and sum(sizes) < self.holdout:
            raise ValueError(f"the first file has only {sum(sizes)} rows, fewer than the {self.holdout} held out")
        row0, out = 0, []
        for rg, n in enumerate(sizes):
            lo, hi = row0, row0 + n
            if fi == 0:
                lo, hi = (lo, min(hi, self.holdout)) if self.split == "val" else (max(lo, self.holdout), hi)
            if rg >= self.first_rg and lo < hi:
                out.append((fi, rg, str(path), lo - row0, hi - row0, rg == len(sizes) - 1))
            row0 += n
        self.first_rg = 0
        if not out:
            self.dl.release(fi)
        return out

    def next(self, block: bool):
        while not self.tasks:
            if self.exhausted or self.fi >= len(self.dl.names):
                self.exhausted = True
                return None
            if not block and not self.dl.ready[self.fi].is_set():
                return None
            self.tasks.extend(self._open(self.fi))
            self.fi += 1
            if self.split == "val":
                self.exhausted = True
        return self.tasks.popleft()


_worker = {}


def _init_worker(offline=None):
    if offline is not None:
        os.environ["LLM_OFFLINE_GPT2"] = offline
    _worker["enc"] = gpt2_encoding()
    _worker["file"] = (None, None)


def _encode(path: str, rg: int, lo: int, hi: int, column: str):
    import pyarrow.parquet as pq
    if _worker["file"][0] != path:
        _worker["file"] = (path, pq.ParquetFile(path))
    pf = _worker["file"][1]
    texts = [t.replace(EOT, "") for t in pf.read_row_group(rg, columns=[column]).column(0).to_pylist()[lo:hi]]
    enc = _worker["enc"]
    flat = []
    for ids in enc.encode_ordinary_batch(texts, num_threads=1):
        flat.append(enc.eot_token)
        flat.extend(ids)
    return np.array(flat, dtype=np.uint16), len(texts), sum(map(len, texts))


class DriveCopier:
    """Copies finished shards to Drive in a background thread and keeps a state file there listing only the
    shards already copied, so that a later session can resume from Drive alone."""

    def __init__(self, local_dir: Path, drive_dir: Path, split: str, retries: int = 5):
        self.local_dir, self.drive_dir, self.split, self.retries = Path(local_dir), Path(drive_dir), split, retries
        self.drive_dir.mkdir(parents=True, exist_ok=True)
        self.state = read_json(state_path(self.drive_dir, split)) or new_state()
        self.q, self.error, self.copy_s, self.copied_bytes = queue.Queue(), None, 0.0, 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def sync(self, local_state: dict):
        on_drive = {r["file"] for r in self.state["shards"]}
        for rec in local_state["shards"]:
            if rec["file"] not in on_drive:
                self.q.put(rec)

    def put(self, rec: dict):
        self.q.put(rec)

    def close(self, final_state: dict | None = None):
        """Wait until every queued shard is on Drive; with a complete final state, mark Drive complete too."""
        self.q.put(None)
        self.thread.join()
        if self.error:
            raise RuntimeError(f"copy to Drive failed: {self.error!r}")
        if final_state and final_state["done"] and len(self.state["shards"]) == len(final_state["shards"]):
            self.state.update({k: final_state[k] for k in ("next", "docs", "tokens", "chars", "done", "exhausted",
                                                           "sessions")})
            write_json(state_path(self.drive_dir, self.split), self.state)

    def _run(self):
        while (rec := self.q.get()) is not None:
            if self.error is None:
                try:
                    self._copy(rec)
                except Exception as e:
                    self.error = e

    def _copy(self, rec: dict):
        src, dst = self.local_dir / rec["file"], self.drive_dir / rec["file"]
        t0 = time.time()
        for attempt in range(self.retries + 1):
            try:
                tmp = dst.with_name(dst.name + ".tmp")
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
                break
            except OSError as e:
                if attempt == self.retries:
                    raise
                print(f"copy of {rec['file']} to Drive failed ({e!r}); retrying in 30s")
                time.sleep(30)
        self.copy_s += time.time() - t0
        self.copied_bytes += dst.stat().st_size
        s = self.state
        s["shards"].append(rec)
        s["next"], s["docs"], s["tokens"], s["chars"] = rec["end"], rec["docs_total"], rec["tokens_total"], \
            rec["chars_total"]
        write_json(state_path(self.drive_dir, self.split), s)


def prepare(local_dir, drive_dir=None, split: str = "train", max_tokens: float | None = None,
            shard_tokens: int = SHARD_TOKENS, workers: int | None = None, download_dir=None,
            log_every: float = 30.0, in_flight: int = 4) -> dict:
    """Tokenize one split of FineWeb-Edu into uint16 shards on local disk, copying each shard to Drive.

    Row groups are tokenized by a pool of processes and reassembled in order, so the shards do not depend on
    the number of workers. Shards end at row-group boundaries and record the position after them, so an
    interrupted run resumes exactly where its last shard (on local disk, or else on Drive) ended.
    """
    spec = DATASETS[DATASET]
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(drive_dir) if drive_dir else None
    state = load_state(local_dir, drive_dir, split)
    budget = int(max_tokens) if max_tokens and split == "train" else None
    if state["done"] and budget and state["tokens"] < budget and not state.get("exhausted"):
        state["done"] = False
    if state["done"]:
        print(f"[{split}] already complete: {len(state['shards'])} shards, {state['tokens']:,} tokens")
        write_json(state_path(local_dir, split), state)
        return state
    workers = workers or os.cpu_count() or 1
    ctx = get_context("forkserver" if "forkserver" in get_all_start_methods() else "spawn")
    if ctx.get_start_method() == "forkserver":
        ctx.set_forkserver_preload(["fineweb"])
    pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                               initargs=(os.environ.get("LLM_OFFLINE_GPT2"),))
    copier = DriveCopier(local_dir, drive_dir, split) if drive_dir else None
    if copier:
        copier.sync(state)
    names = hub_files(spec, split)
    downloader = Downloader(spec, names, Path(download_dir or local_dir / "parquet"), state["next"][0])
    source = TaskSource(split, spec["holdout_docs"], downloader, tuple(state["next"]))

    pending, pending_tokens, end = [], 0, tuple(state["next"])
    session = {"workers": workers, "tokens": 0, "docs": 0, "seconds": 0.0}
    t0 = last_log = time.time()
    current_file = state["next"][0]

    def flush():
        nonlocal pending, pending_tokens
        name = f"{split}_{len(state['shards']):06d}.bin"
        tmp = local_dir / (name + ".tmp")
        arr = np.concatenate([p[0] for p in pending])
        arr.tofile(tmp)
        os.replace(tmp, local_dir / name)
        docs, chars = sum(p[1] for p in pending), sum(p[2] for p in pending)
        state["docs"] += docs
        state["tokens"] += int(arr.size)
        state["chars"] += chars
        state["next"] = list(end)
        rec = {"file": name, "tokens": int(arr.size), "docs": docs, "chars": chars, "end": list(end),
               "docs_total": state["docs"], "tokens_total": state["tokens"], "chars_total": state["chars"]}
        state["shards"].append(rec)
        write_json(state_path(local_dir, split), state)
        if copier:
            copier.put(rec)
        print(f"[{split}] wrote {name}: {arr.size:,} tokens, {state['tokens']:,} in total")
        pending, pending_tokens = [], 0

    window = deque()
    try:
        while True:
            while len(window) < in_flight * workers:
                task = source.next(block=not window)
                if task is None:
                    break
                fi, rg, path, lo, hi, last = task
                window.append((task, pool.submit(_encode, path, rg, lo, hi, spec["text"])))
            if not window:
                break
            (fi, rg, _, _, _, last), res = window.popleft()
            arr, docs, chars = res.result(timeout=RESULT_TIMEOUT)
            if fi != current_file:
                downloader.release(current_file)
                current_file = fi
            pending.append((arr, docs, chars))
            pending_tokens += arr.size
            session["tokens"] += int(arr.size)
            session["docs"] += docs
            end = (fi + 1, 0) if last else (fi, rg + 1)
            over = budget is not None and state["tokens"] + pending_tokens >= budget
            if pending_tokens >= shard_tokens or over:
                flush()
            if over:
                break
            if time.time() - last_log > log_every:
                rate = session["tokens"] / (time.time() - t0)
                print(f"[{split}] {state['tokens'] + pending_tokens:,} tokens, file {fi + 1}/{len(names)}, "
                      f"{rate / 1e6:.2f}M tok/s with {workers} workers")
                last_log = time.time()
        if pending:
            flush()
        state["exhausted"] = source.exhausted and not window
    except BaseException:
        if copier:
            copier.close()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        downloader.close()

    session.update(seconds=time.time() - t0, download_wait_s=downloader.wait_s, download_s=downloader.download_s)
    state["sessions"].append(session)
    state["done"] = True
    if copier:
        copier.close(state)
        session.update(copy_s=copier.copy_s, copied_gb=copier.copied_bytes / 1e9)
        copier.state["sessions"] = state["sessions"]
        write_json(state_path(drive_dir, split), copier.state)
    write_json(state_path(local_dir, split), state)
    if budget is not None and state["exhausted"] and state["tokens"] < budget:
        print(f"[{split}] the dataset ran out at {state['tokens']:,} tokens, below the budget of {budget:,}: "
              f"training will use the {state['tokens']:,} available")
    rate = session["tokens"] / max(session["seconds"], 1e-9)
    print(f"[{split}] done: {state['tokens']:,} tokens, {state['docs']:,} docs in {len(state['shards'])} shards; "
          f"this session {session['tokens']:,} tokens in {session['seconds']:.0f}s = {rate / 1e6:.2f}M tok/s "
          f"with {workers} workers (waited {downloader.wait_s:.0f}s for downloads)")
    return state


class ShardStream:
    """Batches of sequences from shards that may still be in preparation or only on Drive.

    Shards are read in order; inside each shard the windows of seq_len + 1 tokens (stride seq_len) are
    visited in a permutation fixed by (seed, epoch, shard). The position is counted in sequences, so the
    batches of a step do not depend on the micro-batch size, and resuming from state_dict() continues the
    same sequence. A shard missing from local disk is copied from Drive, and the next one is prefetched;
    with a Drive directory, local shards already copied there are deleted once used.
    """

    def __init__(self, local_dir, drive_dir, split: str, batch_size: int, seq_len: int, seed: int = 0,
                 shuffle: bool = True, wait_timeout: float = 4 * 3600, poll: float = 10.0,
                 delete_used: bool | None = None):
        self.local_dir = Path(local_dir)
        self.drive_dir = Path(drive_dir) if drive_dir else None
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.split, self.B, self.T, self.seed, self.shuffle = split, batch_size, seq_len, seed, shuffle
        self.wait_timeout, self.poll = wait_timeout, poll
        same = self.drive_dir is not None and self.drive_dir.resolve() == self.local_dir.resolve()
        self.delete_used = (self.drive_dir is not None and not same) if delete_used is None else delete_used
        self.epoch, self.shard, self.pos = 0, 0, 0
        self._loaded, self._prefetch = None, None
        self.stage_s, self.wait_s = 0.0, 0.0

    def _states(self):
        local = read_json(state_path(self.local_dir, self.split))
        remote = read_json(state_path(self.drive_dir, self.split)) if self.drive_dir else None
        return local, remote

    def _listing(self):
        local, remote = self._states()
        best = max([s for s in (local, remote) if s], key=lambda s: (len(s["shards"]), s["done"]), default=None)
        return best or new_state()

    def _on_drive(self, name: str) -> bool:
        _, remote = self._states()
        return bool(remote) and any(s["file"] == name for s in remote["shards"])

    def _local_file(self, rec: dict) -> Path | None:
        path = self.local_dir / rec["file"]
        if path.exists() and path.stat().st_size == 2 * rec["tokens"]:
            return path
        if self.drive_dir and self._on_drive(rec["file"]):
            t0 = time.time()
            tmp = path.with_name(path.name + ".tmp")
            shutil.copyfile(self.drive_dir / rec["file"], tmp)
            os.replace(tmp, path)
            self.stage_s += time.time() - t0
            return path
        return None

    def _record(self, k: int) -> dict | None:
        """Shard k, waiting while it is being prepared; None at the end of a complete split."""
        t0, warned = time.time(), False
        while True:
            listing = self._listing()
            if k < len(listing["shards"]):
                return listing["shards"][k]
            if listing["done"]:
                return None
            if not warned:
                print(f"[{self.split}] waiting for shard {k} to be prepared")
                warned = True
            if time.time() - t0 > self.wait_timeout:
                raise TimeoutError(f"shard {k} of {self.split} not ready after {self.wait_timeout:.0f}s: "
                                   "is the preparation running?")
            time.sleep(self.poll)
            self.wait_s += self.poll

    def _start_prefetch(self, k: int):
        listing = self._listing()
        if k < len(listing["shards"]):
            rec = listing["shards"][k]
            self._prefetch = threading.Thread(target=self._local_file, args=(rec,), daemon=True)
            self._prefetch.start()

    def _order(self, n: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(n)
        return np.random.default_rng([self.seed, self.epoch, self.shard]).permutation(n)

    def _load(self):
        while True:
            rec = self._record(self.shard)
            if rec is None:
                if self.shard == 0:
                    raise RuntimeError(f"the {self.split} split has no shards")
                self.epoch, self.shard, self.pos = self.epoch + 1, 0, 0
                continue
            if self._prefetch is not None:
                self._prefetch.join()
                self._prefetch = None
            path = self._local_file(rec)
            if path is None:
                raise FileNotFoundError(f"{rec['file']} is neither on local disk nor on Drive")
            data = np.memmap(path, dtype=np.uint16, mode="r")
            n = (len(data) - 1) // self.T
            if self.pos >= n:
                self.shard, self.pos = self.shard + 1, 0
                continue
            self._loaded = (self.epoch, self.shard, rec["file"], data, self._order(n))
            self._cleanup()
            self._start_prefetch(self.shard + 1)
            return

    def _cleanup(self):
        if not self.delete_used:
            return
        _, remote = self._states()
        on_drive = [r["file"] for r in remote["shards"]] if remote else []
        for i, name in enumerate(on_drive):
            used = i < self.shard if self.epoch == 0 else i not in (self.shard, self.shard + 1)
            if used:
                (self.local_dir / name).unlink(missing_ok=True)

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "shard": self.shard, "pos": self.pos, "seed": self.seed, "seq_len": self.T}

    def load_state_dict(self, state: dict):
        assert state["seq_len"] == self.T, "sequence length differs from the checkpoint"
        self.epoch, self.shard, self.pos, self.seed = state["epoch"], state["shard"], state["pos"], state["seed"]
        self._loaded = None

    def reset(self):
        self.epoch, self.shard, self.pos, self._loaded = 0, 0, 0, None

    @property
    def total_tokens(self) -> int:
        return self._listing()["tokens"]

    def next_batch(self, device: str | torch.device = "cpu"):
        rows, need = [], self.B
        offsets = np.arange(self.T + 1)
        while need:
            if self._loaded is None or self._loaded[:2] != (self.epoch, self.shard):
                self._load()
            _, _, _, data, order = self._loaded
            take = min(need, len(order) - self.pos)
            starts = order[self.pos:self.pos + take] * self.T
            rows.append(data[starts[:, None] + offsets])
            self.pos += take
            need -= take
            if self.pos == len(order):
                self.shard, self.pos = self.shard + 1, 0
        buf = torch.from_numpy(np.concatenate(rows).astype(np.int64))
        x, y = buf[:, :-1], buf[:, 1:]
        if torch.device(device).type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y
