import json
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from fsspec.implementations.local import LocalFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fineweb
import space
from data import DATASETS, EOT, gpt2_encoding, main as data_main
from fineweb import ShardStream, prepare
from test_data import make_docs

HOLDOUT = 120
ROWS = [300, 260, 240]


@pytest.fixture(scope="module")
def docs():
    texts = make_docs(sum(ROWS), seed=3)
    texts[5] = f"a story with {EOT} inside"
    return texts


@pytest.fixture(scope="module")
def parquet_files(docs, tmp_path_factory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = tmp_path_factory.mktemp("hub")
    files, start = {}, 0
    for k, n in enumerate(ROWS):
        name = f"sample/10BT/{k:03d}_00000.parquet"
        path = d / f"{k:03d}.parquet"
        counts = [len(ids) for ids in gpt2_encoding().encode_ordinary_batch(
            [t.replace(EOT, "") for t in docs[start:start + n]])]
        pq.write_table(pa.table({"text": docs[start:start + n], "id": list(range(start, start + n)),
                                 "token_count": counts}), path, row_group_size=50)
        files[name] = path
        start += n
    return files


@pytest.fixture
def hub(parquet_files, monkeypatch):
    downloads = []
    fail = set()

    def download(spec, name, dest_dir):
        downloads.append(name)
        if name in fail:
            fail.discard(name)
            raise ConnectionError(f"simulated failure for {name}")
        dst = Path(dest_dir) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parquet_files[name], dst)
        return dst

    monkeypatch.setattr(fineweb, "hub_files", lambda spec, split: sorted(parquet_files))
    monkeypatch.setattr(fineweb, "read_token_counts", lambda spec, name: fineweb.column_from_ranges(
        LocalFileSystem(), str(parquet_files[name]), "token_count"))
    monkeypatch.setattr(fineweb, "download_file", download)
    monkeypatch.setattr(fineweb, "DOWNLOAD_RETRIES", 0)
    monkeypatch.setitem(DATASETS["fineweb-edu"], "holdout_docs", HOLDOUT)
    return {"downloads": downloads, "fail": fail}


def encode(texts):
    enc = gpt2_encoding()
    out = []
    for ids in enc.encode_ordinary_batch([t.replace(EOT, "") for t in texts]):
        out += [enc.eot_token] + ids
    return np.array(out, dtype=np.uint16)


def read_split(d, split):
    state = json.loads((Path(d) / f"{split}_state.json").read_text())
    return state, [np.fromfile(Path(d) / s["file"], dtype=np.uint16) for s in state["shards"]]


def test_prepare_matches_direct_tokenization(hub, docs, tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    val = prepare(local, drive, "val", workers=2, log_every=0)
    train = prepare(local, drive, "train", shard_tokens=5_000, workers=3, log_every=0)
    _, val_shards = read_split(local, "val")
    _, train_shards = read_split(local, "train")
    assert np.array_equal(np.concatenate(val_shards), encode(docs[:HOLDOUT]))
    assert np.array_equal(np.concatenate(train_shards), encode(docs[HOLDOUT:]))
    assert val["docs"] == HOLDOUT and train["docs"] == len(docs) - HOLDOUT
    assert train["chars"] == sum(len(t.replace(EOT, "")) for t in docs[HOLDOUT:])
    assert all(s.size >= 5_000 for s in train_shards[:-1]) and len(train_shards) > 3
    assert train["done"] and train["exhausted"] and train["sessions"][0]["workers"] == 3

    drive_state, drive_shards = read_split(drive, "train")
    assert drive_state["done"] and len(drive_shards) == len(train_shards)
    assert all(np.array_equal(a, b) for a, b in zip(drive_shards, train_shards))
    assert not list((local / "parquet").rglob("*.parquet"))

    single = prepare(tmp_path / "one", None, "train", shard_tokens=5_000, workers=1, log_every=0)
    _, one = read_split(tmp_path / "one", "train")
    assert [s["tokens"] for s in single["shards"]] == [s["tokens"] for s in train["shards"]]
    assert all(np.array_equal(a, b) for a, b in zip(one, train_shards))


def test_prepare_resumes_exactly_from_local_or_drive(hub, tmp_path):
    ref = prepare(tmp_path / "ref", None, "train", shard_tokens=5_000, workers=2, log_every=0)
    _, ref_shards = read_split(tmp_path / "ref", "train")

    local, drive = tmp_path / "local", tmp_path / "drive"
    hub["fail"].add("sample/10BT/002_00000.parquet")
    with pytest.raises(ConnectionError):
        prepare(local, drive, "train", shard_tokens=5_000, workers=2, log_every=0)
    partial, _ = read_split(drive, "train")
    assert 0 < len(partial["shards"]) < len(ref["shards"]) and not partial["done"]
    shutil.rmtree(local)
    prepare(local, drive, "train", shard_tokens=5_000, workers=3, log_every=0)
    state, shards = read_split(drive, "train")
    assert state["done"] and len(shards) == len(ref_shards)
    assert all(np.array_equal(a, b) for a, b in zip(shards, ref_shards))
    local_state = json.loads((local / "train_state.json").read_text())
    assert local_state["shards"] == state["shards"]
    rebuilt = [i for i, rec in enumerate(state["shards"]) if (local / rec["file"]).exists()]
    assert rebuilt == list(range(len(partial["shards"]), len(ref_shards)))


def test_prepare_budget_can_be_extended(hub, tmp_path):
    ref = prepare(tmp_path / "ref", None, "train", shard_tokens=5_000, workers=2, log_every=0)
    d = tmp_path / "budget"
    small = prepare(d, None, "train", max_tokens=12_000, shard_tokens=5_000, workers=2, log_every=0)
    assert small["done"] and not small["exhausted"] and 12_000 <= small["tokens"] < ref["tokens"]
    assert prepare(d, None, "train", max_tokens=12_000, workers=2)["tokens"] == small["tokens"]
    full = prepare(d, None, "train", max_tokens=1e9, shard_tokens=5_000, workers=2, log_every=0)
    _, a = read_split(d, "train")
    _, b = read_split(tmp_path / "ref", "train")
    assert full["tokens"] == ref["tokens"] and np.array_equal(np.concatenate(a), np.concatenate(b))


@pytest.fixture
def prepared(hub, tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    prepare(local, drive, "train", shard_tokens=4_000, workers=2, log_every=0)
    return local, drive


def epoch_batches(d, batch_size, seq_len):
    state = json.loads((Path(d) / "train_state.json").read_text())
    return sum((r["tokens"] - 1) // seq_len for r in state["shards"]) // batch_size


def batches(loader, n):
    return [loader.next_batch() for _ in range(n)]


def test_stream_shift_and_micro_batch_independence(prepared):
    local, drive = prepared
    tokens = np.concatenate(read_split(local, "train")[1])
    big = ShardStream(local, None, "train", batch_size=8, seq_len=16, seed=1)
    small = ShardStream(local, None, "train", batch_size=2, seq_len=16, seed=1)
    for x, y in batches(big, 80):
        parts = batches(small, 4)
        assert np.array_equal(x.numpy(), np.concatenate([p[0].numpy() for p in parts]))
        assert np.array_equal(y.numpy(), np.concatenate([p[1].numpy() for p in parts]))
        assert np.array_equal(x[:, 1:].numpy(), y[:, :-1].numpy())
    assert big.shard > 0
    unshuffled = ShardStream(local, None, "train", batch_size=1, seq_len=16, shuffle=False)
    x, _ = unshuffled.next_batch()
    assert np.array_equal(x[0].numpy(), tokens[:16])


def test_stream_resume_and_epochs(prepared):
    local, _ = prepared
    n = epoch_batches(local, 4, 32) + 20
    ref = ShardStream(local, None, "train", batch_size=4, seq_len=32, seed=2)
    expected = batches(ref, n)
    assert ref.epoch == 1
    run = ShardStream(local, None, "train", batch_size=4, seq_len=32, seed=2)
    batches(run, n // 3)
    state = json.loads(json.dumps(run.state_dict()))
    resumed = ShardStream(local, None, "train", batch_size=4, seq_len=32, seed=0)
    resumed.load_state_dict(state)
    for (xa, ya), (xb, yb) in zip(expected[n // 3:], batches(resumed, n - n // 3)):
        assert np.array_equal(xa.numpy(), xb.numpy()) and np.array_equal(ya.numpy(), yb.numpy())


def test_stream_stages_from_drive_and_deletes_used_shards(prepared, tmp_path):
    local, drive = prepared
    expected = batches(ShardStream(local, None, "train", batch_size=4, seq_len=32, seed=2),
                       epoch_batches(local, 4, 32) + 20)
    fresh = tmp_path / "fresh"
    loader = ShardStream(fresh, drive, "train", batch_size=4, seq_len=32, seed=2)
    seen = []
    for xa, _ in expected:
        xb, _ = loader.next_batch()
        assert np.array_equal(xa.numpy(), xb.numpy())
        seen.append(sorted(p.name for p in fresh.glob("train_*.bin")))
    assert (loader.epoch, loader.shard) >= (1, 0)
    assert all(len(s) <= 2 for s in seen)
    assert loader.stage_s > 0


def test_stream_waits_for_shards_in_preparation(hub, tmp_path):
    ref_dir = tmp_path / "ref"
    prepare(ref_dir, None, "train", shard_tokens=4_000, workers=2, log_every=0)
    expected = batches(ShardStream(ref_dir, None, "train", batch_size=4, seq_len=32, seed=5), 120)

    local, drive = tmp_path / "local", tmp_path / "drive"
    gate = threading.Event()
    worker = threading.Thread(target=lambda: (gate.wait(), prepare(local, drive, "train", shard_tokens=4_000,
                                                                   workers=2, log_every=0)))
    worker.start()
    loader = ShardStream(local, drive, "train", batch_size=4, seq_len=32, seed=5, poll=0.05, wait_timeout=120)
    gate.set()
    got = batches(loader, 120)
    worker.join()
    assert loader.wait_s > 0
    for (xa, _), (xb, _) in zip(expected, got):
        assert np.array_equal(xa.numpy(), xb.numpy())

    with pytest.raises(TimeoutError, match="is the preparation running"):
        ShardStream(tmp_path / "empty", None, "train", 1, 8, poll=0.01, wait_timeout=0.05).next_batch()


def test_cli_prepare_checks_space_first(hub, tmp_path, monkeypatch, capsys):
    local, drive, run = tmp_path / "local", tmp_path / "drive", tmp_path / "run"
    monkeypatch.setattr(space, "free_bytes", lambda path: 5e9)
    args = ["data.py", "prepare", "--dataset", "fineweb-edu", "--out", str(local), "--drive", str(drive),
            "--run-dir", str(run), "--max-tokens", "10e9", "--workers", "2", "--shard-tokens", "5000"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="not enough space on Drive and local disk"):
        data_main()
    assert not drive.exists() and not local.exists()

    monkeypatch.setattr(space, "free_bytes", lambda path: 1e12)
    monkeypatch.setattr(sys, "argv", args)
    data_main()
    out = capsys.readouterr().out
    assert "fits" in out and "chars/token" in out and "M tok/s" in out
    assert "census (token_count + one" in out and "vs actual" in out and "difference +0 (+0.0000%)" in out
    meta = json.loads((drive / "meta.json").read_text())
    assert meta["tokenizer"] == "gpt2" and meta["holdout_docs"] == HOLDOUT
    from data import Tokenizer
    assert Tokenizer.from_data_dir(drive).kind == "gpt2"


def test_space_plan():
    p = space.plan(10e9)
    assert p["steps"] == 19_073 and 120e6 < p["params"] < 128e6
    drive = p["drive"]
    assert drive["training shards"] == 20e9
    ckpt = next(v for k, v in drive.items() if k.startswith("checkpoints"))
    assert 4.4e9 < ckpt < 4.6e9
    snaps = next(v for k, v in drive.items() if k.startswith("bf16 snapshots"))
    assert snaps == 19 * 2 * p["params"]
    assert 29e9 < sum(drive.values()) < 32e9


def test_worker_errors_reach_the_caller(hub, parquet_files, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"body": [f"doc {i}" for i in range(300)]}), bad, row_group_size=50)
    monkeypatch.setitem(parquet_files, "sample/10BT/000_00000.parquet", bad)
    monkeypatch.setattr(fineweb, "RESULT_TIMEOUT", 30.0)
    with pytest.raises(Exception):
        prepare(tmp_path / "local", None, "train", workers=2, log_every=0)
    assert not (tmp_path / "local" / "train_000000.bin").exists()


def test_census_counts_one_eot_per_document_and_excludes_validation(hub, parquet_files):
    import pyarrow.parquet as pq
    counts = [pq.read_table(parquet_files[n], columns=["token_count"]).column(0).to_numpy() for n in
              sorted(parquet_files)]
    c = fineweb.census()
    assert c["val"] == {"docs": HOLDOUT, "tokens": int(counts[0][:HOLDOUT].sum()) + HOLDOUT}
    train_docs = sum(map(len, counts)) - HOLDOUT
    assert c["train"] == {"docs": train_docs,
                          "tokens": int(sum(x.sum() for x in counts) - counts[0][:HOLDOUT].sum()) + train_docs}


def test_read_ranges_selects_row_groups(parquet_files, docs):
    table = fineweb.read_ranges(LocalFileSystem(), str(parquet_files["sample/10BT/001_00000.parquet"]),
                                ["text", "token_count"], [1, 3])
    assert table.column("text").to_pylist() == docs[350:400] + docs[450:500]


def test_check_subset(hub, parquet_files, docs, monkeypatch, capsys):
    monkeypatch.setattr(fineweb, "read_subset", lambda spec, name, rgs: fineweb.read_ranges(
        LocalFileSystem(), str(parquet_files[name]), ["text", "token_count"], rgs))
    r = fineweb.check_subset(n_docs=70)
    out = capsys.readouterr().out
    assert r["docs"] == 70 and r["round_trip_errors"] == 0 and r["count_mismatches"] == 0
    assert "70/70 documents decode exactly" in out and "first 30 tokens" in out
