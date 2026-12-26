import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import EOT, ShardLoader, Tokenizer, prepare_split, shard_files, stage_shards, train_bpe

WORDS = "the a cat dog girl boy sun tree happy sad ran jumped saw big little red blue named Lily Tom park ball".split()


def make_docs(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    docs = []
    for _ in range(n):
        sentences = [" ".join(rng.choices(WORDS, k=rng.randint(4, 12))).capitalize() + "." for _ in range(rng.randint(1, 4))]
        docs.append(" ".join(sentences))
    return docs


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    return train_bpe(make_docs(2000), vocab_size=400, out_path=path)


def test_tokenizer_roundtrip(tokenizer):
    assert tokenizer.eot_id == 0
    assert tokenizer.vocab_size <= 400
    for text in make_docs(20, seed=1) + ["Ünïcødé 😀 and\nnew lines\ttabs."]:
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.eot_id not in tokenizer.encode(f"before {EOT} after")


def test_gpt2_tokenizer(full_gpt2, tmp_path):
    tok = Tokenizer("gpt2")
    assert tok.vocab_size == 50257 and tok.eot_id == 50256
    assert tok.decode(tok.encode("Hello world")) == "Hello world"
    assert tok.eot_id not in tok.encode(f"before {EOT} after")
    assert tok.decode(tok.encode("Hello") + [50300]) == "Hello"
    (tmp_path / "meta.json").write_text(json.dumps({"tokenizer": "gpt2"}))
    assert Tokenizer.from_data_dir(tmp_path).kind == "gpt2"


def test_tokenizer_from_data_dir(tokenizer, tmp_path):
    (tmp_path / "tokenizer.json").write_text(tokenizer._tok.to_str())
    tok = Tokenizer.from_data_dir(tmp_path)
    assert tok.vocab_size == tokenizer.vocab_size and tok.eot_id == 0
    assert tok.decode(tok.encode("Hello world")) == "Hello world"


def run_prepare(docs, tokenizer, out_dir, shard_tokens, fail_after=None):
    def docs_from(start):
        for i, doc in enumerate(docs[start:], start=start):
            if fail_after is not None and i >= fail_after:
                raise ConnectionError("simulated interruption")
            yield doc
    return prepare_split(docs_from, tokenizer, out_dir, "train", shard_tokens=shard_tokens, batch_docs=50)


def test_prepare_split_shards(tokenizer, tmp_path):
    docs = make_docs(1000)
    state = run_prepare(docs, tokenizer, tmp_path, shard_tokens=5000)
    files = shard_files(tmp_path, "train")
    assert len(files) == len(state["shards"]) > 2 and state["done"]
    data = np.concatenate([np.fromfile(f, dtype=np.uint16) for f in files])
    expected = np.concatenate([[tokenizer.eot_id, *ids] for ids in tokenizer.encode_batch(docs)]).astype(np.uint16)
    assert np.array_equal(data, expected)
    for f in files:
        assert np.fromfile(f, dtype=np.uint16)[0] == tokenizer.eot_id
    assert sum(s["tokens"] for s in state["shards"]) == data.size


def test_prepare_split_resume(tokenizer, tmp_path):
    docs = make_docs(1000)
    run_prepare(docs, tokenizer, tmp_path / "ref", shard_tokens=5000)
    with pytest.raises(ConnectionError):
        run_prepare(docs, tokenizer, tmp_path / "resumed", shard_tokens=5000, fail_after=620)
    partial = json.loads((tmp_path / "resumed" / "train_state.json").read_text())
    assert 0 < partial["docs_done"] < 620 and not partial["done"]
    run_prepare(docs, tokenizer, tmp_path / "resumed", shard_tokens=5000)
    ref, res = shard_files(tmp_path / "ref", "train"), shard_files(tmp_path / "resumed", "train")
    assert [f.name for f in ref] == [f.name for f in res]
    for a, b in zip(ref, res):
        assert a.read_bytes() == b.read_bytes()
    assert not list((tmp_path / "resumed").glob("*.tmp"))


def write_shards(tmp_path, sizes):
    files, start = [], 0
    for i, n in enumerate(sizes):
        f = tmp_path / f"train_{i:06d}.bin"
        np.arange(start, start + n, dtype=np.uint16).tofile(f)
        files.append(f)
        start += n
    return files


def test_loader_shift_and_epochs(tmp_path):
    files = write_shards(tmp_path, [1000, 1500, 1200])
    loader = ShardLoader(files, batch_size=4, seq_len=16, seed=0)
    seen_epochs = set()
    for _ in range(300):
        x, y = loader.next_batch()
        assert x.shape == y.shape == (4, 16) and x.dtype == torch.int64
        assert torch.equal(x.flatten()[1:], y.flatten()[:-1])
        assert torch.equal(y - x, torch.ones_like(x))
        seen_epochs.add(loader.epoch)
    assert len(seen_epochs) > 3


def test_loader_resume(tmp_path):
    files = write_shards(tmp_path, [1000, 1500, 1200])
    a = ShardLoader(files, batch_size=4, seq_len=16, seed=3)
    for _ in range(137):
        a.next_batch()
    state = json.loads(json.dumps(a.state_dict()))
    expected = [a.next_batch() for _ in range(100)]
    b = ShardLoader(files, batch_size=4, seq_len=16, seed=3)
    b.load_state_dict(state)
    for (xa, ya), (xb, yb) in zip(expected, (b.next_batch() for _ in range(100))):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_loader_without_shuffle_is_deterministic(tmp_path):
    files = write_shards(tmp_path, [1000, 1500])
    loader = ShardLoader(files, batch_size=2, seq_len=8, shuffle=False)
    first = [loader.next_batch()[0] for _ in range(5)]
    loader.reset()
    assert all(torch.equal(a, loader.next_batch()[0]) for a in first)
    assert first[0][0, 0].item() == 0


def test_stage_shards(tmp_path):
    src = tmp_path / "drive"
    src.mkdir()
    write_shards(src, [1000, 1500])
    (src / "meta.json").write_text("{}")
    dst = stage_shards(src, tmp_path / "local")
    assert sorted(p.name for p in dst.iterdir()) == ["meta.json", "train_000000.bin", "train_000001.bin"]
    mtime = (dst / "train_000000.bin").stat().st_mtime_ns
    stage_shards(src, dst)
    assert (dst / "train_000000.bin").stat().st_mtime_ns == mtime


def test_cli_prepare_info_check(tokenizer, tmp_path, monkeypatch, capsys):
    import argparse
    import data

    docs = {"train": make_docs(800, seed=10), "val": make_docs(100, seed=11)}

    def fake_iter_docs(dataset, split, start=0, max_docs=None, source="auto", timeout=None):
        items = docs[split][:max_docs] if max_docs else docs[split]
        yield from items[start:]

    monkeypatch.setattr(data, "iter_docs", fake_iter_docs)
    out = tmp_path / "tinystories_small"
    out.mkdir()
    (out / "tokenizer.json").write_text(tokenizer._tok.to_str())
    data.cmd_prepare(argparse.Namespace(dataset="tinystories", out=str(out), splits=["val", "train"], max_docs=500,
                                        max_val_docs=None, shard_tokens=4000, batch_docs=64, retries=0,
                                        source="auto", timeout=5.0))
    meta = json.loads((out / "meta.json").read_text())
    assert meta["tokenizer"] == "bpe" and meta["eot_id"] == 0 and meta["max_docs"] == 500
    train_state = json.loads((out / "train_state.json").read_text())
    assert train_state["docs_done"] == 500 and train_state["done"]
    data.cmd_check(argparse.Namespace(dir=str(out), docs=50, examples=2, source="auto", timeout=5.0))
    text = capsys.readouterr().out
    assert "round trip: 50/50 documents decode exactly" in text
    assert docs["train"][0] in text


def test_with_timeout_passes_items_and_errors():
    from data import with_timeout
    assert list(with_timeout(iter(range(5)), 5.0)) == list(range(5))

    def failing():
        yield 1
        raise ConnectionError("network down")
    with pytest.raises(ConnectionError):
        list(with_timeout(failing(), 5.0))


def test_with_timeout_abandons_a_stalled_read():
    import threading
    from data import with_timeout
    release = threading.Event()

    def stalled():
        yield "first"
        release.wait()
        yield "late"
    it = with_timeout(stalled(), 0.2)
    assert next(it) == "first"
    with pytest.raises(TimeoutError):
        next(it)
    release.set()


def test_iter_docs_from_parquet_files(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import data

    texts = [f"story {i}" for i in range(2500)]
    files = {}
    for k, (a, b) in enumerate([(0, 1200), (1200, 2500)]):
        path = tmp_path / f"train-{k}.parquet"
        pq.write_table(pa.table({"text": texts[a:b]}), path, row_group_size=300)
        files[f"data/train-{k}.parquet"] = str(path)
    downloads = []
    monkeypatch.setattr(data, "hub_files", lambda spec, split: sorted(files))
    monkeypatch.setitem(sys.modules, "huggingface_hub", type(sys)("huggingface_hub"))
    sys.modules["huggingface_hub"].hf_hub_download = lambda repo, name, repo_type: downloads.append(name) or files[name]

    assert list(data.iter_docs("tinystories", "train", max_docs=10)) == texts[:10]
    assert downloads == ["data/train-0.parquet"]
    assert list(data.iter_docs("tinystories", "train", start=1100, max_docs=1500)) == texts[1100:1500]
    assert list(data.iter_docs("tinystories", "train", start=5, max_docs=None, source="parquet")) == texts[5:]
    assert list(data.iter_docs("fineweb-edu", "val", max_docs=None, source="parquet")) == texts[:10_000]
    assert list(data.iter_docs("fineweb-edu", "val", start=100, max_docs=200, source="parquet")) == texts[100:200]
    assert list(data.iter_docs("tinystories", "train", start=1300, max_docs=1300)) == []
