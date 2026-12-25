import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sft_data
from chat import IGNORE_INDEX, ChatFormat, labels, segments
from data import Tokenizer
from sft_data import SFTData, SFTLoader, epoch_batches, micro_batches, padding_stats
from vocab import MINI_EOT

WORDS = "the a cat dog river sun moon tree house water light green small quick answer question".split()


def conversation(rng, i):
    kind = i % 10
    turns = int(rng.integers(1, 4))
    msgs = [{"role": "system", "content": "You are a concise assistant."}] if kind in (1, 2, 3) else []
    for _ in range(turns):
        for role in ("user", "assistant"):
            n = int(rng.integers(3, 40))
            msgs.append({"role": role, "content": " ".join(rng.choice(WORDS, n)) + "."})
    if kind == 4 and i % 20 == 4:
        msgs[-1]["content"] = "x" * 6000
    if kind == 5 and i % 30 == 5:
        msgs = [m for m in msgs if m["role"] != "assistant"]
    if kind == 6 and i % 30 == 6:
        msgs = msgs + [{"role": "system", "content": "late"}]
    return msgs


def write_parquet(path, rows, start, seed):
    rng = np.random.default_rng(seed)
    convs = [conversation(rng, start + i) for i in range(rows)]
    sources = [f"source-{(start + i) % 3}" for i in range(rows)]
    pq.write_table(pa.table({"messages": convs, "source": sources}), path, row_group_size=50)
    return convs


@pytest.fixture
def smol(tmp_path, monkeypatch):
    return build_smol(tmp_path, monkeypatch)


def build_smol(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    (hub / "data").mkdir(parents=True)
    files = {"train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
             "val": ["data/test-00000-of-00001.parquet"]}
    convs = {"train": write_parquet(hub / files["train"][0], 230, 0, 1)
             + write_parquet(hub / files["train"][1], 170, 230, 2),
             "val": write_parquet(hub / files["val"][0], 90, 1000, 3)}
    downloads = []

    def download(name, dest_dir):
        downloads.append(name)
        dst = Path(dest_dir) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hub / name, dst)
        return dst

    monkeypatch.setattr(sft_data, "hub_files", lambda split: files[split])
    monkeypatch.setattr(sft_data, "download_file", download)
    return {"convs": convs, "downloads": downloads, "tmp": tmp_path}


def prepare(smol, name, **kw):
    kw = {"subset": 300, "seed": 5, "workers": 0, "block_size": 256, **kw}
    return sft_data.prepare(smol["tmp"] / name / "local", smol["tmp"] / name / "drive",
                            download_dir=smol["tmp"] / name / "parquet", **kw)


def test_prepare_counts_and_tokens(smol, capsys):
    meta = prepare(smol, "a")
    tok, fmt = Tokenizer.from_meta(meta), ChatFormat.gpt2(MINI_EOT)
    assert meta["chat"] == fmt.to_meta() and meta["chat"]["real_vocab_size"] == MINI_EOT + 5
    assert (meta["vocab_size"], meta["eot_id"]) == (MINI_EOT + 1, MINI_EOT)
    for split, n in (("train", 300), ("val", 90)):
        s = meta["splits"][split]
        convs = smol["convs"][split]
        idx = sft_data.select([len(convs)], n if split == "train" else None, 5)
        chosen = [convs[i] for i in idx]
        assert s["selected"] == len(chosen) and s["rows_in_split"] == len(convs)
        assert s["kept"] + s["dropped_long"] + s["dropped_invalid"] == s["selected"]
        assert s["with_system"] == sum(c[0]["role"] == "system" for c in chosen)
        assert s["dropped_long"] > 0 and s["dropped_invalid"] > 0 and s["with_system"] > 0
        data = SFTData(smol["tmp"] / "a" / "drive", split)
        assert len(data) == s["kept"] and data.lengths.max() <= 257
        expected = []
        for i, c in zip(idx, chosen):
            try:
                ids, target = fmt.render(tok, c)
            except ValueError:
                continue
            if any(m["role"] == "assistant" for m in c) and len(ids) <= 257:
                expected.append((int(i), ids, target))
        assert [r for r, _, _ in expected] == data.rows.tolist()
        for k, (_, ids, target) in enumerate(expected):
            got_ids, got_target = data.item(k)
            assert got_ids.tolist() == ids and got_target.tolist() == target
        assert s["tokens"] == sum(len(ids) for _, ids, _ in expected)
        assert s["with_system_kept"] == sum(ids[1] == fmt.id("system") for _, ids, _ in expected)
        assert sum(v["kept"] for v in s["per_source"].values()) == s["kept"]
    out = capsys.readouterr().out
    assert "with a system message" in out and "longer than 256 tokens" in out
    assert not (smol["tmp"] / "a" / "parquet").exists()
    sft_data.main(["info", "--dir", str(smol["tmp"] / "a" / "drive"), "--batch-size", "16", "--micro-batch", "4"])
    out = capsys.readouterr().out
    assert "train: " in out and "with a system message" in out and out.count("padding with") == 4
    for f in sft_data.split_files("train") + ["meta.json"]:
        assert (smol["tmp"] / "a" / "local" / f).read_bytes() == (smol["tmp"] / "a" / "drive" / f).read_bytes()


def test_prepare_is_independent_of_workers_and_kept_when_done(smol, capsys):
    prepare(smol, "a")
    prepare(smol, "b", workers=2)
    for f in sft_data.split_files("train") + sft_data.split_files("val"):
        assert (smol["tmp"] / "a" / "drive" / f).read_bytes() == (smol["tmp"] / "b" / "drive" / f).read_bytes()
    n = len(smol["downloads"])
    shutil.rmtree(smol["tmp"] / "a" / "local")
    prepare(smol, "a")
    assert len(smol["downloads"]) == n and "already prepared" in capsys.readouterr().out
    meta = prepare(smol, "a", subset=100)
    assert len(smol["downloads"]) == n + 3 and meta["splits"]["train"]["selected"] == 100


def test_loader_epochs_buckets_and_resumption(smol):
    prepare(smol, "a")
    data = SFTData(smol["tmp"] / "a" / "drive", "train")
    loader = SFTLoader(data, batch_size=8, seed=3, bucket=4)
    seen = [loader.next_batch() for _ in range(loader.steps_per_epoch)]
    assert sorted(np.concatenate(seen).tolist()) == list(range(len(data)))
    assert sum(len(b) < 8 for b in seen) == (len(data) % 8 > 0) and len(seen) == -(-len(data) // 8)
    nxt = loader.next_batch()
    assert loader.epoch == 1 and loader.pos == 1
    assert not all(np.array_equal(a, b) for a, b in zip(seen, loader.batches(1)))

    ref = SFTLoader(data, 8, seed=3, bucket=4)
    run = [ref.next_batch() for _ in range(loader.steps_per_epoch + 5)]
    a = SFTLoader(data, 8, seed=3, bucket=4)
    for _ in range(loader.steps_per_epoch - 2):
        a.next_batch()
    state = a.state_dict()
    b = SFTLoader(data, 8, seed=3, bucket=4)
    b.load_state_dict(state)
    rest = [b.next_batch() for _ in range(7)]
    assert all(np.array_equal(x, y) for x, y in zip(rest, run[-7:]))
    assert np.array_equal(run[loader.steps_per_epoch], nxt)
    with pytest.raises(ValueError, match="batch_size"):
        SFTLoader(data, 4, seed=3, bucket=4).load_state_dict(state)


def test_bucketing_reduces_padding(smol):
    prepare(smol, "a")
    lengths = SFTData(smol["tmp"] / "a" / "drive", "train").lengths
    bucketed = padding_stats(lengths, 16, 4, seed=0, bucket=8)
    random = padding_stats(lengths, 16, 4, seed=0, bucket=1)
    assert bucketed["real"] == random["real"] == int((lengths - 1).sum())
    assert bucketed["padding_fraction"] < random["padding_fraction"]
    for b in epoch_batches(lengths, 16, 0, 0, 8):
        assert list(lengths[b]) == sorted(lengths[b], reverse=True)


def test_batch_tensors_follow_the_loss_mask(smol):
    prepare(smol, "a")
    data = SFTData(smol["tmp"] / "a" / "drive", "train")
    idx = epoch_batches(data.lengths, 6, 0, 0, 2)[0]
    for m in micro_batches(idx, 4):
        x, y = data.batch(m)
        assert x.shape == y.shape == (len(m), int(data.lengths[m].max()) - 1)
        for j, i in enumerate(m):
            ids, target = data.item(int(i))
            xi, yi = labels(ids.tolist(), target.tolist())
            n = len(xi)
            assert x[j, :n].tolist() == xi and y[j, :n].tolist() == yi
            assert (y[j, n:] == IGNORE_INDEX).all() and (x[j, n:] == data.pad_id).all()


def test_segments_show_the_mask():
    fmt = ChatFormat.gpt2(MINI_EOT)
    tok = Tokenizer.from_meta({"tokenizer": "gpt2", "eot_id": MINI_EOT, "chat": fmt.to_meta()})
    ids, target = fmt.render(tok, [{"role": "user", "content": "Hi"},
                                                 {"role": "assistant", "content": "Hello!"}])
    assert segments(tok, ids, target) == [("<|endoftext|><|user|>Hi<|end|><|assistant|>", False),
                                          ("Hello!<|end|>", True)]


def test_space_check_stops_before_downloading(smol, monkeypatch):
    monkeypatch.setattr(sft_data.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 10, 1000))
    with pytest.raises(SystemExit, match="not enough space"):
        prepare(smol, "a")
    assert smol["downloads"] == []
