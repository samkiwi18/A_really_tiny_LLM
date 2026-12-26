import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import prepare_split, train_bpe
from test_data import make_docs
from train import WSDSchedule, choose_micro_batch, list_checkpoints, main, peak_flops_for


def test_wsd_schedule():
    s = WSDSchedule.from_fraction(1e-3, warmup_steps=300, max_steps=5341, decay_frac=0.2)
    assert s.decay_start == 5341 - 1068
    assert s(0) == pytest.approx(1e-3 / 300)
    assert s(149) == pytest.approx(0.5e-3)
    assert s(299) == pytest.approx(1e-3)
    assert s(300) == s(s.decay_start - 1) == s(s.decay_start) == 1e-3
    mid = (s.decay_start + s.max_steps) // 2
    assert s(mid) == pytest.approx(1e-3 * (s.max_steps - mid) / (s.max_steps - s.decay_start))
    assert 0 < s(s.max_steps - 1) < 1e-5
    assert s(s.max_steps) == 0.0
    lrs = [s(i) for i in range(s.decay_start, s.max_steps + 1)]
    assert all(a > b for a, b in zip(lrs, lrs[1:]))


def test_wsd_schedule_is_a_function_of_step_only():
    a = WSDSchedule.from_fraction(1e-3, 50, 1000, 0.2)
    b = WSDSchedule.from_fraction(1e-3, 50, 1000, 0.2)
    assert [a(i) for i in range(1000)] == [b(i) for i in range(1000)]


def test_peak_flops_lookup():
    assert peak_flops_for("NVIDIA A100-SXM4-40GB") == 312e12
    assert peak_flops_for("NVIDIA A100-SXM4-80GB") == 312e12
    assert peak_flops_for("NVIDIA L4") == 121e12
    assert peak_flops_for("NVIDIA RTX PRO 6000 Blackwell Server Edition") == 480e12
    assert peak_flops_for("Tesla T4") == 65e12
    assert peak_flops_for("NVIDIA L40S") is None
    assert peak_flops_for("Some Unknown GPU") is None


@pytest.mark.parametrize("preset, mem_gb, seq_len, global_seqs, expected", [
    ("tiny", 42.4, 512, 256, 64),
    ("tiny", 24.1, 512, 256, 32),
    ("tiny", 15.8, 512, 256, 16),
    ("tiny", 101.0, 512, 256, 128),
    ("tiny", 500.0, 512, 256, 256),
    ("small", 24.1, 1024, 512, 8),
    ("small", 42.4, 1024, 512, 16),
    ("small", 85.1, 1024, 512, 32),
    ("small", 101.0, 1024, 512, 32),
])
def test_choose_micro_batch(preset, mem_gb, seq_len, global_seqs, expected):
    b = choose_micro_batch(preset, mem_gb * 1e9, seq_len, global_seqs)
    assert b == expected and global_seqs % b == 0


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    tok = train_bpe(make_docs(2000), vocab_size=400, out_path=d / "tokenizer.json")
    for split, n, seed in (("train", 1500, 20), ("val", 200, 21)):
        docs = make_docs(n, seed=seed)
        prepare_split(lambda start, docs=docs: iter(docs[start:]), tok, d, split, shard_tokens=10_000)
    (d / "meta.json").write_text(json.dumps({"dataset": "synthetic", "tokenizer": "bpe", "vocab_size": tok.vocab_size,
                                             "eot_id": tok.eot_id}))
    return d


def train_args(data_dir, run_dir, *extra):
    vocab = json.loads((data_dir / "meta.json").read_text())["vocab_size"]
    return ["--data-dir", str(data_dir), "--run-dir", str(run_dir), "--device", "cpu",
            "--override", f"vocab_size={vocab}", "n_layer=2", "n_head=2", "d_model=64", "block_size=32",
            "--batch-tokens", "256", "--micro-batch", "4", "--max-steps", "12", "--warmup-steps", "3",
            "--lr", "3e-3", "--log-interval", "1", "--eval-interval", "6", "--eval-batches", "2",
            "--eval-batch-size", "4", "--sample-tokens", "12", *extra]


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_resume_matches_uninterrupted_run(data_dir, tmp_path, capsys):
    ref, res = tmp_path / "ref", tmp_path / "resumed"
    assert main(train_args(data_dir, ref, "--ckpt-interval-min", "1000")) == 12
    assert main(train_args(data_dir, res, "--halt-at-step", "5")) == 5
    assert [s for s, _, _ in list_checkpoints(res)] == [5]
    assert main(train_args(data_dir, res, "--ckpt-interval-min", "0")) == 12
    out = capsys.readouterr().out
    assert "resumed from ckpt_0000005.pt at step 5" in out
    assert "estimated duration for 0.70B tokens" in out

    ref_rows, res_rows = read_rows(ref / "train.csv"), read_rows(res / "train.csv")
    assert [r["step"] for r in res_rows] == [str(i) for i in range(1, 13)]
    assert [r["loss"] for r in ref_rows] == [r["loss"] for r in res_rows]
    assert [r["grad_norm"] for r in ref_rows] == [r["grad_norm"] for r in res_rows]
    assert [r["lr"] for r in ref_rows] == [r["lr"] for r in res_rows]
    assert float(ref_rows[-1]["loss"]) < float(ref_rows[0]["loss"]) - 0.5
    assert [(r["step"], r["val_loss"]) for r in read_rows(ref / "val.csv")] == \
        [(r["step"], r["val_loss"]) for r in read_rows(res / "val.csv")]
    assert (ref / "samples.txt").read_text() == (res / "samples.txt").read_text()

    ckpts = list_checkpoints(res)
    assert [(s, perm) for s, perm, _ in ckpts] == [(10, True), (11, False), (12, False)]


def test_resume_from_earlier_checkpoint_needs_new_run_dir(data_dir, tmp_path):
    run = tmp_path / "run"
    main(train_args(data_dir, run, "--ckpt-interval-min", "0"))
    decay = next(p for _, perm, p in list_checkpoints(run) if perm)
    with pytest.raises(SystemExit, match="new --run-dir"):
        main(train_args(data_dir, run, "--resume-from", str(decay)))
    longer = tmp_path / "longer"
    assert main(train_args(data_dir, longer, "--resume-from", str(decay), "--max-steps", "16")) == 16
    rows = read_rows(longer / "train.csv")
    assert [r["step"] for r in rows] == [str(i) for i in range(11, 17)]
    lrs = {int(r["step"]): float(r["lr"]) for r in rows}
    assert lrs[11] == lrs[14] == pytest.approx(3e-3)
    assert lrs[15] == pytest.approx(2e-3) and lrs[16] == pytest.approx(1e-3)


def test_keep_every_saves_permanent_weight_snapshots(data_dir, tmp_path):
    from sample import load_model

    run = tmp_path / "run"
    main(train_args(data_dir, run, "--keep-every", "4", "--ckpt-interval-min", "0"))
    snaps = sorted(p.name for p in run.glob("snapshot_*.pt"))
    assert snaps == ["snapshot_0000004.pt", "snapshot_0000008.pt", "snapshot_0000012.pt"]
    assert [(s, perm) for s, perm, _ in list_checkpoints(run)] == [(10, True), (11, False), (12, False)]

    import torch
    snap = torch.load(run / "snapshot_0000012.pt", weights_only=False)
    assert "optimizer" not in snap and snap["step"] == 12
    final = torch.load(run / "ckpt_0000012.pt", weights_only=False)
    assert all(torch.equal(snap["model"][k], final["model"][k]) for k in final["model"])
    model, _, info = load_model(run / "snapshot_0000004.pt")
    assert info["step"] == 4

    with pytest.raises(SystemExit, match="cannot be resumed"):
        main(train_args(data_dir, tmp_path / "other", "--resume-from", str(run / "snapshot_0000008.pt")))
    plain = tmp_path / "plain"
    main(train_args(data_dir, plain))
    assert not list(plain.glob("snapshot_*.pt"))


def test_padded_vocabulary_trains_and_samples_real_tokens(data_dir, tmp_path, capsys):
    vocab = json.loads((data_dir / "meta.json").read_text())["vocab_size"]
    run = tmp_path / "padded"
    args = train_args(data_dir, run, "--max-steps", "6")
    i = args.index("--override") + 1
    args[i] = f"vocab_size={vocab + 12}"
    args.insert(i + 1, f"real_vocab_size={vocab}")
    assert main(args) == 6
    assert f"vocab {vocab + 12} (real {vocab})" in capsys.readouterr().out
    import torch
    from sample import load_model
    model, cfg, _ = load_model(run)
    assert cfg.real_vocab_size == vocab and cfg.padded
    with torch.no_grad():
        model.tok_emb.weight[vocab:] *= 100.0
    out = model.generate(torch.zeros(2, 1, dtype=torch.long), 20, temperature=50.0,
                         generator=torch.Generator().manual_seed(0))
    assert out.max() < vocab
    with pytest.raises(SystemExit, match="model expects"):
        main(train_args(data_dir, tmp_path / "bad", "--override", f"vocab_size={vocab + 12}"))


def test_make_deterministic_forces_the_math_attention_backend(monkeypatch):
    import torch
    from train import make_deterministic

    b = torch.backends.cuda
    names = [n for n in ("flash", "mem_efficient", "cudnn", "math") if hasattr(b, f"{n}_sdp_enabled")]
    before = {n: getattr(b, f"{n}_sdp_enabled")() for n in names}
    algo, warn, bench = (torch.are_deterministic_algorithms_enabled(),
                         torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.cudnn.benchmark)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    try:
        make_deterministic()
        assert {n: getattr(b, f"{n}_sdp_enabled")() for n in names} == {n: n == "math" for n in names}
        assert torch.are_deterministic_algorithms_enabled()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    finally:
        for n, v in before.items():
            getattr(b, f"enable_{n}_sdp")(v)
        torch.use_deterministic_algorithms(algo, warn_only=warn)
        torch.backends.cudnn.benchmark = bench
