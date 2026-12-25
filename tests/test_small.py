import csv
import json
import math
import socket
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fineweb
import hellaswag
from data import Tokenizer, write_json
from model import GPT, get_config
from test_fineweb import docs, hub, parquet_files  # noqa: F401
from train import list_checkpoints, main
from vocab import MINI_OVERRIDE, small_config

SEQ = 32


def test_network_is_blocked_in_tests():
    with pytest.raises(RuntimeError, match="must not use the network"):
        socket.create_connection(("127.0.0.1", 9), timeout=1)


def make_hellaswag(path: Path, n: int = 10):
    rng = np.random.default_rng(0)
    words = ["the cat", "a dog", "the river", "a quiet town", "the old man", "a small bird"]
    with path.open("w") as f:
        for i in range(n):
            endings = [f"{words[(i + k) % len(words)]} walked home." for k in range(4)]
            f.write(json.dumps({"ctx": f"Story {i}: {words[i % len(words)]} saw", "endings": endings,
                                "label": int(rng.integers(4))}) + "\n")
    return path


@pytest.fixture
def vocab(request, monkeypatch):
    full = getattr(request, "param", "mini") == "full"
    if full:
        monkeypatch.setenv("LLM_OFFLINE_GPT2", "1")
    return full


@pytest.fixture
def fw(vocab, hub, tmp_path):
    drive, local = tmp_path / "drive", tmp_path / "local"
    gpt2 = Tokenizer("gpt2")
    write_json(drive.mkdir(parents=True) or drive / "meta.json", {"dataset": "fineweb-edu", "tokenizer": "gpt2",
                                                               "vocab_size": gpt2.vocab_size, "eot_id": gpt2.eot_id})
    write_json(drive / "census.json", fineweb.census())
    fineweb.prepare(local, drive, "val", shard_tokens=4_000, workers=2, log_every=0)
    return {"drive": drive, "local": local, "hs": make_hellaswag(tmp_path / "hs.jsonl"), "tmp": tmp_path,
            "override": [] if vocab else MINI_OVERRIDE, "V": gpt2.vocab_size}


def prepare_train(fw):
    fineweb.prepare(fw["local"], fw["drive"], "train", shard_tokens=4_000, workers=2, log_every=0)


def small_args(fw, run, *extra):
    return ["--model", "small", "--data-dir", str(fw["drive"]), "--stage-dir", str(fw["local"]),
            "--run-dir", str(run), "--device", "cpu",
            "--override", "n_layer=2", "n_head=2", "d_model=64", f"block_size={SEQ}", *fw["override"],
            "--batch-tokens", str(8 * SEQ), "--micro-batch", "4", "--max-steps", "12", "--warmup-steps", "3",
            "--lr", "3e-3", "--log-interval", "1", "--eval-interval", "6", "--eval-batches", "1",
            "--eval-batch-size", "64", "--sample-tokens", "8", "--samples", "1",
            "--hellaswag-every", "4", "--hellaswag-subset", "5", "--hellaswag-file", str(fw["hs"]),
            "--keep-every", "4", *extra]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_census_and_available_sequences(fw, docs):
    census = json.loads((fw["drive"] / "census.json").read_text())
    assert census["val"]["docs"] == 120 and census["train"]["docs"] == len(docs) - 120
    val = json.loads((fw["local"] / "val_state.json").read_text())
    assert census["val"]["tokens"] == val["tokens"]
    estimate, source = fineweb.available_sequences(fw["local"], fw["drive"], SEQ, shard_tokens=4_000)
    assert source.startswith("census")
    prepare_train(fw)
    exact, source = fineweb.available_sequences(fw["local"], fw["drive"], SEQ)
    assert source == "prepared shards"
    train = json.loads((fw["drive"] / "train_state.json").read_text())
    assert census["train"]["tokens"] == train["tokens"]
    assert exact == sum((r["tokens"] - 1) // SEQ for r in train["shards"])
    assert 0.99 * exact < estimate <= exact


@pytest.mark.parametrize("vocab", ["mini", pytest.param("full", marks=pytest.mark.slow)], indirect=True)
def test_small_run_resumes_exactly_with_background_copies(vocab, fw, capsys):
    prepare_train(fw)
    ref, res = fw["tmp"] / "ref", fw["tmp"] / "res"
    assert main(small_args(fw, ref, "--ckpt-interval-min", "1000")) == 12
    assert main(small_args(fw, res, "--halt-at-step", "5", "--local-ckpt-dir", str(fw["tmp"] / "ck"))) == 5
    assert [s for s, _, _ in list_checkpoints(res)] == [5]
    assert not list((fw["tmp"] / "ck").iterdir())
    assert main(small_args(fw, res, "--ckpt-interval-min", "0", "--local-ckpt-dir", str(fw["tmp"] / "ck"))) == 12
    out = capsys.readouterr().out
    assert "resumed from ckpt_0000005.pt at step 5" in out
    assert "copying to Drive in the background" in out and "Drive trash" not in out.split("resumed")[0]
    assert "reminder:" in out and "trash" in out

    for name, keys in (("train.csv", ["loss", "grad_norm", "lr"]), ("val.csv", ["val_loss", "bpc"]),
                       ("hellaswag.csv", ["n", "acc", "acc_norm"])):
        a, b = rows(ref / name), rows(res / name)
        assert [[r["step"]] + [r[k] for k in keys] for r in a] == [[r["step"]] + [r[k] for k in keys] for r in b]
    assert [r["n"] for r in rows(ref / "hellaswag.csv")] == ["5", "5", "10"]
    assert (ref / "samples.txt").read_text() == (res / "samples.txt").read_text()
    assert (ref / "samples.txt").read_text().count("In 1492,") == 2

    assert [(s, perm) for s, perm, _ in list_checkpoints(res)] == [(10, True), (12, False)]
    assert sorted(p.name for p in res.glob("snapshot_*.pt")) == [f"snapshot_{s:07d}.pt" for s in (4, 8, 12)]
    assert not list((fw["tmp"] / "ck").iterdir())
    snap = torch.load(res / "snapshot_0000012.pt", weights_only=False)
    assert snap["model"]["tok_emb.weight"].dtype == torch.bfloat16
    assert snap["model"]["lm_head.weight"] is snap["model"]["tok_emb.weight"]
    final = torch.load(res / "ckpt_0000012.pt", weights_only=False)
    assert final["max_steps"] == 12 and final["train_config"]["model"] == "small"
    assert torch.equal(snap["model"]["tok_emb.weight"], final["model"]["tok_emb.weight"].to(torch.bfloat16))

    import shutil
    from sample import load_model, load_tokenizer
    shutil.rmtree(fw["local"])
    model, cfg, info = load_model(res / "snapshot_0000008.pt")
    assert info["data_dir"] == str(fw["drive"]) and load_tokenizer(None, info).kind == "gpt2"
    assert cfg.real_vocab_size == fw["V"] == (50257 if vocab else 512) and info["step"] == 8

    import contextlib, io, zipfile
    import pretrained
    from export import export
    from package_release import package
    from sample import Settings, generate_one, make_generator
    with contextlib.redirect_stdout(io.StringIO()):
        folder = export(res, None, fw["tmp"] / "export")
    zip_a, sha_a = package(folder, fw["tmp"] / "a" / "fineweb-edu-124m-v2.0.zip")
    zip_b, sha_b = package(folder, fw["tmp"] / "b" / "fineweb-edu-124m-v2.0.zip")
    assert sha_a == sha_b
    zipfile.ZipFile(zip_a).extractall(fw["tmp"] / "unpacked")
    unpacked = fw["tmp"] / "unpacked" / "fineweb-edu-124m-v2.0"
    assert sorted(p.name for p in unpacked.iterdir()) == ["config.json", "meta.json", "model.safetensors"]
    lm = pretrained.load_model(unpacked, device="cpu")
    assert lm.tokenizer.kind == "gpt2" and lm.model.cfg.padded
    model, _, info = load_model(res, "cpu")
    tok = load_tokenizer(None, info)
    ids = generate_one(model, tok, "In 1492,", Settings(12, 0.8, 50, None, 1, 3), make_generator("cpu", 3), "cpu")
    assert lm.generate("In 1492,", max_new_tokens=12, seed=3) == "In 1492," + tok.decode(ids)

    summary = json.loads((res / "final.json").read_text())
    cpt = summary["chars_per_token"]
    assert summary["bpc_full"] == pytest.approx(summary["val_loss_full"] / math.log(2) / cpt)
    assert summary["hellaswag"]["n"] == 10
    bpc = [float(r["bpc"]) for r in rows(res / "val.csv")]
    losses = [float(r["val_loss"]) for r in rows(res / "val.csv")]
    assert bpc == pytest.approx([l / math.log(2) / cpt for l in losses], rel=1e-4)
    config = json.loads((res / "config.json").read_text())
    assert config["train"]["lr"] == 3e-3 and config["train"]["keep_last"] == 1


def test_resume_uses_stored_settings_and_another_micro_batch(fw, capsys):
    prepare_train(fw)
    ref, run = fw["tmp"] / "ref", fw["tmp"] / "run"
    main(small_args(fw, ref, "--ckpt-interval-min", "1000"))
    main(small_args(fw, run, "--halt-at-step", "6"))
    args = ["--data-dir", str(fw["drive"]), "--stage-dir", str(fw["local"]), "--run-dir", str(run),
            "--device", "cpu", "--micro-batch", "2", "--log-interval", "1", "--eval-interval", "6",
            "--eval-batches", "1", "--eval-batch-size", "64", "--sample-tokens", "8", "--samples", "1",
            "--hellaswag-file", str(fw["hs"]), "--hellaswag-subset", "5", "--ckpt-interval-min", "1000"]
    assert main(args) == 12
    out = capsys.readouterr().out
    assert "micro-batch 4; now: cpu, micro-batch 2" in out
    a, b = rows(ref / "train.csv"), rows(run / "train.csv")
    assert [r["lr"] for r in a] == [r["lr"] for r in b]
    assert np.allclose([float(r["loss"]) for r in a], [float(r["loss"]) for r in b], rtol=1e-4)


def test_max_steps_follow_the_available_data(fw, capsys):
    prepare_train(fw)
    run = fw["tmp"] / "capped"
    args = small_args(fw, run, "--ckpt-interval-min", "1000", "--hellaswag-every", "0", "--keep-every", "0")
    i = args.index("--max-steps")
    del args[i:i + 2]
    args += ["--max-tokens", "1e9", "--eval-interval", "1000", "--halt-at-step", "2"]
    seqs, _ = fineweb.available_sequences(fw["local"], fw["drive"], SEQ)
    steps = seqs // 8
    assert main(args) == 2
    assert f"max_steps lowered from {int(1e9 // (8 * SEQ)):,} to {steps:,}" in capsys.readouterr().out
    config = json.loads((run / "config.json").read_text())
    assert config["max_steps"] == steps and config["decay_start"] == steps - round(0.2 * steps)
    assert torch.load(run / "ckpt_0000002.pt", weights_only=False)["max_steps"] == steps


def test_training_starts_while_shards_are_prepared(fw, capsys, monkeypatch):
    sleep = fineweb.time.sleep
    monkeypatch.setattr(fineweb.time, "sleep", lambda s: sleep(min(s, 0.2)))
    ref = fw["tmp"] / "ref"
    gate = threading.Event()
    worker = threading.Thread(target=lambda: (gate.wait(), prepare_train(fw)))
    worker.start()
    run = fw["tmp"] / "early"
    fast = ("--ckpt-interval-min", "1000", "--hellaswag-every", "0", "--keep-every", "0", "--max-steps", "6",
            "--eval-interval", "1000")
    gate.set()
    assert main(small_args(fw, run, *fast)) == 6
    worker.join()
    assert "census estimate" in capsys.readouterr().out
    main(small_args(fw, ref, *fast))
    assert [r["loss"] for r in rows(ref / "train.csv")] == [r["loss"] for r in rows(run / "train.csv")]


def test_hellaswag_scoring(tmp_path):
    torch.manual_seed(0)
    cfg = small_config(n_layer=1, n_head=2, d_model=32, block_size=48)
    model = GPT(cfg).eval()
    tok = Tokenizer("gpt2")
    examples = hellaswag.load(make_hellaswag(tmp_path / "hs.jsonl", 6))
    r = hellaswag.evaluate(model, tok, examples, batch_examples=4)

    correct = correct_norm = 0
    for ex in examples:
        totals, means = [], []
        for ids, n_end in hellaswag.render(tok, ex, cfg.block_size):
            x = torch.tensor([ids])
            logits, _ = model(x)
            logp = torch.log_softmax(logits[0, :-1, :cfg.real_vocab_size].float(), -1)
            lp = logp[torch.arange(len(ids) - 1), x[0, 1:]][-n_end:]
            totals.append(lp.sum().item())
            means.append(lp.mean().item())
        correct += int(np.argmax(totals) == ex["label"])
        correct_norm += int(np.argmax(means) == ex["label"])
    assert r == {"n": 6, "acc": correct / 6, "acc_norm": correct_norm / 6}

    with torch.no_grad():
        model.tok_emb.weight[cfg.real_vocab_size:] *= 1000.0
    assert hellaswag.evaluate(model, tok, examples, batch_examples=3) == r
    long = {"ctx": "word " * 200, "endings": ["a b c"] * 4, "label": 0}
    assert all(len(ids) == cfg.block_size for ids, _ in hellaswag.render(tok, long, cfg.block_size))
    assert hellaswag.fixed_subset(10_042, 1000) == hellaswag.fixed_subset(10_042, 1000)
    assert len(set(hellaswag.fixed_subset(10_042, 1000))) == 1000
    assert hellaswag.fixed_subset(5, 10) == list(range(5))


def hub_parquet(path: Path, n: int) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(1)
    pq.write_table(pa.table({
        "ind": list(range(n)), "activity_label": ["Cooking"] * n, "ctx_a": ["a"] * n, "ctx_b": ["b"] * n,
        "ctx": [f"Context {i} begins and" for i in range(n)],
        "endings": [[f"ending {k} of {i}." for k in range(4)] for i in range(n)],
        "source_id": ["x"] * n, "split": ["val"] * n, "split_type": ["indomain"] * n,
        "label": [str(int(v)) for v in rng.integers(4, size=n)]}), path)
    return path


def failing_downloads(monkeypatch, hub_status=404):
    import urllib.error
    import urllib.request

    import huggingface_hub
    calls = {"github": 0, "hub": []}

    def urlopen(url, timeout=None):
        calls["github"] += 1
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None, **kw):
        calls["hub"].append(revision)
        raise urllib.error.HTTPError(filename, hub_status, "Not Found", {}, None)

    def no_sleep(s):
        raise AssertionError("a client error must not be retried")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(hellaswag.time, "sleep", no_sleep)
    return calls


def test_hellaswag_404_falls_back_to_the_hub(tmp_path, monkeypatch):
    import huggingface_hub
    calls = failing_downloads(monkeypatch)
    files = {"main": hub_parquet(tmp_path / "short.parquet", 10),
             "refs/convert/parquet": hub_parquet(tmp_path / "full.parquet", hellaswag.N_VAL)}

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None, **kw):
        assert repo_id == "Rowan/hellaswag" and repo_type == "dataset"
        calls["hub"].append(revision)
        return str(files[revision])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    path = hellaswag.download(tmp_path / "data")
    assert calls == {"github": 1, "hub": ["main", "refs/convert/parquet"]}
    examples = hellaswag.load(path)
    assert len(examples) == hellaswag.N_VAL
    assert set(examples[0]) == {"ctx", "endings", "label"} and examples[0]["ctx"] == "Context 0 begins and"
    assert all(isinstance(ex["label"], int) and 0 <= ex["label"] < 4 and len(ex["endings"]) == 4 for ex in examples)
    assert hellaswag.download(tmp_path / "data") == path and calls["github"] == 1


def test_training_continues_without_hellaswag_and_posthoc_rebuilds_it(fw, monkeypatch, capsys):
    prepare_train(fw)
    calls = failing_downloads(monkeypatch)
    run, ref = fw["tmp"] / "run", fw["tmp"] / "ref"
    args = small_args(fw, run, "--ckpt-interval-min", "1000", "--max-steps", "8")
    i = args.index("--hellaswag-file")
    del args[i:i + 2]
    assert main(args) == 8
    out = capsys.readouterr().out
    assert "warning: HellaSwag is unavailable" in out and "python hellaswag.py --run-dir" in out
    assert calls == {"github": 1, "hub": ["main", "refs/convert/parquet"]}
    assert not (run / "hellaswag.csv").exists()
    assert "hellaswag" not in json.loads((run / "final.json").read_text())
    assert not (fw["drive"] / hellaswag.FILE).exists()

    hellaswag.main(["--run-dir", str(run), "--file", str(fw["hs"]), "--subset", "5", "--device", "cpu"])
    post = rows(run / "hellaswag_posthoc.csv")
    assert [(r["step"], r["n"], r["source"]) for r in post] == [
        ("4", "5", "snapshot_0000004.pt"), ("8", "5", "snapshot_0000008.pt"), ("8", "10", "ckpt_0000008.pt")]
    hellaswag.main(["--run-dir", str(run), "--file", str(fw["hs"]), "--subset", "5", "--device", "cpu"])
    assert len(rows(run / "hellaswag_posthoc.csv")) == 3

    assert main(small_args(fw, ref, "--ckpt-interval-min", "1000", "--max-steps", "8")) == 8
    full = [r for r in rows(ref / "hellaswag.csv") if r["n"] == "10"]
    assert [(r["acc"], r["acc_norm"]) for r in full] == [(post[2]["acc"], post[2]["acc_norm"])]
    assert json.loads((run / "final.json").read_text())["hellaswag"] == pytest.approx(
        json.loads((ref / "final.json").read_text())["hellaswag"])
