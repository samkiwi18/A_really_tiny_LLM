import csv
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hellaswag
import sft
import sft_data
from chat import IGNORE_INDEX, ChatFormat
from data import Tokenizer
from export import export
from model import GPT, add_tokens, get_config
from sft_data import SFTData, epoch_batches
from test_sft_data import prepare, smol  # noqa: F401
from vocab import small_config

CTX = 256


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def make_hellaswag(path: Path, n: int = 6):
    rng = np.random.default_rng(0)
    with path.open("w") as f:
        for i in range(n):
            f.write(json.dumps({"ctx": f"Question {i}: the cat", "label": int(rng.integers(4)),
                                "endings": [f"answer {k} is here." for k in range(4)]}) + "\n")
    return path


@pytest.fixture
def vocab(request, monkeypatch):
    full = getattr(request, "param", "mini") == "full"
    if full:
        monkeypatch.setenv("LLM_OFFLINE_GPT2", "1")
    return full


@pytest.fixture
def sft_env(vocab, smol):
    return build_env(vocab, smol)


def build_env(vocab, smol):
    prepare(smol, "d", block_size=CTX - 1)
    tmp = smol["tmp"]
    torch.manual_seed(0)
    cfg = small_config(vocab, n_layer=1, n_head=2, d_model=32, block_size=CTX)
    model = GPT(cfg)
    pre_data = tmp / "pretrain_data"
    pre_data.mkdir()
    gpt2 = Tokenizer("gpt2")
    (pre_data / "meta.json").write_text(json.dumps({"dataset": "fineweb-edu", "tokenizer": "gpt2",
                                                    "vocab_size": gpt2.vocab_size, "eot_id": gpt2.eot_id}))
    init = tmp / "pretrain" / "ckpt_0000100.pt"
    init.parent.mkdir()
    torch.save({"model": model.state_dict(), "optimizer": {"not": "loaded"}, "step": 100, "tokens": 12345,
                "model_config": cfg.to_dict(), "train_config": {"data_dir": str(pre_data)}}, init)
    return {"data": tmp / "d" / "drive", "init": init, "pre_data": pre_data, "hs": make_hellaswag(tmp / "hs.jsonl"),
            "tmp": tmp, "cfg": cfg, "V": gpt2.vocab_size}


def args(env, run, *extra):
    return ["--init", str(env["init"]), "--data-dir", str(env["data"]), "--run-dir", str(run), "--device", "cpu",
            "--batch-size", "8", "--micro-batch", "4", "--max-steps", "10", "--eval-interval", "5",
            "--eval-batches", "2", "--eval-batch-size", "8", "--log-interval", "1", "--pad-multiple", "16",
            "--lr", "3e-3", "--sample-tokens", "8", "--hellaswag-file", str(env["hs"]), "--ckpt-interval-min",
            "1000", *extra]


def test_loss_does_not_depend_on_micro_batches(sft_env):
    data = SFTData(sft_env["data"], "train")
    torch.manual_seed(1)
    V = sft_env["V"]
    model = add_tokens(GPT(sft_env["cfg"]), V + 4)
    batch = epoch_batches(data.lengths, 8, 0, 0, 4)[0]
    results = []
    for micro, pad in ((8, 1), (3, 1), (1, 16), (5, 16)):
        model.zero_grad(set_to_none=True)
        loss, n, real, positions = sft.backward_batch(model, data, batch, micro, "cpu", nullcontext, pad_multiple=pad)
        results.append((loss.item() / n, [p.grad.clone() for p in model.parameters()]))
    ref_loss = ref_n = 0
    for i in batch:
        ids, target = data.item(int(i))
        x = torch.tensor(ids[:-1].astype(np.int64))[None]
        y = torch.where(torch.from_numpy(target[1:]), torch.tensor(ids[1:].astype(np.int64)), IGNORE_INDEX)[None]
        with torch.no_grad():
            logits, _ = model(x)
        ref_loss += sft.token_loss_sum(logits, y, V + 4).item()
        ref_n += int(target[1:].sum())
    assert n == ref_n
    for loss, grads in results:
        assert loss == pytest.approx(ref_loss / ref_n, rel=1e-5)
        for g, g0 in zip(grads, results[0][1]):
            assert torch.allclose(g, g0, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("vocab", ["mini", pytest.param("full", marks=pytest.mark.slow)], indirect=True)
def test_sft_run(vocab, sft_env, capsys):
    run = sft_env["tmp"] / "run"
    V = sft_env["V"]
    assert V == (50257 if vocab else 512)
    assert sft.main(args(sft_env, run)) == 10
    out = capsys.readouterr().out
    assert "init: ckpt_0000100.pt (pretraining step 100)" in out and "estimated duration for 10 steps" in out
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["model"]["real_vocab_size"] == V + 4 and cfg["warmup_steps"] == 1 and cfg["max_steps"] == 10
    assert cfg["chat"]["tokens"]["user"] == ["<|user|>", V]
    assert [r["step"] for r in rows(run / "val.csv")] == ["0", "5", "10"]
    assert len(rows(run / "train.csv")) == 10
    assert all(0 < float(r["padding"]) < 1 for r in rows(run / "train.csv"))
    final = json.loads((run / "final.json").read_text())
    assert final["val_conversations"] == len(SFTData(sft_env["data"], "val")) and final["val_loss_full"] > 0
    hs = rows(run / "hellaswag.csv")
    assert [(r["step"], r["model"], r["n"]) for r in hs] == [("0", "base", "6"), ("10", "sft", "6")]
    base = GPT(sft_env["cfg"])
    base.load_state_dict(torch.load(sft_env["init"], weights_only=False)["model"])
    tok = Tokenizer("gpt2")
    ref = hellaswag.evaluate(base.eval(), tok, hellaswag.load(sft_env["hs"]))
    assert float(hs[0]["acc_norm"]) == pytest.approx(ref["acc_norm"], abs=1e-5) and final["hellaswag"]["n"] == 6
    assert (run / "samples.txt").read_text().count("USER: What is photosynthesis?") == 3

    ckpt = torch.load(run / "ckpt_0000010.pt", weights_only=False)
    lengths = SFTData(sft_env["data"], "train").lengths
    assert ckpt["train_loader"]["pos"] == 10
    assert ckpt["seen"]["conversations"] == sum(len(b) for b in epoch_batches(lengths, 8, 0, 0, 64)[:10])
    init = torch.load(sft_env["init"], weights_only=False)["model"]["tok_emb.weight"]
    w = ckpt["model"]["tok_emb.weight"]
    assert w.shape == init.shape and not torch.equal(w[V:V + 4], init[V:V + 4])


def test_new_rows_start_at_the_mean(sft_env):
    run = sft_env["tmp"] / "zero"
    sft.main(args(sft_env, run, "--lr", "0", "--max-steps", "1", "--no-hellaswag"))
    w = torch.load(run / "ckpt_0000001.pt", weights_only=False)["model"]["tok_emb.weight"]
    init = torch.load(sft_env["init"], weights_only=False)["model"]["tok_emb.weight"]
    V = sft_env["V"]
    assert torch.equal(w[:V], init[:V]) and torch.equal(w[V + 4:], init[V + 4:])
    assert torch.allclose(w[V:V + 4], init[:V].mean(0).expand(4, -1))


def test_resume_is_exact_and_independent_of_micro_batch(sft_env, capsys):
    ref, res, other = (sft_env["tmp"] / n for n in ("ref", "res", "other"))
    sft.main(args(sft_env, ref, "--no-hellaswag"))
    assert sft.main(args(sft_env, res, "--no-hellaswag", "--halt-at-step", "4", "--local-ckpt-dir",
                         str(sft_env["tmp"] / "ck"))) == 4
    resume = [a for a in args(sft_env, res, "--no-hellaswag") if a not in ("--init", str(sft_env["init"]))]
    assert sft.main(resume) == 10
    assert "resumed from ckpt_0000004.pt at step 4" in capsys.readouterr().out
    keys = ("step", "loss", "lr", "grad_norm", "padding", "tokens")
    assert [[r[k] for k in keys] for r in rows(ref / "train.csv")] == [[r[k] for k in keys] for r in rows(res / "train.csv")]
    assert rows(ref / "val.csv")[-1]["val_loss"] == rows(res / "val.csv")[-1]["val_loss"]
    a = torch.load(ref / "ckpt_0000010.pt", weights_only=False)["model"]
    b = torch.load(res / "ckpt_0000010.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)

    sft.main(args(sft_env, other, "--no-hellaswag", "--halt-at-step", "4"))
    micro = resume[resume.index("--micro-batch") + 1] = "2"
    resume[resume.index(str(res))] = str(other)
    sft.main(resume)
    assert f"micro-batch 4; now: cpu, micro-batch {micro}" in capsys.readouterr().out
    la = [float(r["loss"]) for r in rows(ref / "train.csv")]
    lb = [float(r["loss"]) for r in rows(other / "train.csv")]
    assert lb == pytest.approx(la, rel=1e-4)


def test_hellaswag_unavailable_does_not_block(sft_env, monkeypatch, capsys):
    def fail(dest_dir):
        raise hellaswag.Unavailable("simulated 404")

    monkeypatch.setattr(hellaswag, "download", fail)
    a = args(sft_env, sft_env["tmp"] / "nohs", "--max-steps", "2")
    i = a.index("--hellaswag-file")
    del a[i:i + 2]
    assert sft.main(a) == 2
    assert "warning: HellaSwag is unavailable" in capsys.readouterr().out
    assert "hellaswag" not in json.loads((sft_env["tmp"] / "nohs" / "final.json").read_text())


def test_init_from_an_exported_folder(sft_env):
    folder = export(sft_env["init"], sft_env["pre_data"], sft_env["tmp"] / "export")
    a, b = sft_env["tmp"] / "from_ckpt", sft_env["tmp"] / "from_export"
    sft.main(args(sft_env, a, "--max-steps", "2", "--no-hellaswag"))
    e = args(sft_env, b, "--max-steps", "2", "--no-hellaswag")
    e[e.index(str(sft_env["init"]))] = str(folder)
    sft.main(e)
    assert [r["loss"] for r in rows(a / "train.csv")] == [r["loss"] for r in rows(b / "train.csv")]


def test_init_must_be_a_gpt2_model(sft_env, tmp_path):
    cfg = get_config("tiny", vocab_size=400, n_layer=1, n_head=2, d_model=32, block_size=CTX)
    bad = tmp_path / "ckpt_0000001.pt"
    torch.save({"model": GPT(cfg).state_dict(), "step": 1, "model_config": cfg.to_dict(), "train_config": {}}, bad)
    a = args(sft_env, tmp_path / "run", "--no-hellaswag")
    a[a.index(str(sft_env["init"]))] = str(bad)
    with pytest.raises(SystemExit, match="GPT-2-tokenizer"):
        sft.main(a)


def test_hellaswag_scores_base_and_sft_models_the_same_way(sft_env):
    examples = hellaswag.load(sft_env["hs"])
    model = GPT(sft_env["cfg"]).eval()
    before = hellaswag.evaluate(model, Tokenizer("gpt2"), examples)
    V = sft_env["V"]
    add_tokens(model, V + 4)
    with torch.no_grad():
        model.tok_emb.weight[V:V + 4] *= 1000.0
    chat_tok = Tokenizer.from_data_dir(sft_env["data"])
    assert chat_tok.chat is not None and hellaswag.evaluate(model, chat_tok, examples) == before
