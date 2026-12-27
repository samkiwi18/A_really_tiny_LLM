import contextlib
import io
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export import export
from model import GPT, ModelConfig, sample_next
from sample import (Settings, StreamPrinter, apply_command, best_of_n, compare, generate_from, generate_one,
                    load_model, load_tokenizer, make_generator, read_weights, repl, score_candidate)
from test_train import data_dir, train_args
from train import list_checkpoints, main as train_main


def micro_model(seed=0):
    torch.manual_seed(seed)
    return GPT(ModelConfig(vocab_size=256, block_size=32, n_layer=2, n_head=2, d_model=64)).eval()


def test_generate_stream_matches_generate():
    model = micro_model()
    prompt = torch.zeros(2, 3, dtype=torch.long)
    full = model.generate(prompt, 40, temperature=1.0, top_k=20, generator=torch.Generator().manual_seed(1))
    streamed = torch.cat([prompt] + list(model.generate_stream(prompt, 40, temperature=1.0, top_k=20,
                                                               generator=torch.Generator().manual_seed(1))), dim=1)
    assert torch.equal(full, streamed)


def test_top_p_one_is_a_no_op():
    model = micro_model()
    prompt = torch.zeros(2, 3, dtype=torch.long)
    for top_k in (None, 30):
        a = model.generate(prompt, 40, temperature=0.9, top_k=top_k, generator=torch.Generator().manual_seed(2))
        b = model.generate(prompt, 40, temperature=0.9, top_k=top_k, top_p=1.0,
                           generator=torch.Generator().manual_seed(2))
        assert torch.equal(a, b)


def test_top_p_keeps_the_nucleus():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    logits = probs.log()
    g = torch.Generator().manual_seed(3)
    draws = {int(sample_next(logits, 1.0, None, g, top_p=0.7)) for _ in range(500)}
    assert draws == {0, 1}
    draws = {int(sample_next(logits, 1.0, None, g, top_p=0.9)) for _ in range(500)}
    assert draws == {0, 1, 2}
    assert {int(sample_next(logits, 1.0, None, g, top_p=1e-6)) for _ in range(100)} == {0}


def test_top_p_tiny_equals_greedy():
    model = micro_model()
    prompt = torch.zeros(1, 2, dtype=torch.long)
    greedy = model.generate(prompt, 30, temperature=0.0)
    nucleus = model.generate(prompt, 30, temperature=1.0, top_p=1e-9, generator=torch.Generator().manual_seed(4))
    assert torch.equal(greedy, nucleus)


class ScriptedModel:
    def __init__(self, tokens):
        self.tokens = tokens

    def generate_stream(self, idx, max_new_tokens, **kwargs):
        for t in self.tokens[:max_new_tokens]:
            yield torch.tensor([[t]])


@pytest.fixture(scope="module")
def tok(data_dir):
    from data import Tokenizer
    return Tokenizer.from_data_dir(data_dir)


def test_stop_at_end_of_text(tok):
    body = tok.encode(" The cat saw a dog.")
    after = tok.encode(" Never printed.")
    model = ScriptedModel(body + [tok.eot_id] + after)
    out = io.StringIO()
    ids = generate_one(model, tok, "Once", Settings(max_new_tokens=100), None, "cpu", out=out)
    assert ids == body
    assert out.getvalue() == " The cat saw a dog."
    assert generate_one(ScriptedModel(body), tok, "Once", Settings(max_new_tokens=3), None, "cpu") == body[:3]


def test_stream_printer_holds_back_partial_characters(tok):
    text = " Lily 😀 smiled. Ünïcødé"
    ids = tok.encode(text)
    out = io.StringIO()
    printer = StreamPrinter(tok, out)
    for i in range(1, len(ids) + 1):
        printer.update(ids[:i], final=i == len(ids))
    assert out.getvalue() == text
    assert "\ufffd" not in out.getvalue()


def test_commands():
    s = Settings()
    assert apply_command(":temp 1.2", s) and s.temperature == 1.2
    apply_command(":topk 20", s)
    assert s.top_k == 20
    apply_command(":topk off", s)
    assert s.top_k is None
    apply_command(":topp 0.9", s)
    assert s.top_p == 0.9
    assert "must be" in apply_command(":topp 1.5", s) and s.top_p == 0.9
    apply_command(":topp off", s)
    assert s.top_p is None
    apply_command(":max 42", s)
    assert s.max_new_tokens == 42
    assert apply_command(":seed 7", s) == "reseed" and s.seed == 7
    assert apply_command(":quit", s) == "quit"
    assert "invalid" in apply_command(":temp hot", s)
    assert "unknown" in apply_command(":foo 1", s)
    assert ":topp" in apply_command(":help", s)
    apply_command(":best 4", s)
    assert s.best_of == 4
    apply_command(":best 0", s)
    assert s.best_of == 1
    apply_command(":candidates on", s)
    assert s.show_candidates
    assert "on or off" in apply_command(":candidates maybe", s) and s.show_candidates
    apply_command(":candidates off", s)
    assert not s.show_candidates
    assert ":best" in apply_command(":help", s)


@pytest.fixture(scope="module")
def trained_run(data_dir, tmp_path_factory):
    run = tmp_path_factory.mktemp("run")
    with contextlib.redirect_stdout(io.StringIO()):
        train_main(train_args(data_dir, run, "--ckpt-interval-min", "0"))
    return run


def generate_tokens(source, data_dir, seed=11, **kw):
    model, cfg, info = load_model(source, "cpu")
    tok = load_tokenizer(data_dir, info)
    s = Settings(max_new_tokens=40, temperature=1.0, top_k=50, **kw)
    return generate_one(model, tok, "Once upon a time", s, make_generator("cpu", seed), "cpu"), info


def test_load_latest_regular_and_decay_checkpoint(trained_run, data_dir):
    _, info = generate_tokens(trained_run, data_dir)
    assert info["name"] == "ckpt_0000012.pt" and info["step"] == 12
    decay = next(p for _, perm, p in list_checkpoints(trained_run) if perm)
    _, info = generate_tokens(decay, data_dir)
    assert info["step"] == 10


def test_export_gives_the_same_tokens(trained_run, data_dir, tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        out = export(trained_run, data_dir, tmp_path / "export")
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "meta.json", "model.safetensors", "tokenizer.json"]
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["step"] == 12 and cfg["model"]["d_model"] == 64
    from safetensors.torch import load_file
    assert "lm_head.weight" not in load_file(out / "model.safetensors")

    from_ckpt, _ = generate_tokens(trained_run, data_dir)
    from_export, info = generate_tokens(out, None)
    assert info["kind"] == "export" and info["step"] == 12
    assert from_ckpt == from_export and len(from_ckpt) > 0
    ckpt_state, _, _ = read_weights(trained_run)
    model, _, _ = load_model(out)
    for k, v in model.state_dict().items():
        assert torch.equal(v, ckpt_state[k]), k
    assert model.lm_head.weight is model.tok_emb.weight


def test_repl_and_compare(trained_run, data_dir):
    model, _, info = load_model(trained_run)
    tok = load_tokenizer(data_dir, info)
    lines = iter([":max 5", ":seed 3", "Once upon a time", ":n 2", "The dog", ":quit"])
    out = io.StringIO()
    repl(model, tok, Settings(), "cpu", None, read=lambda _: next(lines), out=out)
    text = out.getvalue()
    assert "max_new_tokens=5" in text and "seed=3" in text
    assert text.count("Once upon a time") == 1 and "--- sample 2/2 ---" in text

    ckpts = [p for _, _, p in list_checkpoints(trained_run)]
    out = io.StringIO()
    results = compare(list(reversed(ckpts)), data_dir, "Once upon a time", Settings(max_new_tokens=10, seed=5),
                      "cpu", None, out=out)
    assert [info["step"] for info, _ in results] == [10, 11, 12]
    assert out.getvalue().index("step 10") < out.getvalue().index("step 12")
    again = compare(ckpts[-1:], data_dir, "Once upon a time", Settings(max_new_tokens=10, seed=5), "cpu", None,
                    out=io.StringIO())
    assert again[0][1] == results[-1][1]


def test_package_and_load_pretrained(trained_run, data_dir, tmp_path):
    import zipfile
    import pretrained
    from package_release import package

    with contextlib.redirect_stdout(io.StringIO()):
        folder = export(trained_run, data_dir, tmp_path / "export")
    (folder / "tokenizer_meta.json").write_text("{}")
    zip_a, sha_a = package(folder, tmp_path / "a" / "tinystories-30m-v1.0.zip")
    zip_b, sha_b = package(folder, tmp_path / "b" / "tinystories-30m-v1.0.zip")
    assert sha_a == sha_b and len(sha_a) == 64
    zipfile.ZipFile(zip_a).extractall(tmp_path / "unpacked")
    unpacked = tmp_path / "unpacked" / "tinystories-30m-v1.0"
    assert sorted(p.name for p in unpacked.iterdir()) == sorted(
        ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_meta.json", "meta.json"])

    lm = pretrained.load_model(unpacked, device="cpu")
    text = lm.generate("Once upon a time", max_new_tokens=20, seed=5)
    model, _, info = load_model(trained_run, "cpu")
    tok = load_tokenizer(data_dir, info)
    ids = generate_one(model, tok, "Once upon a time", Settings(20, 0.8, 50, None, 1, 5), make_generator("cpu", 5), "cpu")
    assert text == "Once upon a time" + tok.decode(ids)
    assert lm("Once upon a time", max_new_tokens=20, seed=5) == text


def reference_mean_logprob(model, prefix, targets):
    logits, _ = model(torch.tensor([(prefix + targets)[:-1]]))
    logp = torch.log_softmax(logits[0, len(prefix) - 1:].float(), dim=-1)
    return logp[torch.arange(len(targets)), torch.tensor(targets)].mean().item()


def test_score_is_the_mean_log_probability():
    model = micro_model(3)
    prefix, new, end = [5, 9, 2], [7, 7, 30, 1], 0
    assert score_candidate(model, prefix, new, end, "cpu") == pytest.approx(
        reference_mean_logprob(model, prefix, new + [end]), abs=1e-5)
    assert score_candidate(model, prefix, new, None, "cpu") == pytest.approx(
        reference_mean_logprob(model, prefix, new), abs=1e-5)
    assert score_candidate(model, prefix, [], None, "cpu") == float("-inf")
    long_prefix = list(range(40))
    score = score_candidate(model, long_prefix, [3, 4], None, "cpu")
    window = (long_prefix + [3, 4])[-33:]
    assert score == pytest.approx(reference_mean_logprob(model, window[:-2], [3, 4]), abs=1e-5)


def test_best_of_one_is_unchanged(tok):
    model = micro_model(4)
    prefix = [tok.eot_id] + tok.encode("Once")
    stop = {tok.eot_id}
    a = generate_from(model, tok, prefix, Settings(max_new_tokens=20, top_k=None, seed=6), make_generator("cpu", 6),
                      "cpu", stop=stop)
    b = generate_from(model, tok, prefix, Settings(max_new_tokens=20, top_k=None, seed=6, best_of=1),
                      make_generator("cpu", 6), "cpu", stop=stop)
    assert a == b


def test_best_of_n_picks_the_highest_score_and_is_reproducible(tok):
    model = micro_model(5)
    prefix = [tok.eot_id] + tok.encode("Once")
    s = Settings(max_new_tokens=15, temperature=1.2, top_k=None, seed=8, best_of=5)
    found = []
    chosen = best_of_n(model, tok, prefix, s, make_generator("cpu", 8), "cpu", candidates=found)
    assert len(found) == 5 and len({tuple(c[0]) for c in found}) > 1
    scores = [c[2] for c in found]
    assert chosen == found[scores.index(max(scores))][0]
    for new, end, score in found:
        assert score == pytest.approx(score_candidate(model, prefix, new, end, "cpu"), abs=1e-6)
    again = generate_from(model, tok, prefix, s, make_generator("cpu", 8), "cpu")
    assert again == chosen


def test_best_of_n_ties_go_to_the_first(tok, monkeypatch):
    import sample
    model = micro_model(6)
    prefix = [tok.eot_id]
    monkeypatch.setattr(sample, "score_candidate", lambda *a, **k: -1.0)
    found = []
    chosen = best_of_n(model, tok, prefix, Settings(max_new_tokens=8, temperature=1.5, top_k=None, best_of=3),
                       make_generator("cpu", 9), "cpu", candidates=found)
    assert chosen == found[0][0]


def test_best_of_n_output(tok):
    model = micro_model(7)
    prefix = [tok.eot_id] + tok.encode("Once")
    s = Settings(max_new_tokens=10, top_k=None, best_of=3)
    out = io.StringIO()
    chosen = best_of_n(model, tok, prefix, s, make_generator("cpu", 2), "cpu", out=out)
    assert out.getvalue() == tok.decode(chosen)
    s.show_candidates = True
    out = io.StringIO()
    chosen = best_of_n(model, tok, prefix, s, make_generator("cpu", 2), "cpu", out=out)
    text = out.getvalue()
    assert text.count("[candidate ") == 3 and text.count("(chosen)") == 1
    assert text.endswith("[chosen]\n" + tok.decode(chosen))
