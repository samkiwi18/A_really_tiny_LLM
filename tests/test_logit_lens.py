import io
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from logit_lens import lens_logprobs, lens_table, plot_lens, residual_states
from model import GPT, ModelConfig, mask_padded_vocab
from sample import Settings, apply_command, make_generator, run_prompt
from test_train import data_dir


def micro_model(seed=0, **kw):
    torch.manual_seed(seed)
    return GPT(ModelConfig(vocab_size=256, block_size=32, n_layer=3, n_head=2, d_model=64, **kw)).eval()


@pytest.fixture(scope="module")
def tok(data_dir):
    from data import Tokenizer
    return Tokenizer.from_data_dir(data_dir)


def test_last_layer_is_the_model_output():
    model = micro_model(real_vocab_size=250)
    ids = [3, 17, 200, 5, 9, 41]
    states = residual_states(model, torch.tensor([ids]))
    assert len(states) == model.cfg.n_layer + 1
    logits, _ = model(torch.tensor([ids]))
    assert torch.allclose(model.lm_head(model.norm_f(states[-1])), logits, atol=1e-5)
    positions = [1, 3, 5]
    lens = lens_logprobs(model, ids, positions)
    assert lens.shape == (model.cfg.n_layer + 1, len(positions), model.cfg.vocab_size)
    ref = torch.log_softmax(mask_padded_vocab(logits[0, positions], 250), dim=-1)
    assert torch.allclose(lens[-1], ref, atol=1e-5)
    assert torch.isinf(lens[:, :, 250:]).all()


def test_table_marks_greedy_tokens(tok):
    model = micro_model(1)
    prefix = [tok.eot_id] + tok.encode("Once")
    ids = model.generate(torch.tensor([prefix]), 6, temperature=0.0)[0, len(prefix):].tolist()
    table = lens_table(model, tok, prefix, ids, max_tokens=4)
    lines = table.splitlines()
    assert len(lines) == 2 + model.cfg.n_layer + 1 + 1
    assert lines[2].startswith("emb") and lines[-2].startswith(str(model.cfg.n_layer))
    assert lines[-2].count("*") == 4
    assert "for 4/4 tokens" in lines[-1]
    assert lens_table(model, tok, prefix, []) == "logit lens: no generated tokens"


def test_long_context_is_truncated(tok):
    model = micro_model(2)
    prefix = list(range(1, 40))
    table = lens_table(model, tok, prefix, [4, 5, 6], max_tokens=3)
    assert "first 3 reply tokens" in table and len(table.splitlines()) == model.cfg.n_layer + 4


def test_plot(tok, tmp_path):
    model = micro_model(3)
    path = plot_lens(model, tok, [tok.eot_id], [5, 6, 7], tmp_path / "lens.png")
    assert path.exists() and path.stat().st_size > 0


def test_lens_command_and_prompt_output(tok):
    s = Settings(max_new_tokens=5, temperature=0.0, top_k=None)
    assert apply_command(":lens on", s) and s.lens == 8
    apply_command(":lens 3", s)
    assert s.lens == 3
    assert "on, off" in apply_command(":lens maybe", s) and s.lens == 3
    out = io.StringIO()
    run_prompt(micro_model(4), tok, "Once", s, make_generator("cpu", 0), "cpu", None, out=out)
    assert "logit lens: top-1 prediction of each layer for the first 3" in out.getvalue()
    apply_command(":lens off", s)
    assert s.lens == 0
    out = io.StringIO()
    run_prompt(micro_model(4), tok, "Once", s, make_generator("cpu", 0), "cpu", None, out=out)
    assert "logit lens" not in out.getvalue()
