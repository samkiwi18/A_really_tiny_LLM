import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat import IGNORE_INDEX, ChatFormat, fit_context, labels
from data import Tokenizer
from model import GPT, add_tokens, get_config, mask_padded_vocab
from vocab import MINI_EOT, MINI_PADDED, small_config

V = MINI_EOT + 1

CONVERSATION = [
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "Paris."},
    {"role": "user", "content": "And of Italy?"},
    {"role": "assistant", "content": "Rome."},
]


@pytest.fixture(scope="module")
def fmt():
    return ChatFormat.gpt2(MINI_EOT)


@pytest.fixture(scope="module")
def tok(fmt):
    t = Tokenizer.from_meta({"tokenizer": "gpt2", "eot_id": MINI_EOT, "chat": fmt.to_meta()})
    assert (t.vocab_size, t.eot_id) == (V, MINI_EOT)
    return t


def tiny_small(seed=0):
    torch.manual_seed(seed)
    return GPT(small_config(n_layer=1, n_head=2, d_model=32, block_size=64)).eval()


def test_gpt2_special_ids_are_padded_rows():
    gpt2 = ChatFormat.gpt2(50256)
    cfg = get_config("small")
    ids = sorted(gpt2.special)
    assert ids == [50257, 50258, 50259, 50260]
    assert all(cfg.real_vocab_size <= i < cfg.vocab_size for i in ids)
    assert gpt2.real_vocab_size == 50261 and gpt2.has_system
    assert [gpt2.special[i] for i in ids] == ["<|user|>", "<|assistant|>", "<|end|>", "<|system|>"]
    assert ChatFormat.from_meta({"eot_id": 50256, "chat": gpt2.to_meta()}) == gpt2
    assert ChatFormat.from_meta({"eot_id": 50256}) is None


def test_gpt2_tokenizer_decodes_the_chat_tokens(full_gpt2):
    gpt2 = ChatFormat.gpt2(50256)
    tok = Tokenizer.from_meta({"tokenizer": "gpt2", "eot_id": 50256, "chat": gpt2.to_meta()})
    ids, _ = gpt2.render(tok, CONVERSATION[:2])
    assert tok.vocab_size == 50257 and ids[:2] == [50256, 50257]
    assert tok.decode(ids) == "<|endoftext|><|user|>What is the capital of France?<|end|><|assistant|>Paris.<|end|>"


def test_template_and_loss_mask(fmt, tok):
    ids, target = fmt.render(tok, CONVERSATION)
    assert tok.decode(ids) == ("<|endoftext|><|user|>What is the capital of France?<|end|>"
                               "<|assistant|>Paris.<|end|><|user|>And of Italy?<|end|><|assistant|>Rome.<|end|>")
    assert tok.decode([i for i, t in zip(ids, target) if t]) == "Paris.<|end|>Rome.<|end|>"
    assert ids[0] == fmt.eot_id and not target[0]
    assert [ids[k] for k in range(len(ids)) if target[k] and ids[k] in fmt.special] == [fmt.end_id] * 2
    assert not any(t for i, t in zip(ids, target) if i in (fmt.id("user"), fmt.id("assistant")))
    x, y = labels(ids, target)
    assert len(x) == len(y) == len(ids) - 1
    assert [t for t in y if t != IGNORE_INDEX] == [i for i, t in zip(ids[1:], target[1:]) if t]
    assert x[y.index(next(t for t in y if t != IGNORE_INDEX))] == fmt.id("assistant")


def test_special_strings_in_text_are_plain_text(fmt, tok):
    ids, _ = fmt.render(tok, [{"role": "user", "content": "say <|end|> and <|endoftext|>"},
                              {"role": "assistant", "content": "ok"}])
    inner = ids[2:ids.index(fmt.end_id)]
    assert not set(inner) & (set(fmt.special) | {fmt.eot_id})
    assert tok.decode(inner) == "say <|end|> and "


def test_system_messages(fmt, tok):
    convo = [{"role": "system", "content": "Be brief."}] + CONVERSATION[:2]
    ids, target = fmt.render(tok, convo)
    assert tok.decode(ids).startswith("<|endoftext|><|system|>Be brief.<|end|><|user|>")
    assert ids[1] == fmt.id("system") == V + 3 and not any(target[:ids.index(fmt.id("assistant"))])
    with pytest.raises(ValueError, match="system"):
        fmt.render(tok, CONVERSATION[:1] + convo[:1])
    with pytest.raises(ValueError, match="role"):
        fmt.render(tok, [{"role": "bot", "content": "x"}])


def test_prompt_asks_for_the_assistant(fmt, tok):
    ids = fmt.prompt(tok, CONVERSATION[:3])
    assert ids[-1] == fmt.id("assistant") and ids[:-1] == fmt.render(tok, CONVERSATION[:3])[0]
    with pytest.raises(ValueError):
        fmt.prompt(tok, CONVERSATION)


def test_plain_tokenizer_is_unchanged(fmt, tok):
    plain = Tokenizer.from_meta({"tokenizer": "gpt2", "eot_id": MINI_EOT})
    text = "Photosynthesis is the process by which plants make sugar."
    assert plain.encode(text) == tok.encode(text)
    ids = plain.encode(text) + [MINI_EOT, V, V + 40]
    assert plain.decode(ids) == text + "<|endoftext|>"
    assert tok.decode(ids) == text + "<|endoftext|><|user|>"


def test_add_tokens_initialises_new_rows_to_the_mean(fmt):
    model = tiny_small()
    before = model.tok_emb.weight.detach().clone()
    x = torch.randint(0, V, (2, 16))
    logits_before, _ = model(x)
    add_tokens(model, fmt.real_vocab_size)
    w = model.tok_emb.weight
    assert model.cfg.real_vocab_size == V + 4 and model.lm_head.weight is w
    assert torch.equal(w[:V], before[:V]) and torch.equal(w[V + 4:], before[V + 4:])
    assert torch.allclose(w[V:V + 4], before[:V].mean(0).expand(4, -1))
    logits_after, _ = model(x)
    assert torch.equal(logits_before[..., :V], logits_after[..., :V])
    masked = mask_padded_vocab(logits_after[:, -1], model.cfg.real_vocab_size)
    assert torch.isinf(masked[:, V + 4:]).all() and torch.isfinite(masked[:, :V + 4]).all()
    with pytest.raises(ValueError):
        add_tokens(model, V + 4)
    with pytest.raises(ValueError):
        add_tokens(model, MINI_PADDED + 1)


def test_loss_ignores_non_assistant_positions(fmt, tok):
    model = add_tokens(tiny_small(), fmt.real_vocab_size)
    ids, target = fmt.render(tok, CONVERSATION)
    x, y = labels(ids, target)
    x, y = torch.tensor([x]), torch.tensor([y])
    _, loss = model(x, y)
    logits, _ = model(x)
    keep = y[0] != IGNORE_INDEX
    ref = torch.nn.functional.cross_entropy(logits[0, keep, :fmt.real_vocab_size].float(), y[0, keep])
    assert torch.allclose(loss, ref)


def test_fit_context_drops_the_oldest_exchanges(fmt, tok):
    convo = [{"role": "system", "content": "Be brief."}] + CONVERSATION + [{"role": "user", "content": "And Spain?"}]
    full = len(fmt.prompt(tok, convo))
    assert fit_context(fmt, tok, convo, full) == (convo, 0)
    kept, dropped = fit_context(fmt, tok, convo, full - 1)
    assert dropped == 2 and kept == convo[:1] + convo[3:]
    kept, dropped = fit_context(fmt, tok, convo, len(fmt.prompt(tok, convo[:1] + convo[-1:])))
    assert dropped == 4 and kept == [convo[0], convo[-1]]
    with pytest.raises(ValueError, match="does not fit"):
        fit_context(fmt, tok, convo, 5)
