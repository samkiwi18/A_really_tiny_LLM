import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import GPT, KVCache, ModelConfig, get_config, mask_padded_vocab


def micro_config(**overrides) -> ModelConfig:
    base = dict(vocab_size=256, block_size=64, n_layer=2, n_head=4, d_model=64)
    return ModelConfig(**{**base, **overrides})


def build(cfg: ModelConfig, seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(cfg).eval()


@pytest.mark.parametrize("name, low, high", [("tiny", 28e6, 32e6), ("small", 120e6, 128e6)])
def test_param_count(name, low, high):
    with torch.device("meta"):
        model = GPT(get_config(name))
    n = model.num_params()
    print(f"{name}: {n:,} parameters ({model.num_params(non_embedding=True):,} non-embedding)")
    assert low <= n <= high


def test_no_bias_and_weight_tying():
    model = build(micro_config())
    assert model.lm_head.weight is model.tok_emb.weight
    assert not any(name.endswith("bias") for name, _ in model.named_parameters())


def test_residual_init_is_scaled():
    cfg = micro_config(n_layer=8, d_model=256, mlp_hidden=1024)
    model = build(cfg)
    expected = cfg.init_std / math.sqrt(2 * cfg.n_layer)
    for block in model.blocks:
        assert block.attn.proj.weight.std().item() == pytest.approx(expected, rel=0.05)
        assert block.mlp.w_down.weight.std().item() == pytest.approx(expected, rel=0.05)
        assert block.attn.qkv.weight.std().item() == pytest.approx(cfg.init_std, rel=0.05)


def test_causality():
    cfg = micro_config()
    model = build(cfg)
    torch.manual_seed(1)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    t = 40
    altered = idx.clone()
    altered[:, t + 1:] = torch.randint(0, cfg.vocab_size, (2, cfg.block_size - t - 1))
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(altered)
    assert torch.allclose(a[:, :t + 1], b[:, :t + 1], atol=1e-5)
    assert not torch.allclose(a[:, t + 1:], b[:, t + 1:], atol=1e-3)


@pytest.mark.parametrize("cfg_fn", [micro_config, lambda: get_config("tiny")], ids=["micro", "tiny"])
def test_initial_loss_close_to_uniform(cfg_fn):
    cfg = cfg_fn()
    model = build(cfg)
    torch.manual_seed(2)
    idx = torch.randint(0, cfg.vocab_size, (4, min(128, cfg.block_size) + 1))
    with torch.no_grad():
        _, loss = model(idx[:, :-1], idx[:, 1:])
    expected = math.log(cfg.vocab_size)
    print(f"vocab {cfg.vocab_size}: initial loss {loss.item():.4f}, ln(V) = {expected:.4f}")
    assert abs(loss.item() - expected) < 0.2


def test_overfit_single_batch():
    cfg = micro_config(vocab_size=64, block_size=32)
    torch.manual_seed(3)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, cfg.block_size + 1))
    x, y = idx[:, :-1], idx[:, 1:]
    opt = model.configure_optimizer(lr=3e-3, weight_decay=0.0, device_type="cpu")
    first = None
    for _ in range(300):
        _, loss = model(x, y)
        first = loss.item() if first is None else first
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"overfit: loss {first:.4f} -> {loss.item():.4f}")
    assert loss.item() < 0.05


def test_optimizer_groups():
    model = build(micro_config())
    opt = model.configure_optimizer(lr=1e-3, weight_decay=0.1, device_type="cpu")
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() == 2 for p in decay["params"])
    assert all(p.dim() == 1 for p in no_decay["params"])
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == model.num_params()


def test_kv_cache_matches_full_forward():
    cfg = micro_config()
    model = build(cfg)
    torch.manual_seed(4)
    idx = torch.randint(0, cfg.vocab_size, (2, 48))
    with torch.no_grad():
        full, _ = model(idx)
        cache = KVCache(cfg.n_layer, cfg.block_size)
        pieces = [model(idx[:, :20], cache=cache)[0], model(idx[:, 20:30], cache=cache)[0]]
        pieces += [model(idx[:, t:t + 1], cache=cache)[0] for t in range(30, 48)]
    assert torch.allclose(full, torch.cat(pieces, dim=1), atol=1e-5)


def test_generate_cache_equivalence_greedy():
    cfg = micro_config(block_size=32)
    model = build(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 5), generator=torch.Generator().manual_seed(5))
    with_cache = model.generate(prompt, max_new_tokens=20, temperature=0.0, use_cache=True)
    without = model.generate(prompt, max_new_tokens=20, temperature=0.0, use_cache=False)
    assert with_cache.shape == (2, 25)
    assert torch.equal(with_cache, without)


def test_generate_beyond_context_and_top_k():
    cfg = micro_config(block_size=16)
    model = build(cfg)
    prompt = torch.zeros(1, 4, dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=40, temperature=1.0, top_k=5,
                         generator=torch.Generator().manual_seed(6))
    assert out.shape == (1, 44)
    assert out.min() >= 0 and out.max() < cfg.vocab_size


def test_config_from_dict_loads_tiny_configs():
    d = get_config("tiny").to_dict()
    v1_export = {k: v for k, v in d.items() if k != "real_vocab_size"}
    assert ModelConfig.from_dict(v1_export) == get_config("tiny")
    assert ModelConfig.from_dict(d) == get_config("tiny")
    assert not get_config("tiny").padded


def test_small_preset_real_vocab():
    cfg = get_config("small")
    assert (cfg.vocab_size, cfg.real_vocab_size, cfg.block_size) == (50304, 50257, 1024)
    assert (cfg.n_layer, cfg.n_head, cfg.d_model) == (12, 12, 768) and cfg.padded
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(AssertionError):
        ModelConfig(vocab_size=100, real_vocab_size=101)


def test_mask_padded_vocab():
    logits = torch.zeros(3, 10)
    logits[:, 8:] = 100.0
    masked = mask_padded_vocab(logits, 8)
    assert torch.isinf(masked[:, 8:]).all() and (masked[:, :8] == 0).all()
    assert logits[:, 8:].eq(100.0).all()
    assert mask_padded_vocab(logits, 10) is logits


def test_generate_never_samples_padded_tokens():
    cfg = micro_config(vocab_size=256, real_vocab_size=200)
    model = build(cfg)
    with torch.no_grad():
        model.tok_emb.weight[200:] *= 50.0
    prompt = torch.zeros(4, 1, dtype=torch.long)
    greedy = model.generate(prompt, max_new_tokens=50, temperature=0.0)
    hot = model.generate(prompt, max_new_tokens=50, temperature=100.0,
                         generator=torch.Generator().manual_seed(7))
    assert greedy.max() < 200 and hot.max() < 200


def test_loss_ignores_padded_logits():
    padded = build(micro_config(vocab_size=256, real_vocab_size=200))
    x = torch.randint(0, 200, (2, 16), generator=torch.Generator().manual_seed(0))
    y = torch.randint(0, 200, (2, 16), generator=torch.Generator().manual_seed(1))
    logits, loss = padded(x, y)
    assert logits.size(-1) == 256
    expected = torch.nn.functional.cross_entropy(logits[..., :200].reshape(-1, 200), y.reshape(-1))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    with torch.no_grad():
        padded.tok_emb.weight[200:] *= 50.0
        assert padded(x, y)[1].item() == pytest.approx(loss.item(), rel=1e-6)
    assert padded.tok_emb.weight.grad[200:].abs().max() == 0
