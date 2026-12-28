import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    real_vocab_size: int | None = None
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    mlp_hidden: int | None = None
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02

    def __post_init__(self):
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        assert (self.d_model // self.n_head) % 2 == 0, "head_dim must be even for RoPE"
        if self.mlp_hidden is None:
            self.mlp_hidden = 64 * math.ceil(8 * self.d_model / 3 / 64)
        if self.real_vocab_size is None:
            self.real_vocab_size = self.vocab_size
        assert self.real_vocab_size <= self.vocab_size, "real_vocab_size cannot exceed vocab_size"

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)

    @property
    def padded(self) -> bool:
        return self.real_vocab_size < self.vocab_size

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "tiny": dict(vocab_size=8192, block_size=512, n_layer=8, n_head=8, d_model=512),
    "small": dict(vocab_size=50304, real_vocab_size=50257, block_size=1024, n_layer=12, n_head=12, d_model=768),
}


def get_config(name: str, **overrides) -> ModelConfig:
    return ModelConfig(**{**PRESETS[name], **overrides})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_tables(seq_len: int, head_dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.float().chunk(2, dim=-1)
    cos, sin = cos[None, None], sin[None, None]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)


class LayerKVCache:
    def __init__(self, max_len: int):
        self.max_len = max_len
        self.k = None
        self.v = None
        self.len = 0

    def update(self, k, v):
        B, H, T, D = k.shape
        if self.k is None:
            self.k = k.new_zeros(B, H, self.max_len, D)
            self.v = v.new_zeros(B, H, self.max_len, D)
        assert self.len + T <= self.max_len, "KV cache overflow"
        self.k[:, :, self.len:self.len + T] = k
        self.v[:, :, self.len:self.len + T] = v
        self.len += T
        return self.k[:, :, :self.len], self.v[:, :, :self.len]


class KVCache:
    def __init__(self, n_layer: int, max_len: int):
        self.layers = [LayerKVCache(max_len) for _ in range(n_layer)]

    @property
    def pos(self) -> int:
        return self.layers[0].len


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, cache: LayerKVCache | None = None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v)
        Tq, Tk = q.size(2), k.size(2)
        if Tq == Tk:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif Tq == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(diagonal=Tk - Tq)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.w_down = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        x = x + self.mlp(self.norm2(x))
        return x


RESIDUAL_PROJECTIONS = ("attn.proj.weight", "mlp.w_down.weight")


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = rope_tables(cfg.block_size, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        residual_std = cfg.init_std / math.sqrt(2 * cfg.n_layer)
        for name, p in self.named_parameters():
            if name.endswith(RESIDUAL_PROJECTIONS):
                nn.init.normal_(p, mean=0.0, std=residual_std)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, cache: KVCache | None = None):
        B, T = idx.shape
        start = cache.pos if cache is not None else 0
        assert start + T <= self.cfg.block_size, f"sequence length {start + T} > block_size {self.cfg.block_size}"
        cos = self.rope_cos[start:start + T]
        sin = self.rope_sin[start:start + T]
        x = self.tok_emb(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache.layers[i] if cache is not None else None)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            real = logits[..., :self.cfg.real_vocab_size] if self.cfg.padded else logits
            loss = F.cross_entropy(real.float().reshape(-1, real.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95), device_type: str = "cuda"):
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=(device_type == "cuda"))

    def flops_per_token(self) -> float:
        c = self.cfg
        return 6 * self.num_params() + 12 * c.n_layer * c.d_model * c.block_size

    def estimate_mfu(self, tokens_per_sec: float, peak_flops: float = 312e12) -> float:
        return self.flops_per_token() * tokens_per_sec / peak_flops

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                 use_cache: bool = True, generator: torch.Generator | None = None, top_p: float | None = None, repetition_penalty: float = 1.0):
        for next_tok in self.generate_stream(idx, max_new_tokens, temperature, top_k, use_cache, generator, top_p):
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                        use_cache: bool = True, generator: torch.Generator | None = None, top_p: float | None = None, repetition_penalty: float = 1.0):
        block = self.cfg.block_size
        refill = max(1, block // 2)

        def prefill(context):
            cache = KVCache(self.cfg.n_layer, block) if use_cache else None
            logits, _ = self(context, cache=cache)
            return logits[:, -1], cache

        def sample(logits,seen):
            logits = mask_padded_vocab(logits, self.cfg.real_vocab_size)
            return sample_next(logits, temperature, top_k, generator, top_p=top_p,
                               repetition_penalty=repetition_penalty, seen=seen)

        logits, cache = prefill(idx[:, -block:])
        for step in range(max_new_tokens):
            next_tok = sample(logits, idx[:, -block:])
            yield next_tok
            if step == max_new_tokens - 1:
                return
            idx = torch.cat([idx, next_tok], dim=1)
            if not use_cache:
                logits, _ = prefill(idx[:, -block:])
            elif cache.pos >= block:
                logits, cache = prefill(idx[:, -refill:])
            else:
                logits, _ = self(next_tok, cache=cache)
                logits = logits[:, -1]


@torch.no_grad()
def add_tokens(model: GPT, real_vocab_size: int) -> GPT:
    """Enable padded vocabulary rows up to real_vocab_size, initialised to the mean of the existing embeddings."""
    old = model.cfg.real_vocab_size
    if not old < real_vocab_size <= model.cfg.vocab_size:
        raise ValueError(f"cannot grow the vocabulary from {old} to {real_vocab_size} "
                         f"(embedding rows: {model.cfg.vocab_size})")
    w = model.tok_emb.weight
    w[old:real_vocab_size] = w[:old].float().mean(0).to(w.dtype)
    model.cfg.real_vocab_size = real_vocab_size
    return model


def mask_padded_vocab(logits, real_vocab_size: int):
    if real_vocab_size >= logits.size(-1):
        return logits
    logits = logits.float().clone()
    logits[..., real_vocab_size:] = float("-inf")
    return logits


def sample_next(logits, temperature: float, top_k: int | None, generator=None, top_p: float | None = None,
                repetition_penalty: float = 1.0, seen: torch.Tensor | None = None):
    logits = logits.float()
    if repetition_penalty != 1.0 and seen is not None:
        score = torch.gather(logits, 1, seen)
        score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
        logits = logits.scatter(1, seen, score)
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        outside = sorted_probs.cumsum(dim=-1) - sorted_probs > top_p
        sorted_logits = sorted_logits.masked_fill(outside, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
