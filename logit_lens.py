"""Logit lens: decode the residual stream after every layer with the final norm and the output head."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from model import mask_padded_vocab


@torch.no_grad()
def residual_states(model, idx) -> list[torch.Tensor]:
    """The residual stream after the embedding and after each block: n_layer + 1 tensors of shape (B, T, d_model)."""
    T = idx.size(1)
    assert T <= model.cfg.block_size, f"sequence length {T} > block_size {model.cfg.block_size}"
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    x = model.tok_emb(idx)
    states = [x]
    for block in model.blocks:
        x = block(x, cos, sin)
        states.append(x)
    return states


@torch.no_grad()
def lens_logprobs(model, ids: list[int], positions: list[int], device: str = "cpu", dtype=None) -> torch.Tensor:
    """Log-probabilities of the next token read from every layer at the given positions of `ids`:
    shape (n_layer + 1, len(positions), vocab). The last row equals the model's own output."""
    amp = torch.autocast(device_type="cuda", dtype=dtype) if dtype is not None else nullcontext()
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    pos = torch.tensor(positions, dtype=torch.long, device=device)
    with amp:
        states = residual_states(model, idx)
        logits = torch.stack([model.lm_head(model.norm_f(h[0, pos])) for h in states])
    logits = mask_padded_vocab(logits.float(), model.cfg.real_vocab_size)
    return F.log_softmax(logits, dim=-1)


def token_label(tok, i: int, width: int) -> str:
    text = repr(tok.decode([i]))[1:-1].replace("\\n", "⏎")
    return text if len(text) <= width else text[:width - 1] + "…"


def lens_table(model, tok, prefix: list[int], new: list[int], max_tokens: int = 8, device: str = "cpu",
               dtype=None, width: int = 9) -> str:
    """A text table with the top-1 prediction of each layer (and its probability, %) for the first `max_tokens`
    tokens of `new` generated after `prefix`; * marks the token that was actually generated."""
    new = new[:max_tokens]
    if not new:
        return "logit lens: no generated tokens"
    seq = (prefix + new)[-model.cfg.block_size:]
    n = min(len(new), len(seq) - 1)
    new = new[-n:] if n < len(new) else new
    first = len(seq) - len(new) - 1
    logp = lens_logprobs(model, seq, list(range(first, first + len(new))), device, dtype)
    top_p, top_i = logp.exp().max(dim=-1)
    target = torch.tensor(new, device=top_i.device)
    cell = width + 5
    lines = [f"logit lens: top-1 prediction of each layer for the first {len(new)} reply tokens "
             f"(probability %, * = generated token)",
             "layer  " + "".join(f"{token_label(tok, t, width):>{cell}}" for t in new)]
    for layer in range(logp.size(0)):
        name = "emb" if layer == 0 else str(layer)
        cells = []
        for j in range(len(new)):
            mark = "*" if int(top_i[layer, j]) == new[j] else " "
            cells.append(f"{token_label(tok, int(top_i[layer, j]), width)}{mark}{100 * top_p[layer, j]:3.0f}")
        lines.append(f"{name:<7}" + "".join(f"{c:>{cell}}" for c in cells))
    hit = top_i == target[None]
    later = [next((layer for layer in range(logp.size(0)) if bool(hit[layer:, j].all())), None)
             for j in range(len(new))]
    settled = [layer for layer in later if layer is not None]
    if settled:
        lines.append(f"the generated token is the top-1 prediction from layer {sum(settled) / len(settled):.1f} "
                     f"on average (of {logp.size(0) - 1}), for {len(settled)}/{len(new)} tokens")
    else:
        lines.append("no generated token was the top-1 prediction of the last layer (sampled, not greedy)")
    return "\n".join(lines)


def plot_lens(model, tok, prefix: list[int], new: list[int], path, max_tokens: int = 16, device: str = "cpu",
              dtype=None):
    """Heatmap of the probability each layer gives to the generated token, annotated with its top-1 prediction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    new = new[:max_tokens]
    seq = (prefix + new)[-model.cfg.block_size:]
    first = len(seq) - len(new) - 1
    logp = lens_logprobs(model, seq, list(range(first, first + len(new))), device, dtype)
    probs = logp.exp()
    target = torch.tensor(new, device=probs.device)
    p_target = probs.gather(-1, target[None, :, None].expand(probs.size(0), -1, 1))[..., 0].cpu()
    top_i = probs.argmax(dim=-1).cpu()
    layers = probs.size(0)
    fig, ax = plt.subplots(figsize=(1.0 * len(new) + 2, 0.45 * layers + 1.5))
    im = ax.imshow(p_target.numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
    for layer in range(layers):
        for j in range(len(new)):
            ax.text(j, layer, token_label(tok, int(top_i[layer, j]), 8), ha="center", va="center", fontsize=7,
                    color="black" if p_target[layer, j] > 0.6 else "white")
    ax.set_xticks(range(len(new)), [token_label(tok, t, 8) for t in new], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(layers), ["emb"] + [str(i) for i in range(1, layers)])
    ax.set_xlabel("generated token")
    ax.set_ylabel("layer")
    ax.set_title("Logit lens: probability of the generated token (text: top-1 prediction)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def main(argv=None):
    from sample import Settings, generate_from, load_model, load_tokenizer, make_generator, pick_device

    p = argparse.ArgumentParser(description="Logit lens on a generated reply or continuation.")
    p.add_argument("--ckpt", required=True, help="an exported folder or a checkpoint")
    p.add_argument("--data-dir", help="data directory with the tokenizer used for training")
    p.add_argument("--prompt", required=True)
    p.add_argument("--chat", action="store_true", help="wrap the prompt as a user message (fine-tuned models)")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.0, help="default 0: greedy")
    p.add_argument("--tokens", type=int, default=8, help="tokens shown in the table")
    p.add_argument("--plot", help="also save a heatmap to this file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    args = p.parse_args(argv)
    device, dtype = pick_device(args.device)
    model, _, info = load_model(args.ckpt, device)
    tok = load_tokenizer(args.data_dir, info)
    if args.chat:
        if tok.chat is None:
            raise SystemExit("--chat needs a fine-tuned model")
        prefix = tok.chat.prompt(tok, [{"role": "user", "content": args.prompt}])
        stop = set(tok.chat.special) | {tok.chat.eot_id}
    else:
        prefix, stop = [tok.eot_id] + tok.encode(args.prompt), None
    s = Settings(args.max_new_tokens, args.temperature, None, None, 1, args.seed)
    new = generate_from(model, tok, prefix, s, make_generator(device, args.seed), device, dtype, stop=stop)
    print(args.prompt + " →" + tok.decode(new))
    print(lens_table(model, tok, prefix, new, args.tokens, device, dtype))
    if args.plot:
        print(f"saved {plot_lens(model, tok, prefix, new, args.plot, max(args.tokens, 16), device, dtype)}")


if __name__ == "__main__":
    main()
