# llm — a small decoder-only language model from scratch

An educational, hand-written GPT-style language model in PyTorch, trained on Google Colab (A100 40 GB).

| config  | params | layers | d_model | heads | context | data | tokenizer |
|---------|--------|--------|---------|-------|---------|------|-----------|
| `tiny`  | 29.9M  | 8      | 512     | 8     | 512     | TinyStories | own BPE, 8192 tokens |
| `small` | 123.6M | 12     | 768     | 12    | 1024    | FineWeb-Edu sample-10BT | GPT-2 (tiktoken) |

Architecture: pre-norm RMSNorm, RoPE, SwiGLU MLP, no biases, tied input/output embeddings,
`F.scaled_dot_product_attention` with a causal mask, N(0, 0.02) init with residual
projections scaled by 1/sqrt(2·n_layer), KV-cache for generation.

## Status

- [x] Phase 1 — model and tests (`model.py`, `tests/`)
- [ ] Phase 2 — TinyStories data and BPE tokenizer (`data.py`)
- [ ] Phase 3 — `tiny` training (`train.py`)
- [ ] Phase 4 — generation and evaluation (`sample.py`)
- [ ] Phase 5 — FineWeb-Edu shards, `small` training, HellaSwag (`eval_hellaswag.py`)

## Usage

### Locally (CPU)

```bash
python -m venv .venv && .venv/bin/pip install torch -r requirements.txt
.venv/bin/python -m pytest -v -s tests
```

### Google Colab

1. Open `notebooks/colab.ipynb` in Colab (e.g. *File → Open notebook → GitHub*) and select an A100 runtime.
2. The setup cells mount Google Drive, clone this repository into `/content/llm` and install the dependencies.
   For a private repository, store a GitHub token in the Colab secrets as `GITHUB_TOKEN`.
3. Only data shards, checkpoints and logs are written to Drive, under `MyDrive/llm`.

## Repository layout

- `model.py` — `ModelConfig` dataclass, presets (`tiny`, `small`) and the `GPT` model.
- `tests/test_model.py` — parameter counts, causality, initial loss, single-batch overfit, KV-cache consistency.
- `notebooks/colab.ipynb` — Colab driver notebook (explanations in Italian).

## Acknowledgements

This project was written with the help of Claude (Anthropic), used as a coding assistant.
