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
- [x] Phase 2 — TinyStories data and BPE tokenizer (`data.py`)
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

## Data preparation

```bash
python data.py tokenizer --dataset tinystories --out DIR [--max-docs N]   # train the 8192-token BPE
python data.py prepare   --dataset tinystories --out DIR [--max-docs N]   # write val_*.bin / train_*.bin
python data.py info      --dir DIR                                        # shards, documents, tokens
python data.py check     --dir DIR                                        # round trip + decoded examples
python data.py stage     --src DIR --dst /content/data/NAME               # copy shards to local disk
```

`prepare` is resumable: rerun the same command after an interruption.

## Repository layout

- `model.py` — `ModelConfig` dataclass, presets (`tiny`, `small`) and the `GPT` model.
- `data.py` — byte-level BPE training, streaming tokenization into resumable uint16 shards (~100M tokens each),
  staging from Drive to local disk and a `np.memmap` batch loader with a resumable position.
- `tests/test_model.py` — parameter counts, causality, initial loss, single-batch overfit, KV-cache consistency.
- `tests/test_data.py` — tokenizer round trip, shard contents, resumed preparation, loader shift/epochs/resume.
- `notebooks/colab.ipynb` — Colab driver notebook (explanations in Italian).

## Acknowledgements

This project was written with the help of Claude (Anthropic), used as a coding assistant.
