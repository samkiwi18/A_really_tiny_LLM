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
- [x] Phase 3 — `tiny` training (`train.py`): code and notebook cells ready
- [x] Phase 4 — generation and export (`sample.py`, `export.py`)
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
   The repository is private, so the clone needs a read-only GitHub token stored in the Colab secrets
   (see below).
3. Only data shards, checkpoints and logs are written to Drive, under `MyDrive/llm`.

#### Read-only GitHub token for Colab

Create a fine-grained personal access token that can only read this repository:

1. On GitHub, open *Settings → Developer settings → Personal access tokens → Fine-grained tokens*
   and click *Generate new token*.
2. Give it a name (e.g. `colab-llm-read`) and an expiration date.
3. *Resource owner*: your account. *Repository access*: **Only select repositories** → `llm`.
4. *Permissions → Repository permissions*: set **Contents** to **Read-only**
   (*Metadata: Read-only* is added automatically). Leave every other permission at *No access*.
5. Click *Generate token* and copy it: GitHub shows it only once.

Add it to Colab:

1. In the notebook, open the *Secrets* panel (key icon in the left sidebar).
2. *Add new secret*: name `GITHUB_TOKEN`, value the token.
3. Turn on *Notebook access* for the secret, so `google.colab.userdata.get("GITHUB_TOKEN")` can read it.

The setup cell uses the token only to build the clone URL; it is never printed or written to Drive.
When the token expires, generate a new one and update the secret.

Optionally, add a Hugging Face access token (read permission, from huggingface.co → *Settings* → *Access Tokens*)
as a secret named `HF_TOKEN` with *Notebook access*: the setup cell exports it, so downloads from the Hub are
authenticated and get higher rate limits.

## Data preparation

```bash
python data.py tokenizer --dataset tinystories --out DIR --max-docs 300000  # 8192-token BPE on the first N stories
python data.py prepare   --dataset tinystories --out DIR [--max-docs N]   # write val_*.bin / train_*.bin
python data.py info      --dir DIR                                        # shards, documents, tokens
python data.py check     --dir DIR                                        # round trip + decoded examples
python data.py stage     --src DIR --dst /content/data/NAME               # copy shards to local disk
```

`prepare` is resumable: rerun the same command after an interruption.

Bounded reads (`--max-docs`, the tokenizer subset, `check`) download the needed parquet files with
`hf_hub_download`; complete splits are streamed. Override with `--source parquet|stream`. If no document arrives
for `--timeout` seconds (default 300), the read is abandoned and `prepare` resumes from the last complete shard.

## Training

```bash
python train.py --model tiny --data-dir DATA --stage-dir /content/data/tinystories --run-dir RUN
```

Defaults: ~128k tokens per step (`--batch-tokens 131072`), 0.7B tokens (`--max-tokens`), peak LR 1e-3,
300 warmup steps, linear decay to 0 over the last 20% of steps (`--decay-frac 0.2`), evaluation every 250 steps
on 50 validation batches, checkpoints every 20 minutes (`--ckpt-interval-min`), last 2 kept.
The micro-batch is chosen from the GPU memory; override it with `--micro-batch`.

- Rerunning the same command resumes from the latest checkpoint in `RUN`.
- `ckpt_decay_*.pt` is saved when the decay starts and never deleted. To train longer, resume from it into a
  new run directory with a larger budget: `--resume-from RUN/ckpt_decay_XXXXXXX.pt --run-dir RUN2 --max-tokens 1.5e9`.
- `--keep-every N` also saves weights-only `snapshot_XXXXXXX.pt` files (no optimizer state) every N steps and
  never deletes them, for checkpoint comparisons with `sample.py --compare`. They cannot be resumed from.
- MFU uses the dense bf16 peak of the detected GPU (A100 312, L4 121, RTX PRO 6000 Blackwell Server Edition 480,
  H100 989, T4 65 fp16 TFLOPS); for other GPUs pass `--peak-tflops`.

## Generation

```bash
python sample.py --run-dir RUN --data-dir DATA --prompt "Once upon a time" --num-samples 2 --seed 0
python sample.py --run-dir RUN --data-dir DATA                       # interactive (also with --interactive)
python sample.py --ckpt RUN/ckpt_decay_XXXXXXX.pt --data-dir DATA --prompt "Tom and Sue"
python sample.py --compare RUN/ckpt_*.pt --data-dir DATA --seed 0     # same prompt and seed, ordered by step
python sample.py --ckpt EXPORT --prompt "Once upon a time"            # exported folder, tokenizer included
```

Options: `--max-new-tokens` (300), `--temperature` (0.8), `--top-k` (50, `0` disables), `--top-p` (off),
`--num-samples` (1), `--seed` (random, printed), `--device cpu`, `--no-stream`.
Interactive commands: `:temp X`, `:topk N|off`, `:topp P|off`, `:max N`, `:n N`, `:seed N`, `:show`, `:help`, `:quit`.
The prompt is prefixed with `<|endoftext|>` as in training and each sample stops at the first `<|endoftext|>`.
On GPUs with compute capability 8.0 or higher generation runs under bf16 autocast, elsewhere in float32.

## Export

```bash
python export.py --run-dir RUN --data-dir DATA --out EXPORT     # or --ckpt FILE
```

`EXPORT` then holds `model.safetensors` (weights only; the tied output projection is stored once as
`tok_emb.weight`), `config.json` and the tokenizer files, and does not depend on the training checkpoints.

## Repository layout

- `model.py` — `ModelConfig` dataclass, presets (`tiny`, `small`) and the `GPT` model.
- `data.py` — byte-level BPE training, tokenization into resumable uint16 shards (~100M tokens each),
  staging from Drive to local disk and a `np.memmap` batch loader with a resumable position.
- `tests/test_model.py` — parameter counts, causality, initial loss, single-batch overfit, KV-cache consistency.
- `tests/test_data.py` — tokenizer round trip, shard contents, resumed preparation, loader shift/epochs/resume.
- `train.py` — training loop: bf16 autocast (fp16 + GradScaler on GPUs without bf16), `torch.compile` with eager
  fallback, gradient accumulation, AdamW, WSD schedule, CSV logging, periodic evaluation and sampling, checkpoints.
- `plot.py` — loss, learning rate, gradient norm and throughput curves from a run's CSV logs.
- `tests/test_train.py` — WSD schedule, micro-batch choice, GPU peak table, bit-exact resume on CPU.
- `sample.py` — streaming generation (temperature, top-k, top-p), interactive mode and checkpoint comparison.
- `export.py` — weights-only export (`model.safetensors`, `config.json`, tokenizer files).
- `tests/test_sample.py` — streaming, top-p, stop at `<|endoftext|>`, commands, export round trip.
- `notebooks/colab.ipynb` — Colab driver notebook (explanations in Italian).

## Acknowledgements

This project was written with the help of Claude (Anthropic), used as a coding assistant.
