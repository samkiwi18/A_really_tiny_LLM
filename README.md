# llm — a 30M-parameter language model trained from scratch on TinyStories

A decoder-only Transformer written from first principles in PyTorch (no `nn.Transformer`, no pretrained
components), trained from scratch on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
corpus on a single NVIDIA L4 GPU in about an hour and a half. The repository covers the whole pipeline: a
byte-level BPE tokenizer, tokenized `uint16` shards, a resumable training loop, generation with a KV cache,
export to `safetensors`, and a Colab notebook written as a technical report.

Architecture: pre-norm residual blocks with RMSNorm, rotary position embeddings (RoPE), SwiGLU MLP, no biases,
tied input/output embeddings, `F.scaled_dot_product_attention` with a causal mask, N(0, 0.02) initialisation with
residual projections scaled by 1/sqrt(2·n_layer). Training: AdamW (β = 0.9, 0.95; weight decay 0.1 on 2-D
tensors only), gradient clipping at 1.0, warmup–stable–decay learning-rate schedule, bf16 autocast,
`torch.compile`, gradient accumulation, and checkpoints that resume a run exactly.

## Results

| | |
|---|---|
| Parameters | 29.9M (8 layers, d_model 512, 8 heads, context 512, vocabulary 8192) |
| Tokens seen | 0.700B (5,341 steps of 131,072 tokens) |
| Epochs | 1.50 over 466.8M training tokens |
| Hardware | 1 × NVIDIA L4 (24 GB), bf16, 130k tokens/s, 22% MFU |
| Training time | 1.52 h (including periodic evaluation) |
| Final validation loss | 1.3592 nats/token |
| Bits per character | 0.4794 (4.091 characters per token on the validation set) |

The numbers come from the run logs and are computed by the notebook (`notebooks/colab.ipynb`, Table 1). Bits
per character are `val_loss / ln 2 / characters_per_token`, with characters per token measured on the tokenized
validation set (`<|endoftext|>` counted as a token with no characters).

![Training and validation loss, learning rate, gradient norm and throughput](docs/curves.png)

The dashed line marks the start of the learning-rate decay (last 20% of the steps); the validation loss drops
by 7% during the decay. Throughput and MFU over the run are in [docs/throughput.png](docs/throughput.png).

### Samples during training

Prompt *"Once upon a time"*, temperature 0.8, top-k 50, at most 200 new tokens (the samples below stop at that
limit), as logged by the training loop:

**Step 250** (validation loss 2.5118)

> Once upon a time there was a little girl named Lily. Lily loved to play with her toys. One day, she found a big box in her room. She started to read the box, but her favorite toy cars were stuck in big boxes. Lily wanted to drink the toys instead.
>
> Lily started to cry. She started to cry. Her mom came in and saw the box. "Why are you sad, Lily?" Lily asked. "I'm sorry, Lily. I just wanted to help you," her mom replied. Lily was sad, but she was scared. She asked her mom, "Can I fix the box?" Her mom answered. "Sure, Lily. You can keep the toys very much." Lily felt proud of herself.
>
> When her mom got home, Lily asked Lily why her mom was not busy. She explained that the toys were toys, which was to clean her room. Lily looked at the broken toys. She saw her mom. She said, "Lily, let …

**Step 2,500** (validation loss 1.5372)

> Once upon a time, there was a little girl named Lily. She loved to play outside with her friends. One day, Lily's mom gave her a pair of sunglasses to wear. Lily was so happy and put them on.
>
> Lily's friend, Timmy, said, "I like your sunglasses, Lily. They are so cool!"
>
> Lily giggled and said, "Yes, they are! But they are too big for your eyes."
>
> Timmy had an idea. He said, "Let's make a paper airplane. We can use tape and glue." Lily liked that idea and they made a paper airplane.
>
> Suddenly, the wind began to blow. It was blowing hard and the rain started to fall. Lily's friends came over and said, "Wow, Lily. We can play in the rain!"
>
> Lily smiled and said, "You're right, Timmy. It's a lot of fun!" …

**Step 5,341** (validation loss 1.3592)

> Once upon a time there was a wise frog named Bob. Bob liked to play with his friends in the pond. One day, Bob's friend, a fish named Tita, asked him, "What are you doing?" Bob replied, "I'm going to wash my pond!" Tita said, "That's a good idea! I'm sure it would be fun!" 
>
> So Bob hopped into the pond and started to wash his pond. He washed and splashed until all the water was gone. Tita was amazed. She said to Bob, "You look so smart!" Bob smiled and said, "Thank you!"
>
> Then Bob and Tita decided to go to a nearby forest. As they walked through the forest, Sue saw a big, scary wolf. She was so scared that she froze in fear. Tita asked the wolf, "What are you doing here?" The wolf said, "I was trying to get over here, but I got stuck. If …

## Model weights

The trained model is attached to the [v1.0 release](https://github.com/samkiwi18/llm/releases/tag/v1.0) as
`tinystories-30m-v1.0.zip`: an exported folder with `model.safetensors` (weights only), `config.json` and the
tokenizer files, independent of the training checkpoints.

| | |
|---|---|
| File | [`tinystories-30m-v1.0.zip`](https://github.com/samkiwi18/llm/releases/download/v1.0/tinystories-30m-v1.0.zip) |
| Size | 110,917,986 bytes (105.8 MiB) |
| SHA-256 | `b5979bb386e62f23c3edcc395928b308944a8e761a9667b29a45e1b53116e438` |

Download, verify, unpack and generate (from the root of this repository, with the dependencies installed):

```bash
curl -LO https://github.com/samkiwi18/llm/releases/download/v1.0/tinystories-30m-v1.0.zip
echo "b5979bb386e62f23c3edcc395928b308944a8e761a9667b29a45e1b53116e438  tinystories-30m-v1.0.zip" | sha256sum -c -
unzip tinystories-30m-v1.0.zip
python sample.py --ckpt tinystories-30m-v1.0 --prompt "Once upon a time" --seed 0
python sample.py --ckpt tinystories-30m-v1.0                              # interactive mode
```

From Python, `pretrained.load_model` loads the unpacked folder (or a training checkpoint) on the GPU if one is
available, otherwise on the CPU:

```python
from pretrained import load_model
print(load_model("tinystories-30m-v1.0").generate("Once upon a time", seed=0))
```

`generate(prompt, max_new_tokens=300, temperature=0.8, top_k=50, top_p=None, seed=None)` returns the prompt
followed by the generated text, which stops at the first `<|endoftext|>`. The model is also callable:
`model("Once upon a time")`.

The archive is built from the export folder with `make release-zip` (or
`python package_release.py --export-dir export/tiny`), which prints its SHA-256. Timestamps and permissions in
the archive are fixed, so the same files give the same checksum.

## Reproducing the run

Requirements: Python 3.10+, PyTorch 2.x and the packages in `requirements.txt`. Training needs a CUDA GPU; data
preparation, tests and generation also run on CPU.

```bash
git clone https://github.com/samkiwi18/llm.git && cd llm
python -m venv .venv && .venv/bin/pip install torch -r requirements.txt
source .venv/bin/activate
```

### Tests

The tests run on CPU without network access, on synthetic data. They need the development requirements:

```bash
pip install -r requirements-dev.txt
python -m pytest tests                          # default suite, sequential
python -m pytest -n 4 tests                     # the same in 4 parallel processes (pytest-xdist; or: make test)
python -m pytest -n 4 tests -m "slow or not slow"   # also the slow tests (or: make test-all)
```

Tests marked `slow` (end-to-end runs with the full GPT-2 vocabulary) are excluded by default by `pytest.ini`;
the others use a reduced stand-in of the GPT-2 tokenizer with 512 ids. With `-n`, each process limits PyTorch
to two threads.

### Data preparation

```bash
python data.py tokenizer --out data/tinystories --max-docs 300000   # 8192-token BPE on the first 300,000 stories (~1 min)
python data.py prepare   --out data/tinystories                     # tokenize train and validation into uint16 shards (~5 min)
python data.py info      --dir data/tinystories                     # shards, stories, tokens
python data.py check     --dir data/tinystories --docs 2000         # encode/decode round trip and decoded examples
```

The full splits are streamed from the Hugging Face Hub; bounded reads (`--max-docs`, `check`) download only the
parquet files they need. `prepare` is resumable: rerun the same command after an interruption. If no document
arrives for `--timeout` seconds (default 300), the read is retried from the last complete shard. An optional
`HF_TOKEN` environment variable authenticates requests to the Hub.

### Training

```bash
python train.py --model tiny --data-dir data/tinystories --run-dir runs/tiny
```

Expected time on an NVIDIA L4: about **1 h 30 min** for the default budget of 0.7B tokens (1.0 s per step at
130k tokens/s), plus a few minutes for compilation and checkpoints.

Defaults: 131,072 tokens per step (`--batch-tokens`), 0.7B tokens (`--max-tokens`), peak learning rate 1e-3,
300 warmup steps, linear decay to 0 over the last 20% of the steps (`--decay-frac`), evaluation every 250 steps
on 50 validation batches, checkpoints every 20 minutes (`--ckpt-interval-min`), last 2 kept. The micro-batch is
chosen from the GPU memory (32 sequences of 512 tokens with 8 accumulation steps on the L4) and can be set with
`--micro-batch`.

- Rerunning the same command resumes from the latest checkpoint in the run directory.
- `ckpt_decay_*.pt` is saved when the decay starts and never deleted. To train longer, resume from it into a new
  run directory with a larger budget:
  `--resume-from runs/tiny/ckpt_decay_XXXXXXX.pt --run-dir runs/tiny_long --max-tokens 1.5e9`.
- `--keep-every N` also saves weights-only `snapshot_XXXXXXX.pt` files every N steps, never deleted, for
  comparisons across training. They cannot be resumed from.
- `--stage-dir DIR` copies the shards to a local disk first (used on Colab, where the data lives on Google Drive).
- The run writes `config.json`, `train.csv`, `val.csv`, `samples.txt` and `curves.png` to the run directory.
- MFU is reported against the dense bf16 peak of the NVIDIA L4 (121 TFLOPS). On other GPUs pass
  `--peak-tflops`; GPUs without bf16 support train in float16 with loss scaling.

### Generation

```bash
python sample.py --run-dir runs/tiny --data-dir data/tinystories --prompt "Once upon a time" --num-samples 2 --seed 0
python sample.py --run-dir runs/tiny --data-dir data/tinystories     # interactive mode
python sample.py --compare runs/tiny/ckpt_*.pt --data-dir data/tinystories --seed 0
```

Options: `--max-new-tokens` (300), `--temperature` (0.8), `--top-k` (50, `0` disables), `--top-p` (off),
`--num-samples` (1), `--seed` (random, printed), `--device cpu`, `--no-stream`. Interactive commands:
`:temp X`, `:topk N|off`, `:topp P|off`, `:max N`, `:n N`, `:seed N`, `:show`, `:help`, `:quit`. The prompt is
prefixed with `<|endoftext|>` as in training, and each sample stops at the first generated `<|endoftext|>`.

### Export and packaging

```bash
python export.py --run-dir runs/tiny --data-dir data/tinystories --out export/tiny
make release-zip            # dist/tinystories-30m-v1.0.zip and its SHA-256
```

### Google Colab

`notebooks/colab.ipynb` runs the same pipeline on Colab with an L4 runtime and presents it as a report:
data, model, training, results, generation, and an appendix with verification runs (unit tests, data pipeline on
a subset, a short training run, exact resumption). Open it with *File → Open notebook → GitHub*. Its setup cell
mounts Google Drive, clones this repository and installs the dependencies; data, checkpoints and logs are kept on
Drive under `MyDrive/llm`. If a Colab secret named `HF_TOKEN` exists, it is used for the Hugging Face Hub.

## Data and licenses

- **Code**: MIT License, see [LICENSE](LICENSE).
- **Data**: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li,
  released under the [Community Data License Agreement – Sharing, Version 1.0](https://cdla.dev/sharing-1-0/)
  (CDLA-Sharing-1.0). The data is **not redistributed** in this repository: `data.py` downloads it from the
  Hugging Face Hub, and the tokenized shards are excluded from version control.

```bibtex
@article{eldan2023tinystories,
  title   = {TinyStories: How Small Can Language Models Be and Still Speak Coherent English?},
  author  = {Eldan, Ronen and Li, Yuanzhi},
  journal = {arXiv preprint arXiv:2305.07759},
  year    = {2023}
}
```

## Repository layout

- `model.py` — `ModelConfig` dataclass, the `tiny` preset and the `GPT` model (KV cache, top-k/top-p sampling).
- `data.py` — BPE training, tokenization into resumable `uint16` shards (~100M tokens each), staging to local disk
  and a `np.memmap` batch loader with a resumable position.
- `train.py` — training loop, logging, evaluation, checkpoints and duration estimate.
- `plot.py` — curves from a run's CSV logs.
- `sample.py` — streaming generation, interactive mode and checkpoint comparison.
- `pretrained.py` — `load_model` for using an exported folder from Python.
- `export.py` — weights-only export; `package_release.py` — release archive and checksum; `Makefile` — `test`
  and `release-zip` targets.
- `tests/` — model (parameter count, causality, initial loss, overfitting a batch, KV cache), data (tokenizer,
  shards, loader, parquet reads, read timeout), training (schedule, exact resumption, snapshots) and generation
  (streaming, top-p, stopping, export and packaging round trip).
- `notebooks/colab.ipynb` — Colab notebook written as a technical report, with the outputs of the run.
- `docs/` — figures used in this README (generated from the run logs) and the release notes.

## Acknowledgements

This project was written with the help of Claude (Anthropic), used as a coding assistant.
