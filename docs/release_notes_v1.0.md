# tinystories-30m v1.0

First release: a 29.9M-parameter decoder-only language model trained from scratch on TinyStories on a single
NVIDIA L4 GPU, with the code to reproduce it.

## Model

- Decoder-only Transformer written by hand in PyTorch: 8 layers, d_model 512, 8 heads, context 512.
- Pre-norm RMSNorm, rotary position embeddings, SwiGLU MLP (hidden size 1408), no biases, tied input/output
  embeddings.
- Byte-level BPE tokenizer with 8192 tokens (`<|endoftext|>` = id 0), trained on the first 300,000 TinyStories
  training stories.
- 29,893,120 parameters, of which 4,194,304 in the shared embedding.

## Data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan and Li, 2023,
[arXiv:2305.07759](https://arxiv.org/abs/2305.07759)), licensed under CDLA-Sharing-1.0. Training used the
official `train` split (2,119,719 stories, 466.8M tokens) and evaluation the `validation` split (21,990 stories,
4.7M tokens). The data is not included in the release.

## Training

- 0.700B tokens: 5,341 steps of 131,072 tokens (1.50 epochs).
- AdamW (β = 0.9, 0.95; weight decay 0.1 on matrices), peak learning rate 1e-3, 300 warmup steps, constant phase,
  linear decay to 0 over the last 20% of the steps; gradient clipping at 1.0.
- bf16 autocast and `torch.compile` on 1 × NVIDIA L4: 130k tokens/s, 22% MFU, 1.52 h of training including
  periodic evaluation.

## Results

| | |
|---|---|
| Final validation loss | 1.3592 nats/token |
| Bits per character | 0.4794 (4.091 characters per token on the validation set) |
| Validation loss before the decay (step 4,250) | 1.4608 |

Loss curves, samples at different steps and the full analysis are in the README and in `notebooks/colab.ipynb`.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `tinystories-30m-v1.0.zip` | 110,917,986 bytes (105.8 MiB) | `b5979bb386e62f23c3edcc395928b308944a8e761a9667b29a45e1b53116e438` |

The archive holds the folder `tinystories-30m-v1.0/` with `model.safetensors` (weights only, the tied output
projection stored once), `config.json` (model configuration, step 5,341, tokens seen) and the tokenizer files
(`tokenizer.json`, `tokenizer_meta.json`, `meta.json`).

## How to use

From a clone of the repository, with the dependencies installed (`pip install torch -r requirements.txt`):

```bash
curl -LO https://github.com/samkiwi18/a-really-tiny-llm/releases/download/v1.0/tinystories-30m-v1.0.zip
echo "b5979bb386e62f23c3edcc395928b308944a8e761a9667b29a45e1b53116e438  tinystories-30m-v1.0.zip" | sha256sum -c -
unzip tinystories-30m-v1.0.zip
python sample.py --ckpt tinystories-30m-v1.0 --prompt "Once upon a time" --seed 0
```

From Python:

```python
from pretrained import load_model
print(load_model("tinystories-30m-v1.0").generate("Once upon a time", seed=0))
```

The model runs on CPU as well as on GPU. It writes short children's stories in simple English; it was trained
only on TinyStories and does not handle general text, instructions or other languages.

## License

Code: MIT. Training data: TinyStories, CDLA-Sharing-1.0.
