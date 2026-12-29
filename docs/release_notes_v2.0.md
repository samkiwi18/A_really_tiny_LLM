# fineweb-edu-124m v2.0

A 123.6M-parameter decoder-only language model, the size of GPT-2 small, pretrained from scratch on 10B tokens
of FineWeb-Edu on a single NVIDIA A100 GPU, with the code to reproduce it. It is a base model: it continues text.

## Model

- Decoder-only Transformer written by hand in PyTorch: 12 layers, d_model 768, 12 heads, context 1,024.
- Pre-norm RMSNorm, rotary position embeddings, SwiGLU MLP (hidden size 2048), no biases, tied input/output
  embeddings.
- GPT-2 tokenizer through `tiktoken` (50,257 tokens); the embedding has 50,304 rows, and the 47 padding rows are
  never targets and are masked out during sampling.
- 123,587,328 parameters, of which 38,633,472 in the shared embedding.

## Data

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample-10BT`, licensed under ODC-By 1.0
and subject to the Common Crawl Terms of Use. The first 10,000 documents of the first parquet file are held out
for validation (10.3M tokens); the other 9,662,101 documents give 9,943,677,309 training tokens, including one
`<|endoftext|>` per document. The data is not included in the release.

## Training

- 9.943B tokens, about one epoch: 18,965 steps of 524,288 tokens (512 sequences of 1,024). The corpus ended
  before the planned 10B tokens, so the number of steps was set from the prepared data before training started.
- AdamW (β = 0.9, 0.95; weight decay 0.1 on matrices), peak learning rate 6e-4, 715 warmup steps, constant until
  step 15,172, linear decay to 0 over the last 20% of the steps; gradient clipping at 1.0.
- bf16 autocast, `torch.compile` and FlashAttention on 1 × NVIDIA A100-SXM4-40GB: 178k tokens/s, 48.8% MFU,
  15.78 h of training including periodic evaluation, in one Colab session. Data preparation: 17 min
  (10.0M tokens/s with 12 processes).

## Results

| | |
|---|---|
| Validation loss | 3.0086 nats/token (10,064 held-out sequences of 1,024 tokens) |
| Bits per character | 0.9461 (4.588 characters per token on the validation set) |
| Validation loss before the decay (step 15,000) | 3.1124 |
| HellaSwag acc_norm, zero-shot, 10,042 validation examples | **0.3156** (acc 0.2943) |
| GPT-2 124M, same scoring (karpathy/build-nanogpt) | 0.2955 |
| Random chance | 0.25 |

HellaSwag is scored by the mean log-likelihood per token of each ending. Loss curves, HellaSwag during training,
samples and the full analysis are in the README and in `notebooks/small.ipynb`.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `fineweb-edu-124m-v2.0.zip` | 458,648,881 bytes (437.4 MiB) | `f8083790dc9159a629e2bd399ac9b2234f31d697b2b869e2db6c3b219b1cc94e` |

The archive holds the folder `fineweb-edu-124m-v2.0/` with `model.safetensors` (float32 weights only, the tied
output projection stored once), `config.json` (model configuration, step 18,965, tokens seen), `meta.json`
(tokenizer) and `README.md` (model card).

## How to use

From a clone of the repository, with the dependencies installed (`pip install torch -r requirements.txt`):

```bash
curl -LO https://github.com/samkiwi18/a-really-tiny-llm/releases/download/v2.0/fineweb-edu-124m-v2.0.zip
echo "f8083790dc9159a629e2bd399ac9b2234f31d697b2b869e2db6c3b219b1cc94e  fineweb-edu-124m-v2.0.zip" | sha256sum -c -
unzip fineweb-edu-124m-v2.0.zip
python sample.py --ckpt fineweb-edu-124m-v2.0 --prompt "Photosynthesis is" --seed 0
```

From Python:

```python
from pretrained import load_model
print(load_model("fineweb-edu-124m-v2.0").generate("Photosynthesis is", max_new_tokens=100, seed=0))
```

The model runs on CPU (about 1.5 GB of memory) as well as on GPU. The GPT-2 tokenizer files are downloaded by
`tiktoken` on first use.

## Limitations

The model continues text; it does not answer questions or follow instructions (see v2.1). With 124M parameters
its knowledge is shallow: its continuations are fluent but often factually wrong, with invented names, dates,
numbers and references. It is English only and reflects the content and biases of its training data.

## License

Code and weights: MIT. Training data: FineWeb-Edu, ODC-By 1.0, also subject to the Common Crawl Terms of Use.
