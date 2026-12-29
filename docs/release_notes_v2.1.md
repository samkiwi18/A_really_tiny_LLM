# fineweb-edu-124m-instruct v2.1

The v2.0 model fine-tuned to follow a chat format, by supervised fine-tuning on 59,472 conversations of
smol-smoltalk on a single NVIDIA A100 GPU. Same architecture and size: 123.6M parameters, context 1,024.

## Chat format

Four unused rows of the padded vocabulary become special tokens, initialised to the mean of the existing
embeddings: `<|user|>` = 50257, `<|assistant|>` = 50258, `<|end|>` = 50259, `<|system|>` = 50260. A conversation
is encoded as

```
<|endoftext|><|system|>optional system message<|end|><|user|>question<|end|><|assistant|>answer<|end|>…
```

and a reply is generated after `<|assistant|>` until `<|end|>`. Text inside a message cannot produce the special
tokens.

## Data

[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), Apache-2.0: 100,000 conversations
drawn at random (seed 0) from the 460,341 of the train split; 40,528 (40.5%) longer than the context were dropped
rather than truncated, leaving 59,472 (13,924 with a system message, 21.1M assistant tokens). Validation: the
14,334 conversations of the test split that fit the context. The data is not included in the release.

## Training

- Loss on the assistant tokens only (including `<|end|>`), averaged over all assistant tokens of a step.
- 1,860 steps of 64 conversations (2 epochs), AdamW (β = 0.9, 0.95) without weight decay, peak learning rate 1e-4,
  56 warmup steps, linear decay to 0, gradient clipping at 1.0, fresh optimizer state.
- Length-bucketed batches padded to the longest conversation (6.5% padding).
- 1 × NVIDIA A100-SXM4-40GB: 124k tokens/s, 10 min of training including evaluation, in one Colab session.

## Results

| | |
|---|---|
| Validation loss, assistant tokens of the test split | 1.4578 nats/token (5,015,397 tokens) |
| Validation loss on 20 fixed batches: base model with the chat tokens → fine-tuned | 2.3939 → 1.4757 |
| HellaSwag acc_norm, zero-shot, 10,042 examples: before → after | 0.3156 → **0.3178** |
| GPT-2 124M, same scoring / random chance | 0.2955 / 0.25 |

HellaSwag is scored in the same way before and after fine-tuning, over the 50,257 text tokens; the difference is
within its standard error (about 0.005), so fine-tuning did not degrade the base model. In short comparison runs a
peak learning rate of 3e-4 reached a lower validation loss than 1e-4, which was kept for the full run. Curves,
side-by-side answers of the base and fine-tuned models and the full analysis are in the README and in
`notebooks/sft.ipynb`.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `fineweb-edu-124m-instruct-v2.1.zip` | 458,714,652 bytes (437.5 MiB) | `25deb0845acf6725fef68bfa99d1dbff2c226e2a0350973f7d33ecfdc0c945e3` |

The archive holds the folder `fineweb-edu-124m-instruct-v2.1/` with `model.safetensors` (float32 weights only),
`config.json` (model configuration with the chat tokens), `meta.json` (tokenizer and chat format) and `README.md`
(model card).

## How to use

From a clone of the repository, with the dependencies installed (`pip install torch -r requirements.txt`):

```bash
curl -LO https://github.com/samkiwi18/a-really-tiny-llm/releases/download/v2.1/fineweb-edu-124m-instruct-v2.1.zip
echo "25deb0845acf6725fef68bfa99d1dbff2c226e2a0350973f7d33ecfdc0c945e3  fineweb-edu-124m-instruct-v2.1.zip" | sha256sum -c -
unzip fineweb-edu-124m-instruct-v2.1.zip
python sample.py --ckpt fineweb-edu-124m-instruct-v2.1 --chat
```

From Python:

```python
from pretrained import load_model
lm = load_model("fineweb-edu-124m-instruct-v2.1")
print(lm.chat([{"role": "user", "content": "What is photosynthesis?"}], seed=0))
```

The model runs on CPU (about 1.5 GB of memory) as well as on GPU. The GPT-2 tokenizer files are downloaded by
`tiktoken` on first use.

## Limitations

The model answers in the register of an assistant, but its knowledge is that of the 124M base model: it often
gives wrong answers and invents facts, names and numbers in the same confident tone as correct ones. It was
fine-tuned on example conversations only (no RLHF, DPO or safety training), so it can produce biased, offensive
or harmful text and follows instructions inconsistently. English only; 1,024 tokens of context for the whole
conversation.

## License

Code and weights: MIT. Pretraining data: FineWeb-Edu, ODC-By 1.0, also subject to the Common Crawl Terms of Use.
Fine-tuning data: smol-smoltalk, Apache-2.0.
