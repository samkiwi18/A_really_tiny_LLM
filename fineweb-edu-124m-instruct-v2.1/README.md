# fineweb-edu-124m-instruct v2.1

A 124M-parameter decoder-only Transformer trained from scratch: pretrained on FineWeb-Edu sample-10BT (9.94B tokens, 18,965 steps), then fine-tuned to follow a chat format on 59,472 conversations from HuggingFaceTB/smol-smoltalk. It is a small research model: read the limitations before using it.

## Model

| | |
|---|---|
| architecture | 12 pre-norm blocks, width 768, 12 heads, RMSNorm, RoPE, SwiGLU (2048), no biases, tied embeddings |
| parameters | 123,587,328 |
| context | 1,024 tokens |
| tokenizer | GPT-2 (tiktoken), 50,257 tokens plus 4 chat tokens; 50,304 embedding rows |
| weights | `model.safetensors`, float32, step 1,860 of fine-tuning |

## Chat format

Each conversation starts with `<|endoftext|>`; every message is a role token, the text and `<|end|>`:

```
<|endoftext|><|system|>optional system message<|end|><|user|>question<|end|><|assistant|>answer<|end|>
```

Token ids: `<|user|>` = 50257, `<|assistant|>` = 50258, `<|end|>` = 50259, `<|system|>` = 50260. A reply is generated after `<|assistant|>` and ends at `<|end|>`.

## Fine-tuning

| | |
|---|---|
| data | smol-smoltalk train split: 100,000 conversations drawn at random (seed 0), 59,472 kept; 40,528 longer than the context and 0 malformed dropped; 13,924 with a system message |
| loss | cross-entropy on the assistant tokens only (including `<|end|>`), averaged over the 21,059,940 assistant tokens per epoch |
| schedule | 1,860 steps of 64 conversations (2.00 epochs), AdamW (0.9, 0.95), no weight decay, peak learning rate 0.0001, warmup 56 steps, linear decay to 0, gradient clipping 1.0 |
| initialisation | `small` (pretraining step 18,965); the chat-token embeddings start at the mean of the existing embeddings |

## Evaluation

| | |
|---|---|
| validation loss | 1.4578 nats per assistant token, on the 14,334 kept conversations of the smol-smoltalk test split |
| HellaSwag acc_norm (zero-shot, 10,042 validation examples) | 0.3178 after fine-tuning, 0.3156 before; GPT-2 124M: 0.2955 with the same scoring; chance: 0.25 |

## Usage

With the code of the repository (https://github.com/samkiwi18/A_really_tiny_LLM), from Python:

```python
import pretrained
lm = pretrained.load_model("fineweb-edu-124m-instruct-v2.1")
print(lm.chat([{"role": "user", "content": "What is photosynthesis?"}], seed=0))
```

or as an interactive chat: `python sample.py --ckpt fineweb-edu-124m-instruct-v2.1 --chat`.

## Limitations

- **Small model.** 124M parameters, pretrained on 10B tokens: its knowledge is shallow and its reasoning
  unreliable. It often gives wrong answers and invents facts, names, numbers and references, in the same
  confident tone as correct ones. Do not rely on its output.
- **English only.** Both the pretraining data and the fine-tuning conversations are in English.
- **No preference or safety training.** The model was fine-tuned on example conversations only (no RLHF, DPO or
  safety filtering); it can produce biased, offensive or harmful text, and follows instructions inconsistently.
- **Short context.** 1,024 tokens for the whole conversation; the oldest exchanges are dropped when it is longer.
- **Evaluation.** Validation loss on held-out conversations of the same dataset and zero-shot HellaSwag; no human
  evaluation of the answers.

## Licenses

Code and weights: MIT. Pretraining data: FineWeb-Edu (ODC-By 1.0); its use is also subject to the Common Crawl Terms of Use. Fine-tuning data: smol-smoltalk (Apache-2.0). The data is not redistributed with the model.
