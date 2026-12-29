# A really tiny LLM: three small language models trained from scratch

[![tests](https://github.com/samkiwi18/a-really-tiny-llm/actions/workflows/tests.yml/badge.svg)](https://github.com/samkiwi18/A_really_tiny_LLM/actions/workflows/tests.yml)

A decoder-only Transformer written from first principles in PyTorch (no `nn.Transformer`, no pretrained
components), trained from scratch on a single GPU, with the whole pipeline in this repository: tokenization into
`uint16` shards, a resumable training loop, evaluation, generation with a KV cache, supervised fine-tuning for
chat, export to `safetensors` and reproducible release archives. Each run is documented by a Colab notebook
written as a technical report, with its executed outputs.

| Release | Model | Data | Notebook |
|---|---|---|---|
| [v1.0](https://github.com/samkiwi18/a-really-tiny-llm/releases/tag/v1.0) | 30M parameters, base | TinyStories | [`notebooks/colab.ipynb`](notebooks/colab.ipynb) |
| [v2.0](https://github.com/samkiwi18/a-really-tiny-llm/releases/tag/v2.0) | 124M parameters (GPT-2 small size), base | FineWeb-Edu, 10B tokens | [`notebooks/small.ipynb`](notebooks/small.ipynb) |
| [v2.1](https://github.com/samkiwi18/a-really-tiny-llm/releases/tag/v2.1) | v2.0 fine-tuned for chat | smol-smoltalk | [`notebooks/sft.ipynb`](notebooks/sft.ipynb) |

Architecture (all three models): pre-norm residual blocks with RMSNorm, rotary position embeddings (RoPE),
SwiGLU MLP, no biases, tied input/output embeddings, causal attention through
`F.scaled_dot_product_attention` (FlashAttention on recent GPUs), N(0, 0.02) initialisation with residual
projections scaled by 1/sqrt(2·n_layer). Pretraining: AdamW (β = 0.9, 0.95; weight decay 0.1 on 2-D tensors only),
gradient clipping at 1.0, warmup–stable–decay learning-rate schedule with a linear decay over the last 20% of the
steps, bf16 autocast, `torch.compile`, gradient accumulation, and checkpoints that resume a run exactly.

## Results

All numbers come from the logs of the runs (`config.json`, `train.csv`, `val.csv`, `hellaswag.csv`,
`final.json`) and are computed by the notebooks. Bits per character are `val_loss / ln 2 / characters_per_token`,
with characters per token measured on the tokenized validation set.

| | v1.0 tiny | v2.0 small (base) | v2.1 small instruct |
|---|---|---|---|
| Parameters | 29.9M (8 layers, d_model 512, 8 heads) | 123.6M (12 layers, d_model 768, 12 heads) | 123.6M (same weights shape) |
| Context / vocabulary | 512 / 8,192 (own byte-level BPE) | 1,024 / 50,257 (GPT-2, padded to 50,304) | 1,024 / 50,257 + 4 chat tokens |
| Data | TinyStories, 466.8M training tokens | FineWeb-Edu sample-10BT, 9.944B training tokens | smol-smoltalk, 59,472 conversations (of 100,000 drawn) |
| Tokens seen | 0.700B (5,341 steps of 131,072), 1.50 epochs | 9.943B (18,965 steps of 524,288), 1.00 epoch | 58.0M (1,860 steps of 64 conversations), 2 epochs |
| Hardware | 1 × NVIDIA L4 (24 GB), 130k tokens/s, 22% MFU | 1 × NVIDIA A100-SXM4-40GB, 178k tokens/s, 48.8% MFU | 1 × NVIDIA A100-SXM4-40GB, 124k tokens/s, 36% MFU |
| Training time (incl. evaluation) | 1.52 h | 15.78 h | 0.17 h (10 min) |
| Validation loss | 1.3592 nats/token | 3.0086 nats/token (10,064 held-out sequences) | 1.4578 nats per assistant token (14,334 test conversations) |
| Bits per character | 0.4794 | 0.9461 | not measured (loss on assistant tokens only) |
| HellaSwag acc_norm (10,042 examples) | not measured | **0.3156** | **0.3178** (0.3156 before fine-tuning) |

HellaSwag is evaluated zero-shot on the 10,042 validation examples, choosing the ending with the highest mean
log-likelihood per token (`acc_norm`). With the same method, the original GPT-2 124M scores **0.2955**
(karpathy/build-nanogpt, `hellaswag.py`; 0.3114 with EleutherAI lm-evaluation-harness, a different scoring), and
random chance is **0.25**. The standard error of one accuracy on 10,042 examples is about 0.005, so the change
after fine-tuning (+0.002) is within noise: fine-tuning did not degrade what the base model learned.

### v1.0: TinyStories

![v1.0 loss with the decay phase shaded](docs/v1.0_loss.png)

The validation loss drops by 7% during the decay (shaded). Details are in the
[v1.0 release notes](docs/release_notes_v1.0.md).

### v2.0: pretraining on FineWeb-Edu

![v2.0 loss with the decay phase shaded, and HellaSwag accuracy during training](docs/v2.0_training.png)

The shaded region is the linear decay of the learning rate (from step 15,172 to 18,965): the validation loss
drops from 3.1124 at step 15,000 to 2.9988 at the end. HellaSwag during training is measured on a fixed subset of
1,000 examples (shaded band: ±1 standard error); the square is the final evaluation on all 10,042 examples. On
the subset the model reaches GPT-2 124M's 0.2955 at step 5,000 (2.6B tokens), and it rises again during the
decay. The corpus ran out at 9.944B tokens (the census from the dataset's
`token_count` column predicted 9.972B, 0.29% more), so the planned 19,073 steps were lowered to 18,965 before
training started.

### v2.1: supervised fine-tuning for chat

![v2.1 fine-tuning loss, validation loss and HellaSwag before and after fine-tuning](docs/v2.1_fine_tuning.png)

Four unused rows of the padded vocabulary become the chat tokens `<|user|>` (50257), `<|assistant|>` (50258),
`<|end|>` (50259) and `<|system|>` (50260), initialised to the mean embedding. A conversation is encoded as
`<|endoftext|><|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>…`, and the loss is computed only on the
assistant tokens (including their `<|end|>`), averaged over all assistant tokens of the 64 conversations of a step.
Conversations longer than the 1,024-token context were dropped rather than truncated: 40.5% of the 100,000 drawn,
mostly from the `smol-magpie-ultra-short` and `longalign` subsets. Training: AdamW without weight decay, peak
learning rate 1e-4, warmup over 56 steps, linear decay to 0, length-bucketed batches (6.5% padding). In the
short learning-rate comparison of the notebook (Section 4.2, 186 steps each with a full schedule), 3e-4 reached
a lower validation loss than 1e-4 (1.6395 against 1.6929; 1.7789 for 5e-5), but the full run used the default
1e-4, so v2.1 is probably not optimally tuned.

### Samples

**v1.0**, prompt *"Once upon a time"*, final step (temperature 0.8, top-k 50, cut at 200 tokens):

> Once upon a time there was a wise frog named Bob. Bob liked to play with his friends in the pond. One day, Bob's friend, a fish named Tita, asked him, "What are you doing?" Bob replied, "I'm going to wash my pond!" Tita said, "That's a good idea! I'm sure it would be fun!" …

**v2.0**, continuations of short prompts (temperature 0.8, top-k 50, seed 0; first sentences of 200 tokens). The
text is fluent and on topic, and the facts are invented: Bartolomé de las Casas did not reach Tierra del Fuego in
1492, and relativity says nothing about the Sun orbiting the Earth.

> **Photosynthesis is** the process by which plants convert chemical energy from light to energy from glucose and oxygen to make sugars, which they use for energy. Plants are also called photosynthetic organisms. The basic requirements are: light, water, carbon dioxide and nutrients. …

> **In 1492,** the Spanish explorer Bartolome de las Casas, who was given the title of conquistador of the world, was making his way from Veracruz into Tierra del Fuego. …

> **The theory of relativity** predicts that the sun, at a distance of about 500 light-years from Earth, would look like a sphere and move at a constant speed around the earth's orbit. …

**v2.0 vs v2.1** on the same questions (temperature 0.7, top-k 50, same seed for both; the base model receives
the question as plain text to continue, the fine-tuned model in the chat format). Selected from the 15 fixed
prompts of Section 6 of `notebooks/sft.ipynb`, which shows all of them in full:

| Question | v2.0 base (continuation) | v2.1 instruct |
|---|---|---|
| What is the capital of Australia? | *Republic of Australia is the smallest country in the world with a population of 2.5 million people…* (then repeats the question several times) | The capital of Australia is Canberra. |
| Name the planets of the solar system in order from the Sun. | *Identify the four planets of the solar system. Earth, Saturn, Jupiter, and Neptune. Activity: …* (turns into a classroom worksheet) | Planets of the Solar System in order from the Sun: Mercury, Venus, Earth, Mars, Jupiter. (stops at five of eight) |
| At what temperature does water boil at sea level? | *Answer: On the Kelvin scale the water boils at -273.16°C.* (repeated for every following question) | At sea level, water boilers at a temperature of approximately 273.15 degrees Celsius. **(wrong, stated with confidence: the answer is 100 °C, 373.15 K)** |
| Explain why the sky is blue. | *What is the purpose of the sky? A. It is a natural element that surrounds us. B. …* (a multiple-choice quiz) | The sky is blue because the sun, moon, and stars are all arranged in a way that reflects their light into the sky … the sun's light is often scattered by tiny particles called titanium dioxide. **(an invented explanation; the real cause is Rayleigh scattering by air molecules)** |
| I am planning a trip to Rome. → That sounds wonderful! How can I help you plan it? → What are two famous landmarks I should visit? | *Rome is a vast city. The city is about 45 miles from the sea. … the Piazza della Repubblica … the seat of the Roman emperors, the largest building in Europe.* | Just two! A Roman Forum and a Colosseum. These are the three main attractions in Rome. |

Fine-tuning changes the behaviour (the model answers, follows the format of the request and stops), not the
knowledge: correct and invented facts come in the same confident tone. A comparison with
[HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), a model of
similar size pretrained on about 2 trillion tokens, is prepared in Section 6.1 of `notebooks/sft.ipynb` but was
not run for this report.

## Model weights

The weights are distributed only as release assets, one archive per release: an exported folder with
`model.safetensors` (float32 weights only), `config.json`, `meta.json` (tokenizer and chat format), the tokenizer
files for v1.0, and a model card (`README.md`) for v2.0 and v2.1. They are independent of the training checkpoints
and not stored in git.

| Release | File | Size | SHA-256 |
|---|---|---|---|
| v1.0 | [`tinystories-30m-v1.0.zip`](https://github.com/samkiwi18/a-really-tiny-llm/releases/download/v1.0/tinystories-30m-v1.0.zip) | 110,917,986 bytes (105.8 MiB) | `b5979bb386e62f23c3edcc395928b308944a8e761a9667b29a45e1b53116e438` |
| v2.0 | [`fineweb-edu-124m-v2.0.zip`](https://github.com/samkiwi18/a-really-tiny-llm/releases/download/v2.0/fineweb-edu-124m-v2.0.zip) | 458,648,881 bytes (437.4 MiB) | `f8083790dc9159a629e2bd399ac9b2234f31d697b2b869e2db6c3b219b1cc94e` |
| v2.1 | [`fineweb-edu-124m-instruct-v2.1.zip`](https://github.com/samkiwi18/a-really-tiny-llm/releases/download/v2.1/fineweb-edu-124m-instruct-v2.1.zip) | 458,714,652 bytes (437.5 MiB) | `25deb0845acf6725fef68bfa99d1dbff2c226e2a0350973f7d33ecfdc0c945e3` |

### Download and verify

From the root of a clone of this repository, with the dependencies installed (see
[Reproducing the runs](#reproducing-the-runs)):

```bash
BASE=https://github.com/samkiwi18/a-really-tiny-llm/releases/download
curl -LO $BASE/v1.0/tinystories-30m-v1.0.zip
curl -LO $BASE/v2.0/fineweb-edu-124m-v2.0.zip
curl -LO $BASE/v2.1/fineweb-edu-124m-instruct-v2.1.zip
sha256sum -c - <<'EOF'
b5979bb386e62f23c3edcc395928b308944a8e761a9667b29a45e1b53116e438  tinystories-30m-v1.0.zip
f8083790dc9159a629e2bd399ac9b2234f31d697b2b869e2db6c3b219b1cc94e  fineweb-edu-124m-v2.0.zip
25deb0845acf6725fef68bfa99d1dbff2c226e2a0350973f7d33ecfdc0c945e3  fineweb-edu-124m-instruct-v2.1.zip
EOF
for z in *.zip; do unzip -q "$z"; done
```

### Generation from the command line

```bash
python sample.py --ckpt tinystories-30m-v1.0 --prompt "Once upon a time" --seed 0
python sample.py --ckpt fineweb-edu-124m-v2.0 --prompt "Photosynthesis is" --seed 0
python sample.py --ckpt fineweb-edu-124m-v2.0                       # interactive mode
python sample.py --ckpt fineweb-edu-124m-instruct-v2.1 --chat       # multi-turn chat
python sample.py --ckpt fineweb-edu-124m-instruct-v2.1 --chat --system "You are a concise assistant."
```

Options: `--max-new-tokens` (300), `--temperature` (0.8), `--top-k` (50, `0` disables), `--top-p` (off),
`--num-samples` (1), `--best-of` (1), `--seed` (random, printed), `--device cpu`, `--no-stream`. The prompt is prefixed with
`<|endoftext|>` as in training, and each sample stops at the first generated `<|endoftext|>`. In the interactive
modes `:help` lists the commands (`:temp X`, `:topk N|off`, `:topp P|off`, `:max N`, `:seed N`, `:quit`, …). In
`--chat` the conversation is kept between messages and, when it no longer fits in the context with room for the
reply, the oldest exchanges are dropped (the system message is kept); `:reset` clears it and `:history` shows it.

**Best-of-N.** `--best-of N` (`:best N` in the interactive modes) samples N candidates for each reply or sample and
keeps the one with the highest mean log-probability under the model (temperature 1, no top-k or top-p, including the
end-of-turn token when the reply finishes); ties go to the first candidate. The candidates are sampled one after the
other, so a reply takes about N times as long and is printed only once it is chosen; `--show-candidates`
(`:candidates on`) prints every candidate with its score. For example
`python sample.py --ckpt fineweb-edu-124m-instruct-v2.1 --chat --best-of 4`. Ranking by mean log-probability tends to
favour safe, generic or repetitive replies, so a higher N is not always better.

**Logit lens.** `--lens N` (`:lens on`, `:lens N`, `:lens off` in the interactive modes) prints, after each reply or
sample, a table with the top-1 prediction of every layer for its first N tokens (`on` = 8): the residual stream after
the embedding and after each block is decoded with the final norm and the output head, and `*` marks the token that
was generated. Because the embedding and the output head share their weights, the `emb` row mostly predicts the
current token itself. `python logit_lens.py --ckpt fineweb-edu-124m-instruct-v2.1 --chat --prompt "What is the
capital of France?" --plot lens.png` runs it once (greedy by default) and also saves a heatmap:

![Logit lens on v2.1](docs/logit_lens_v2.1.png)

### From Python

```python
from pretrained import load_model

base = load_model("fineweb-edu-124m-v2.0")
print(base.generate("Photosynthesis is", max_new_tokens=100, seed=0))

chat = load_model("fineweb-edu-124m-instruct-v2.1")
messages = [{"role": "user", "content": "Give me three tips for staying focused while studying."}]
reply = chat.chat(messages, seed=0)
messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "Explain the second one."}]
print(chat.chat(messages, seed=0))
```

`load_model` loads an unpacked folder (or a training checkpoint) on the GPU if one is available, otherwise on the
CPU. `generate(prompt, max_new_tokens=300, temperature=0.8, top_k=50, top_p=None, seed=None)` returns the prompt
followed by the generated text. `chat(messages, max_new_tokens=300, temperature=0.7, top_k=50, top_p=None,
seed=None)` takes a list of `{"role": "system"|"user"|"assistant", "content": …}` messages and returns the reply;
it is available only for the instruct model (`is_chat` is `True`). Both accept `best_of=N`, as `--best-of` above.

**Requirements on CPU.** Measured on a laptop CPU: loading v2.0 or v2.1 takes about 6 s and generating 100 tokens
about 10 s, with a peak memory of about 1.5 GB (0.7 GB for v1.0), including PyTorch itself. The GPT-2 tokenizer of
v2.0 and v2.1 is loaded by `tiktoken`, which downloads its vocabulary files (about 1.5 MB) the first time and
needs an internet connection for that; afterwards it works offline from its cache. v1.0 ships its own tokenizer.

## Reproducing the runs

Requirements: Python 3.10+, PyTorch 2.x and the packages in `requirements.txt`. Training needs a CUDA GPU; tests
and generation also run on CPU.

```bash
git clone https://github.com/samkiwi18/a-really-tiny-llm.git && cd a-really-tiny-llm
python -m venv .venv && .venv/bin/pip install torch -r requirements.txt
source .venv/bin/activate
```

Each notebook runs its whole pipeline on Google Colab and keeps data, checkpoints and logs on Google Drive under
`MyDrive/llm`; its setup cell mounts Drive, clones this repository and installs the dependencies. If a Colab
secret named `HF_TOKEN` exists, it is used for the Hugging Face Hub. Rerunning a training cell after a
disconnection resumes from the latest checkpoint, also on a different GPU type.

| Run | Notebook | GPU | Measured time |
|---|---|---|---|
| v1.0 | `notebooks/colab.ipynb` | NVIDIA L4 | 1.52 h of training |
| v2.0 | `notebooks/small.ipynb` | NVIDIA A100 (40 GB) | 17 min of data preparation (10.0M tokens/s with 12 processes, 19.9 GB of shards), 15.78 h of training |
| v2.1 | `notebooks/sft.ipynb` | NVIDIA A100 (40 GB) | under a minute of data preparation, 10 min of training (plus about 30% more for the optional learning-rate comparison) |

The same steps from the command line, for v2.0 and v2.1:

```bash
python data.py census --dir data/fineweb_edu                                   # token counts from the dataset metadata
python data.py prepare --dataset fineweb-edu --out data/fineweb_edu --run-dir runs/small   # checks the disk space first
python train.py --model small --data-dir data/fineweb_edu --run-dir runs/small
python export.py --run-dir runs/small --data-dir data/fineweb_edu --out export/small
python sft_data.py prepare --out data/smol_smoltalk
python sft.py --init export/small --data-dir data/smol_smoltalk --run-dir runs/sft
python export.py --run-dir runs/sft --data-dir data/smol_smoltalk --out export/sft
python model_card.py --export-dir export/small --run-dir runs/small --version v2.0 --name fineweb-edu-124m
python model_card.py --export-dir export/sft --run-dir runs/sft --version v2.1
python package_release.py --export-dir export/small --out dist/fineweb-edu-124m-v2.0.zip
python package_release.py --export-dir export/sft --out dist/fineweb-edu-124m-instruct-v2.1.zip
python report_figures.py --tiny runs/tiny --small runs/small --sft runs/sft --out docs
```

and for v1.0:

```bash
python data.py tokenizer --out data/tinystories --max-docs 300000
python data.py prepare --out data/tinystories
python train.py --model tiny --data-dir data/tinystories --run-dir runs/tiny
python export.py --run-dir runs/tiny --data-dir data/tinystories --out export/tiny
make release-zip                                                                # dist/tinystories-30m-v1.0.zip
```

Useful options of `train.py` and `sft.py`: `--micro-batch` (default: chosen from the GPU memory), `--halt-at-step N`
(save a checkpoint and stop, used for the short runs with a time estimate), `--stage-dir` (copy the data to a local
disk first), `--deterministic` (deterministic kernels and the math attention backend, for resumption tests),
`--peak-tflops` (for MFU on GPUs outside the built-in table of L4, A100 40/80 GB and RTX PRO 6000 Blackwell).
`train.py` also keeps the checkpoint written when the decay starts (`ckpt_decay_*.pt`), from which a longer run can
be resumed, and weights-only bf16 snapshots every `--keep-every` steps; `hellaswag.py --run-dir RUN --data-dir DATA`
evaluates them after training. Release archives are reproducible: the same files always give the same SHA-256.

### Tests

The tests run on CPU without network access, on synthetic data, and are run on every push by GitHub Actions. They
need the development requirements:

```bash
pip install -r requirements-dev.txt
python -m pytest tests                              # default suite, sequential
python -m pytest -n 4 tests                         # the same in 4 parallel processes (pytest-xdist; or: make test)
python -m pytest -n 4 tests -m "slow or not slow"   # also the slow tests (or: make test-all)
```

Tests marked `slow` (end-to-end runs with the full GPT-2 vocabulary) are excluded by default by `pytest.ini`;
the others use a reduced stand-in of the GPT-2 tokenizer with 512 ids. With `-n`, each process limits PyTorch to
two threads.

## Data and licenses

- **Code and model weights**: MIT License, see [LICENSE](LICENSE).
- **TinyStories** (v1.0) by Ronen Eldan and Yuanzhi Li:
  [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), under the
  [Community Data License Agreement – Sharing, Version 1.0](https://cdla.dev/sharing-1-0/) (CDLA-Sharing-1.0).
- **FineWeb-Edu** (v2.0, v2.1) by Hugging Face:
  [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT`, under the
  [Open Data Commons Attribution License (ODC-By) v1.0](https://opendatacommons.org/licenses/by/1-0/); its use is
  also subject to the [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
- **smol-smoltalk** (v2.1) by Hugging Face:
  [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), under the
  Apache License 2.0.
- **HellaSwag** (evaluation only): the validation split, downloaded by `hellaswag.py`.

The data is **not redistributed** in this repository or in the release archives: the scripts download it from
the Hugging Face Hub, and the tokenized shards are excluded from version control.

```bibtex
@article{eldan2023tinystories,
  title   = {TinyStories: How Small Can Language Models Be and Still Speak Coherent English?},
  author  = {Eldan, Ronen and Li, Yuanzhi},
  journal = {arXiv preprint arXiv:2305.07759},
  year    = {2023}
}
@inproceedings{penedo2024fineweb,
  title         = {The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale},
  author        = {Penedo, Guilherme and Kydl{\'\i}{\v{c}}ek, Hynek and Ben Allal, Loubna and Lozhkov, Anton and Mitchell, Margaret and Raffel, Colin and von Werra, Leandro and Wolf, Thomas},
  booktitle     = {Advances in Neural Information Processing Systems: Datasets and Benchmarks Track},
  year          = {2024},
  eprint        = {2406.17557},
  archivePrefix = {arXiv}
}
@misc{allal2025smollm2,
  title         = {SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model},
  author        = {Ben Allal, Loubna and Lozhkov, Anton and Bakouch, Elie and others},
  year          = {2025},
  eprint        = {2502.02737},
  archivePrefix = {arXiv}
}
@inproceedings{zellers2019hellaswag,
  title     = {HellaSwag: Can a Machine Really Finish Your Sentence?},
  author    = {Zellers, Rowan and Holtzman, Ari and Bisk, Yonatan and Farhadi, Ali and Choi, Yejin},
  booktitle = {Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  year      = {2019}
}
```

## Limitations

- **v1.0 tiny** writes simple children's stories in the style of TinyStories and nothing else: it has a vocabulary
  of 8,192 tokens trained on that corpus, no knowledge of the world, and loses coherence after a few paragraphs
  (characters change names, events contradict each other).
- **v2.0 small** is a base model: it continues text, it does not answer questions or follow instructions. With
  124M parameters and 10B tokens its knowledge is shallow: the continuations are fluent and on topic but often
  factually wrong, with invented names, dates, numbers and references, and they drift into repetition or into the
  format of web pages (quizzes, worksheets, lists of questions).
- **v2.1 instruct** follows the chat format and answers in the register of an assistant, but its knowledge is that
  of v2.0: it often gives wrong answers and invents facts in the same confident tone as correct ones (see the
  samples above). It was fine-tuned on example conversations only, with no preference optimisation (RLHF, DPO) and
  no safety training, so it can produce biased, offensive or harmful text and follows instructions inconsistently.
  Its context is 1,024 tokens for the whole conversation, and conversations longer than that (40% of those drawn)
  were excluded from fine-tuning, so it has seen few long answers. Its learning rate was not tuned (see above).
- **All models** are English only and reflect the content and biases of their training data. The evaluation is
  limited to validation loss, bits per character and zero-shot HellaSwag, with no human evaluation of the answers.
  Each run uses a single seed. Do not rely on their output.

## Repository layout

- `model.py` — `ModelConfig`, the `tiny` and `small` presets, the `GPT` model (KV cache, top-k/top-p sampling,
  masking of padded vocabulary rows) and `add_tokens` for the chat tokens.
- `logit_lens.py` — logit lens: per-layer predictions as a table (used by `--lens`) or a heatmap.
- `data.py` — byte-level BPE (v1.0), the GPT-2 tokenizer through `tiktoken`, tokenization into resumable `uint16`
  shards, staging to local disk and batch loaders with a resumable position; `fineweb.py` — parallel preparation of
  FineWeb-Edu with background copies to Drive; `space.py` — disk space check.
- `train.py` — pretraining loop, logging, evaluation, checkpoints, snapshots and duration estimate.
- `chat.py` — chat format and loss mask; `sft_data.py` — smol-smoltalk preparation and length-bucketed loader;
  `sft.py` — supervised fine-tuning.
- `hellaswag.py` — HellaSwag evaluation, also after training on snapshots.
- `sample.py` — streaming generation, interactive mode, chat and checkpoint comparison; `pretrained.py` —
  `load_model`, `generate` and `chat` from Python.
- `export.py` — weights-only export; `model_card.py` — model cards from the logs; `package_release.py` —
  reproducible release archives and checksums; `plot.py`, `report_figures.py` — figures from the logs.
- `notebooks/` — the three reports; `docs/` — figures and release notes; `tests/` — unit tests.

## Acknowledgements

This project was written with the help of Claude (Anthropic), an AI assistant, which was used for writing and
reviewing code, tests, notebooks and documentation. The datasets are the work of their authors, cited above; the
evaluation method for HellaSwag and the GPT-2 reference values follow Andrej Karpathy's build-nanogpt.
