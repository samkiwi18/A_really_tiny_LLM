"""Write the model card (README.md) of an exported model from the logs of its pretraining or fine-tuning run."""
import argparse
import csv
import json
from pathlib import Path

from hellaswag import RANDOM_CHANCE, REFERENCES

REPO = "https://github.com/samkiwi18/A_really_tiny_LLM"

BASE_LIMITATIONS = """- **Small model.** 124M parameters trained on 10B tokens: its knowledge is shallow and its reasoning
  unreliable. Its continuations are fluent but often factually wrong, and it invents names, dates, numbers and
  references. Do not rely on its output.
- **Not an assistant.** It continues text; it does not follow instructions or answer questions reliably (the
  fine-tuned v2.1 model does so better, within the same limits).
- **English only.** FineWeb-Edu is an English corpus of educational web pages, filtered by a classifier; the
  model reflects its topics, style and biases, and can produce biased or offensive text.
- **Short context.** 1,024 tokens.
- **Evaluation.** Validation loss and bits per character on held-out FineWeb-Edu documents and zero-shot
  HellaSwag; no other benchmark."""

LIMITATIONS = """- **Small model.** 124M parameters, pretrained on 10B tokens: its knowledge is shallow and its reasoning
  unreliable. It often gives wrong answers and invents facts, names, numbers and references, in the same
  confident tone as correct ones. Do not rely on its output.
- **English only.** Both the pretraining data and the fine-tuning conversations are in English.
- **No preference or safety training.** The model was fine-tuned on example conversations only (no RLHF, DPO or
  safety filtering); it can produce biased, offensive or harmful text, and follows instructions inconsistently.
- **Short context.** 1,024 tokens for the whole conversation; the oldest exchanges are dropped when it is longer.
- **Evaluation.** Validation loss on held-out conversations of the same dataset and zero-shot HellaSwag; no human
  evaluation of the answers."""


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def n_parameters(m: dict) -> int:
    return m["vocab_size"] * m["d_model"] + m["n_layer"] * (4 * m["d_model"] ** 2 + 3 * m["d_model"] *
                                                            m["mlp_hidden"] + 2 * m["d_model"]) + m["d_model"]


def architecture(m: dict) -> str:
    return (f"| architecture | {m['n_layer']} pre-norm blocks, width {m['d_model']}, {m['n_head']} heads, RMSNorm, "
            f"RoPE, SwiGLU ({m['mlp_hidden']}), no biases, tied embeddings |")


def last_elapsed(run_dir: Path) -> float | None:
    if not (run_dir / "train.csv").exists():
        return None
    with open(run_dir / "train.csv") as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1]["elapsed_s"]) if rows else None


def licenses(fine_tuning: bool) -> list[str]:
    text = ("Code and weights: MIT. Pretraining data: FineWeb-Edu (ODC-By 1.0); its use is also subject to the Common "
            "Crawl Terms of Use.")
    if fine_tuning:
        text += " Fine-tuning data: smol-smoltalk (Apache-2.0)."
    return ["## Licenses", "", text + " The data is not redistributed with the model.", ""]


def base_card(export_dir, run_dir, version: str, name: str) -> str:
    export_dir, run_dir = Path(export_dir), Path(run_dir)
    exp, run = read_json(export_dir / "config.json"), read_json(run_dir / "config.json")
    final = read_json(run_dir / "final.json") if (run_dir / "final.json").exists() else {}
    m, tr = exp["model"], run["train"]
    n_params = n_parameters(m)
    elapsed = last_elapsed(run_dir)
    lines = [
        f"# {name} {version}",
        "",
        f"A {n_params / 1e6:.0f}M-parameter decoder-only Transformer pretrained from scratch on FineWeb-Edu sample-10BT "
        f"({exp['tokens'] / 1e9:.2f}B tokens, {exp['step']:,} steps). It is a base model that continues text, and a "
        "small research model: read the limitations before using it.",
        "",
        "## Model",
        "",
        "| | |",
        "|---|---|",
        architecture(m),
        f"| parameters | {n_params:,} |",
        f"| context | {m['block_size']:,} tokens |",
        f"| tokenizer | GPT-2 (tiktoken), {m['real_vocab_size']:,} tokens; {m['vocab_size']:,} embedding rows, the "
        "padding rows masked out |",
        f"| weights | `model.safetensors`, float32, step {exp['step']:,} |",
        "",
        "## Training",
        "",
        "| | |",
        "|---|---|",
        f"| data | FineWeb-Edu sample-10BT, about one epoch; the first 10,000 documents of the first parquet file held "
        "out for validation |",
        f"| batch | {tr['batch_tokens']:,} tokens ({tr['batch_tokens'] // m['block_size']} sequences of "
        f"{m['block_size']:,}) |",
        f"| schedule | {run['max_steps']:,} steps, AdamW ({tr['beta1']}, {tr['beta2']}), weight decay {tr['weight_decay']} "
        f"on matrices, peak learning rate {tr['lr']:g}, warmup {tr['warmup_steps']} steps, constant until step "
        f"{run['decay_start']:,}, linear decay to {tr['final_lr']:g}, gradient clipping {tr['grad_clip']} |",
    ]
    if elapsed:
        lines.append(f"| hardware and time | one {run['device']}, {elapsed / 3600:.1f} h including evaluation |")
    lines += ["", "## Evaluation", "", "| | |", "|---|---|"]
    if final:
        lines.append(f"| validation loss | {final['val_loss_full']:.4f} nats per token, "
                     f"{final['bpc_full']:.4f} bits per character, on {final['val_sequences']:,} held-out sequences of "
                     f"{m['block_size']:,} tokens |")
        if "hellaswag" in final:
            h = final["hellaswag"]
            lines.append(f"| HellaSwag acc_norm (zero-shot, {h['n']:,} validation examples) | {h['acc_norm']:.4f}; "
                         f"GPT-2 124M: {REFERENCES[0]['acc_norm']} with the same scoring; chance: {RANDOM_CHANCE} |")
    lines += [
        "",
        "## Usage",
        "",
        f"With the code of the repository ({REPO}), from Python:",
        "",
        "```python",
        "import pretrained",
        f"lm = pretrained.load_model(\"{name}-{version}\")",
        "print(lm.generate(\"Photosynthesis is\", max_new_tokens=100, seed=0))",
        "```",
        "",
        f"or from the command line: `python sample.py --ckpt {name}-{version} --prompt \"Photosynthesis is\"`.",
        "",
        "## Limitations",
        "",
        BASE_LIMITATIONS,
        "",
    ]
    return "\n".join(lines + licenses(False))


def card(export_dir, run_dir, version: str, name: str) -> str:
    export_dir, run_dir = Path(export_dir), Path(run_dir)
    exp, run = read_json(export_dir / "config.json"), read_json(run_dir / "config.json")
    if "chat" not in exp:
        return base_card(export_dir, run_dir, version, name)
    final = read_json(run_dir / "final.json") if (run_dir / "final.json").exists() else {}
    m, tr, data = exp["model"], run["train"], run["data"]
    init = tr["init_info"]
    n_params = n_parameters(m)
    tokens = {k: v[1] for k, v in exp["chat"]["tokens"].items()}
    hs = {}
    if (run_dir / "hellaswag.csv").exists():
        with open(run_dir / "hellaswag.csv") as f:
            hs = {r["model"]: r for r in csv.DictReader(f)}
    t, v = data["train"], data["val"]
    lines = [
        f"# {name} {version}",
        "",
        f"A {n_params / 1e6:.0f}M-parameter decoder-only Transformer trained from scratch: pretrained on FineWeb-Edu "
        f"sample-10BT ({init['tokens'] / 1e9:.2f}B tokens, {init['step']:,} steps), then fine-tuned to follow a chat "
        f"format on {t['kept']:,} conversations from HuggingFaceTB/smol-smoltalk. It is a small research model: "
        "read the limitations before using it.",
        "",
        "## Model",
        "",
        "| | |",
        "|---|---|",
        architecture(m),
        f"| parameters | {n_params:,} |",
        f"| context | {m['block_size']:,} tokens |",
        f"| tokenizer | GPT-2 (tiktoken), {exp['eot_id'] + 1:,} tokens plus {len(tokens)} chat tokens; "
        f"{m['vocab_size']:,} embedding rows |",
        f"| weights | `model.safetensors`, float32, step {exp['step']:,} of fine-tuning |",
        "",
        "## Chat format",
        "",
        "Each conversation starts with `<|endoftext|>`; every message is a role token, the text and `<|end|>`:",
        "",
        "```",
        "<|endoftext|><|system|>optional system message<|end|><|user|>question<|end|><|assistant|>answer<|end|>",
        "```",
        "",
        "Token ids: " + ", ".join(f"`{exp['chat']['tokens'][k][0]}` = {i}" for k, i in tokens.items()) + ". "
        "A reply is generated after `<|assistant|>` and ends at `<|end|>`.",
        "",
        "## Fine-tuning",
        "",
        "| | |",
        "|---|---|",
        f"| data | smol-smoltalk train split: {t['selected']:,} conversations drawn at random (seed {tr['seed']}), "
        f"{t['kept']:,} kept; {t['dropped_long']:,} longer than the context and {t['dropped_invalid']:,} malformed "
        f"dropped; {t['with_system_kept']:,} with a system message |",
        f"| loss | cross-entropy on the assistant tokens only (including `<|end|>`), averaged over the "
        f"{t['target_tokens']:,} assistant tokens per epoch |",
        f"| schedule | {run['max_steps']:,} steps of {tr['batch_size']} conversations "
        f"({run['max_steps'] / run['steps_per_epoch']:.2f} epochs), AdamW ({tr['beta1']}, {tr['beta2']}), no "
        f"weight decay, peak learning rate {tr['lr']:g}, warmup {run['warmup_steps']} steps, linear decay to "
        f"{tr['final_lr']:g}, gradient clipping {tr['grad_clip']} |",
        f"| initialisation | `{init['name']}` (pretraining step {init['step']:,}); the chat-token embeddings start at "
        "the mean of the existing embeddings |",
        "",
        "## Evaluation",
        "",
        "| | |",
        "|---|---|",
    ]
    if final:
        lines.append(f"| validation loss | {final['val_loss_full']:.4f} nats per assistant token, on the "
                     f"{final['val_conversations']:,} kept conversations of the smol-smoltalk test split |")
    if "base" in hs and "sft" in hs:
        b, s = hs["base"], hs["sft"]
        lines.append(f"| HellaSwag acc_norm (zero-shot, {int(s['n']):,} validation examples) | "
                     f"{float(s['acc_norm']):.4f} after fine-tuning, {float(b['acc_norm']):.4f} before; "
                     f"GPT-2 124M: {REFERENCES[0]['acc_norm']} with the same scoring; chance: {RANDOM_CHANCE} |")
    lines += [
        "",
        "## Usage",
        "",
        f"With the code of the repository ({REPO}), from Python:",
        "",
        "```python",
        "import pretrained",
        f"lm = pretrained.load_model(\"{name}-{version}\")",
        "print(lm.chat([{\"role\": \"user\", \"content\": \"What is photosynthesis?\"}], seed=0))",
        "```",
        "",
        f"or as an interactive chat: `python sample.py --ckpt {name}-{version} --chat`.",
        "",
        "## Limitations",
        "",
        LIMITATIONS,
        "",
    ]
    return "\n".join(lines + licenses(True))


def main(argv=None):
    p = argparse.ArgumentParser(description="Write README.md (model card) into an exported model folder")
    p.add_argument("--export-dir", required=True)
    p.add_argument("--run-dir", required=True, help="the pretraining run of a base model, the fine-tuning run of a "
                                                    "chat model")
    p.add_argument("--version", default="v2.1")
    p.add_argument("--name", default="fineweb-edu-124m-instruct")
    a = p.parse_args(argv)
    out = Path(a.export_dir) / "README.md"
    out.write_text(card(a.export_dir, a.run_dir, a.version, a.name))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
