import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_card

MODEL = dict(vocab_size=50304, real_vocab_size=50257, block_size=1024, n_layer=12, n_head=12, d_model=768,
             mlp_hidden=2048)


def test_base_model_card(tmp_path):
    exp, run = tmp_path / "export", tmp_path / "run"
    exp.mkdir(), run.mkdir()
    (exp / "config.json").write_text(json.dumps({"model": MODEL, "step": 18965, "tokens": 9943121920,
                                                 "tokenizer": "gpt2", "eot_id": 50256}))
    train = dict(batch_tokens=524288, beta1=0.9, beta2=0.95, weight_decay=0.1, lr=6e-4, warmup_steps=715,
                 final_lr=0.0, grad_clip=1.0)
    (run / "config.json").write_text(json.dumps({"train": train, "max_steps": 18965, "decay_start": 15172,
                                                 "device": "NVIDIA A100-SXM4-40GB"}))
    (run / "final.json").write_text(json.dumps({"val_loss_full": 3.0086, "bpc_full": 0.9461, "val_sequences": 10064,
                                                "hellaswag": {"n": 10042, "acc": 0.2943, "acc_norm": 0.3156}}))
    (run / "train.csv").write_text("step,elapsed_s\n1,5.0\n18965,56814.3\n")
    model_card.main(["--export-dir", str(exp), "--run-dir", str(run), "--version", "v2.0",
                     "--name", "fineweb-edu-124m"])
    text = (exp / "README.md").read_text()
    assert text.startswith("# fineweb-edu-124m v2.0\n")
    assert "123,587,328" in text and "18,965 steps" in text and "15.8 h" in text
    assert "0.9461 bits per character" in text and "0.3156; GPT-2 124M: 0.2955" in text
    assert "Common Crawl Terms of Use" in text and "smol-smoltalk" not in text and "<|end|>" not in text
    assert model_card.REPO in text and "branch" not in text
