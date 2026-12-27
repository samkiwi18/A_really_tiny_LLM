import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_card
import pretrained
import sft
from export import export
from package_release import package
from sample import Settings, chat_reply, chat_repl, generate_from, load_model, load_tokenizer, main as sample_main
from sample import make_generator
from test_sft import args, build_env
from test_sft_data import build_smol


@pytest.fixture(scope="module")
def sft_run(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        env = build_env(False, build_smol(tmp_path_factory.mktemp("chat"), mp))
        run = env["tmp"] / "run"
        sft.main(args(env, run))
        yield {**env, "run": run}


def test_chat_reply_uses_the_template_and_stops(sft_run):
    model, cfg, info = load_model(sft_run["run"])
    tok = load_tokenizer(None, info)
    fmt = tok.chat
    assert fmt is not None and cfg.real_vocab_size == fmt.real_vocab_size
    messages = [{"role": "user", "content": "What is the sun?"}]
    s = Settings(max_new_tokens=20, temperature=1.0, top_k=None, seed=3)
    reply, kept = chat_reply(model, tok, messages, s, make_generator("cpu", 3), "cpu")
    ids = generate_from(model, tok, fmt.prompt(tok, messages), s, make_generator("cpu", 3), "cpu",
                        stop=set(fmt.special) | {fmt.eot_id})
    assert reply == tok.decode(ids) and kept == messages
    assert not set(ids) & (set(fmt.special) | {fmt.eot_id}) and all(i < fmt.real_vocab_size for i in ids)


def test_chat_repl_history_reset_and_trimming(sft_run):
    model, _, info = load_model(sft_run["run"])
    tok = load_tokenizer(None, info)
    long = " ".join(["the quick river"] * 12)
    lines = iter([":max 30", "Hello there", ":history", ":reset", ":history", long, long, long, ":history",
                  ":quit"])
    out = io.StringIO()
    history = chat_repl(model, tok, Settings(seed=1), "cpu", None, system="Be brief.",
                        read=lambda _: next(lines), out=out)
    text = out.getvalue()
    assert "[user] Hello there" in text and "conversation cleared" in text
    assert text.count("[system] Be brief.") == 3
    assert "oldest messages dropped to fit the context" in text
    assert history[0] == {"role": "system", "content": "Be brief."} and history[-1]["role"] == "assistant"
    assert len(tok.chat.prompt(tok, history[:-1])) <= model.cfg.block_size - 30


def test_chat_best_of_n(sft_run):
    model, _, info = load_model(sft_run["run"])
    tok = load_tokenizer(None, info)
    fmt = tok.chat
    messages = [{"role": "user", "content": "What is the sun?"}]
    s = Settings(max_new_tokens=20, temperature=1.0, top_k=None, seed=3, best_of=3)
    out = io.StringIO()
    reply, kept = chat_reply(model, tok, messages, s, make_generator("cpu", 3), "cpu", out=out)
    ids = generate_from(model, tok, fmt.prompt(tok, messages), s, make_generator("cpu", 3), "cpu",
                        stop=set(fmt.special) | {fmt.eot_id})
    assert reply == tok.decode(ids) == out.getvalue() and kept == messages
    long = " ".join(["the quick river"] * 12)
    lines = iter([":best 2", long, long, long, ":quit"])
    out = io.StringIO()
    history = chat_repl(model, tok, Settings(seed=1, max_new_tokens=30), "cpu", None,
                        read=lambda _: next(lines), out=out)
    assert "[sampling 2 candidates]" in out.getvalue()
    assert "oldest messages dropped to fit the context" in out.getvalue()
    assert len(tok.chat.prompt(tok, history[:-1])) <= model.cfg.block_size - 30


def test_export_card_release_and_pretrained_chat(sft_run, tmp_path):
    folder = export(sft_run["run"], None, tmp_path / "export")
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["chat"] == json.loads((sft_run["data"] / "meta.json").read_text())["chat"] and "splits" not in meta
    model_card.main(["--export-dir", str(folder), "--run-dir", str(sft_run["run"])])
    card = (folder / "README.md").read_text()
    final = json.loads((sft_run["run"] / "final.json").read_text())
    data = json.loads((sft_run["data"] / "meta.json").read_text())["splits"]["train"]
    assert f"{final['val_loss_full']:.4f}" in card and f"{data['kept']:,} conversations" in card
    assert "invents facts" in card and "English only" in card and "<|assistant|>" in card
    zip_a, sha_a = package(folder, tmp_path / "dist" / "fineweb-edu-124m-instruct-v2.1.zip")
    _, sha_b = package(folder, tmp_path / "again" / "fineweb-edu-124m-instruct-v2.1.zip")
    assert sha_a == sha_b
    with zipfile.ZipFile(zip_a) as z:
        assert sorted(n.split("/", 1)[1] for n in z.namelist()) == ["README.md", "config.json", "meta.json",
                                                                    "model.safetensors"]
        z.extractall(tmp_path / "unzipped")
    lm = pretrained.load_model(tmp_path / "unzipped" / "fineweb-edu-124m-instruct-v2.1", device="cpu")
    assert lm.is_chat
    messages = [{"role": "user", "content": "Name a river."}]
    reply = lm.chat(messages, max_new_tokens=15, seed=4)
    model, _, info = load_model(sft_run["run"])
    ref, _ = chat_reply(model, load_tokenizer(None, info), messages, Settings(15, 0.7, 50, None, 1, 4),
                        make_generator("cpu", 4), "cpu")
    assert reply == ref == lm.chat(messages, max_new_tokens=15, seed=4)
    with pytest.raises(ValueError, match="assistant"):
        lm.chat(messages + [{"role": "assistant", "content": "x"}])


def test_base_model_has_no_chat(sft_run, tmp_path):
    base = export(sft_run["init"], sft_run["pre_data"], tmp_path / "base")
    lm = pretrained.load_model(base, device="cpu")
    assert not lm.is_chat
    with pytest.raises(ValueError, match="no chat format"):
        lm.chat([{"role": "user", "content": "hi"}])
    with pytest.raises(SystemExit, match="--chat needs a fine-tuned model"):
        sample_main(["--ckpt", str(base), "--chat", "--device", "cpu"])


def test_chat_lens(sft_run):
    model, _, info = load_model(sft_run["run"])
    tok = load_tokenizer(None, info)
    lines = iter([":lens 3", "What is the sun?", ":lens off", "And the moon?", ":quit"])
    out = io.StringIO()
    chat_repl(model, tok, Settings(seed=2, max_new_tokens=10), "cpu", None, read=lambda _: next(lines), out=out)
    assert out.getvalue().count("logit lens: top-1 prediction of each layer") == 1
