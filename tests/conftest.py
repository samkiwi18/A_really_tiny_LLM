import os
import socket

import pytest

os.environ["LLM_OFFLINE_GPT2"] = "mini"
os.environ["HF_HUB_OFFLINE"] = "1"
if os.environ.get("PYTEST_XDIST_WORKER"):
    import torch
    torch.set_num_threads(2)

_connect = socket.socket.connect


def _guarded_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        raise RuntimeError(f"tests must not use the network (tried to connect to {address})")
    return _connect(self, address)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)


@pytest.fixture
def full_gpt2(monkeypatch):
    """The offline stand-in with the GPT-2 vocabulary size and ids (50,257 ids, <|endoftext|> = 50256)."""
    monkeypatch.setenv("LLM_OFFLINE_GPT2", "1")


@pytest.fixture(autouse=True)
def no_figures(request, monkeypatch):
    """train.py draws the training curves at the end of each run; tests skip it, except test_plot.py."""
    if request.module.__name__ != "test_plot":
        import plot
        monkeypatch.setattr(plot, "plot_run", lambda *a, **k: None)
