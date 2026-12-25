import os
import socket

import pytest

os.environ["LLM_OFFLINE_GPT2"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

_connect = socket.socket.connect


def _guarded_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6):
        raise RuntimeError(f"tests must not use the network (tried to connect to {address})")
    return _connect(self, address)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
