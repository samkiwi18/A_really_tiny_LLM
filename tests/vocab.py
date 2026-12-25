from data import OFFLINE_MINI_VOCAB
from model import get_config

MINI_PADDED = 576
MINI = {"vocab_size": MINI_PADDED, "real_vocab_size": OFFLINE_MINI_VOCAB}
MINI_OVERRIDE = [f"vocab_size={MINI_PADDED}", f"real_vocab_size={OFFLINE_MINI_VOCAB}"]
MINI_EOT = OFFLINE_MINI_VOCAB - 1


def small_config(full: bool = False, **overrides):
    return get_config("small", **({} if full else MINI), **overrides)
