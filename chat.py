"""Chat format for supervised fine-tuning: special tokens taken from the padded vocabulary of the GPT-2 model."""
from dataclasses import dataclass

IGNORE_INDEX = -1
SPECIAL = {"user": "<|user|>", "assistant": "<|assistant|>", "end": "<|end|>", "system": "<|system|>"}
ROLES = ("system", "user", "assistant")


@dataclass(frozen=True)
class ChatFormat:
    tokens: dict
    eot_id: int

    @classmethod
    def gpt2(cls, eot_id: int = 50256) -> "ChatFormat":
        """The chat tokens take the first padded rows after the vocabulary, which ends with <|endoftext|>:
        ids 50257-50260 for GPT-2."""
        return cls({name: (text, eot_id + 1 + k) for k, (name, text) in enumerate(SPECIAL.items())}, eot_id)

    @classmethod
    def from_meta(cls, meta: dict) -> "ChatFormat | None":
        chat = meta.get("chat")
        if not chat:
            return None
        return cls({name: (text, int(i)) for name, (text, i) in chat["tokens"].items()}, int(meta["eot_id"]))

    def to_meta(self) -> dict:
        return {"tokens": {name: [text, i] for name, (text, i) in self.tokens.items()},
                "real_vocab_size": self.real_vocab_size}

    def id(self, name: str) -> int:
        return self.tokens[name][1]

    @property
    def end_id(self) -> int:
        return self.id("end")

    @property
    def has_system(self) -> bool:
        return "system" in self.tokens

    @property
    def special(self) -> dict[int, str]:
        return {i: text for text, i in self.tokens.values()}

    @property
    def real_vocab_size(self) -> int:
        return max(i for _, i in self.tokens.values()) + 1

    def check(self, messages: list[dict]):
        if not messages:
            raise ValueError("empty conversation")
        for k, m in enumerate(messages):
            role = m.get("role")
            if role not in ROLES:
                raise ValueError(f"message {k}: unknown role {role!r}")
            if role == "system" and (not self.has_system or k != 0):
                raise ValueError("a system message is allowed only first, and only in a format with <|system|>")
            if not isinstance(m.get("content"), str):
                raise ValueError(f"message {k}: content must be a string")

    def render(self, tok, messages: list[dict]) -> tuple[list[int], list[bool]]:
        """Token ids of a conversation and, for each id, whether it is a training target: the content of the
        assistant messages and their closing <|end|>."""
        self.check(messages)
        return self.assemble(messages, tok.encode_batch([m["content"] for m in messages]))

    def assemble(self, messages: list[dict], contents: list[list[int]]) -> tuple[list[int], list[bool]]:
        ids, target = [self.eot_id], [False]
        for m, content in zip(messages, contents):
            trained = m["role"] == "assistant"
            ids += [self.id(m["role"])] + content + [self.end_id]
            target += [False] + [trained] * (len(content) + 1)
        return ids, target

    def prompt(self, tok, messages: list[dict]) -> list[int]:
        """Token ids that ask for the next assistant message."""
        if messages and messages[-1]["role"] == "assistant":
            raise ValueError("the last message must not be an assistant message")
        return self.render(tok, messages)[0] + [self.id("assistant")]


def labels(ids: list[int], target: list[bool]) -> tuple[list[int], list[int]]:
    """Inputs and next-token labels, with IGNORE_INDEX where the next token is not a target."""
    return ids[:-1], [t if m else IGNORE_INDEX for t, m in zip(ids[1:], target[1:])]


def segments(tok, ids, target) -> list[tuple[str, bool]]:
    """Decoded runs of consecutive tokens with the same target flag, to show the loss mask."""
    out, run, flag = [], [], None
    for i, t in zip(ids, target):
        if run and bool(t) != flag:
            out.append((tok.decode(run), flag))
            run = []
        run.append(int(i))
        flag = bool(t)
    if run:
        out.append((tok.decode(run), flag))
    return out


def fit_context(fmt: ChatFormat, tok, messages: list[dict], budget: int) -> tuple[list[dict], int]:
    """Drop the oldest exchanges (a user message and the replies after it) until the prompt for the next reply
    fits in `budget` tokens. A leading system message is kept. Returns the kept messages and how many were dropped."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    rest, dropped = list(messages[len(system):]), 0
    while len(fmt.prompt(tok, system + rest)) > budget:
        k = 1
        while k < len(rest) and rest[k]["role"] != "user":
            k += 1
        if k >= len(rest):
            raise ValueError(f"the last message does not fit in the context ({budget} tokens for the prompt)")
        rest, dropped = rest[k:], dropped + k
    return system + rest, dropped
