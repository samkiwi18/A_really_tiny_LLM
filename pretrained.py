"""Load an exported model folder and generate text from Python."""
import random
from pathlib import Path

from sample import Settings, chat_reply, generate_one, load_tokenizer, make_generator, pick_device
from sample import load_model as load_weights


class PretrainedModel:
    def __init__(self, model, tokenizer, device: str, dtype, info: dict):
        self.model, self.tokenizer, self.device, self.dtype, self.info = model, tokenizer, device, dtype, info

    def generate(self, prompt: str = "Once upon a time", max_new_tokens: int = 300, temperature: float = 0.8,
                 top_k: int | None = 50, top_p: float | None = None, seed: int | None = None,
                 best_of: int = 1) -> str:
        seed = random.randrange(2 ** 31) if seed is None else seed
        s = Settings(max_new_tokens, temperature, top_k, top_p, 1, seed, max(1, best_of))
        ids = generate_one(self.model, self.tokenizer, prompt, s, make_generator(self.device, seed),
                           self.device, self.dtype)
        return prompt + self.tokenizer.decode(ids)

    __call__ = generate

    @property
    def is_chat(self) -> bool:
        return self.tokenizer.chat is not None

    def chat(self, messages: list[dict], max_new_tokens: int = 300, temperature: float = 0.7,
             top_k: int | None = 50, top_p: float | None = None, seed: int | None = None, best_of: int = 1) -> str:
        """The assistant's reply to a conversation, a list of {"role": "system"|"user"|"assistant", "content": str}
        ending with a user message. The oldest exchanges are dropped if the conversation exceeds the context.
        With best_of > 1, the most likely of best_of sampled replies."""
        if not self.is_chat:
            raise ValueError("this model has no chat format: use generate(), or a fine-tuned model")
        seed = random.randrange(2 ** 31) if seed is None else seed
        s = Settings(max_new_tokens, temperature, top_k, top_p, 1, seed, max(1, best_of))
        reply, _ = chat_reply(self.model, self.tokenizer, list(messages), s, make_generator(self.device, seed),
                              self.device, self.dtype)
        return reply


def load_model(path: str | Path, device: str = "auto") -> PretrainedModel:
    """Load an exported folder (model.safetensors, config.json, tokenizer files) or a training checkpoint."""
    device, dtype = pick_device(device)
    model, _, info = load_weights(path, device)
    return PretrainedModel(model, load_tokenizer(None, info), device, dtype, info)


TinyStoriesModel = PretrainedModel

