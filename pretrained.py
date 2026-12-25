"""Load an exported model folder and generate text from Python."""
import random
from pathlib import Path

from sample import Settings, generate_one, load_tokenizer, make_generator, pick_device
from sample import load_model as load_weights


class PretrainedModel:
    def __init__(self, model, tokenizer, device: str, dtype, info: dict):
        self.model, self.tokenizer, self.device, self.dtype, self.info = model, tokenizer, device, dtype, info

    def generate(self, prompt: str = "Once upon a time", max_new_tokens: int = 300, temperature: float = 0.8,
                 top_k: int | None = 50, top_p: float | None = None, seed: int | None = None) -> str:
        seed = random.randrange(2 ** 31) if seed is None else seed
        s = Settings(max_new_tokens, temperature, top_k, top_p, 1, seed)
        ids = generate_one(self.model, self.tokenizer, prompt, s, make_generator(self.device, seed),
                           self.device, self.dtype)
        return prompt + self.tokenizer.decode(ids)

    __call__ = generate


def load_model(path: str | Path, device: str = "auto") -> PretrainedModel:
    """Load an exported folder (model.safetensors, config.json, tokenizer files) or a training checkpoint."""
    device, dtype = pick_device(device)
    model, _, info = load_weights(path, device)
    return PretrainedModel(model, load_tokenizer(None, info), device, dtype, info)


TinyStoriesModel = PretrainedModel

