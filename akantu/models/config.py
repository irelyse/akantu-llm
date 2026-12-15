from dataclasses import dataclass, asdict
import yaml


@dataclass
class AkantuConfig:
    vocab_size: int = 32000
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("head_dim must be even (needed for RoPE)")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def approx_params(self) -> int:
        # ~12*L*d^2 (attention + MLP) + embeddings
        return 12 * self.n_layer * self.n_embd ** 2 + self.vocab_size * self.n_embd

    @classmethod
    def from_yaml(cls, path: str) -> "AkantuConfig":
        with open(path, encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))

    def to_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f)


PRESETS = {
    "tiny":  AkantuConfig(vocab_size=1000,  block_size=128,  n_layer=6,  n_head=8,  n_embd=512),   # ~20M
    "small": AkantuConfig(vocab_size=32000, block_size=512,  n_layer=8,  n_head=8,  n_embd=512),   # ~41M
    "base":  AkantuConfig(vocab_size=32000, block_size=1024, n_layer=12, n_head=12, n_embd=768),   # ~110M
}
