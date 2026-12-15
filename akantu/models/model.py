import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from akantu.models.config import AkantuConfig
from akantu.models.embeddings import TokenEmbedding
from akantu.models.transformer import Transformer


class AkantuModel(nn.Module):
    def __init__(self, cfg: AkantuConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = TokenEmbedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.transformer = Transformer(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Residual projections ziragabanywa kugira ngo training ihamye (GPT-2 style)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied weights zibarwa rimwe

    def forward(self, ids, targets=None, caches=None, use_cache: bool = False):
        B, T = ids.shape
        start_pos = caches[0][0].size(2) if caches else 0
        if start_pos + T > self.cfg.block_size:
            raise ValueError(f"{start_pos + T} tokens > block_size {self.cfg.block_size}")

        x = self.drop(self.tok_emb(ids))
        x, new_caches = self.transformer(x, caches, start_pos, use_cache)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:  # -100 = ntibarwa muri loss (izakoreshwa muri SFT)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, ids, max_new_tokens: int, temperature: float = 0.0,
                 top_k: int | None = None, eos_id: int | None = None):
        was_training = self.training
        self.eval()
        out, inp, caches = ids, ids, None
        for _ in range(max_new_tokens):
            if out.size(1) > self.cfg.block_size:
                break
            logits, _, caches = self(inp, caches=caches, use_cache=True)
            nxt = logits[:, -1, :]
            if temperature <= 0:
                nxt = nxt.argmax(-1, keepdim=True)
            else:
                nxt = nxt / temperature
                if top_k:
                    v, _ = torch.topk(nxt, min(top_k, nxt.size(-1)))
                    nxt = nxt.masked_fill(nxt < v[:, [-1]], float("-inf"))
                nxt = torch.multinomial(F.softmax(nxt, dim=-1), 1)
            out = torch.cat([out, nxt], dim=1)
            inp = nxt
            if eos_id is not None and (nxt == eos_id).all():
                break
        self.train(was_training)
        return out
