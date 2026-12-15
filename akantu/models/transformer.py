import torch
import torch.nn as nn
import torch.nn.functional as F

from akantu.models.attention import CausalSelfAttention


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = ((int(8 * cfg.n_embd / 3) + 63) // 64) * 64
        self.w_gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cache=None, start_pos: int = 0, use_cache: bool = False):
        a, new_cache = self.attn(self.norm1(x), cache, start_pos, use_cache)
        x = x + self.drop(a)
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.n_embd, cfg.norm_eps)

    def forward(self, x, caches=None, start_pos: int = 0, use_cache: bool = False):
        new_caches = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, caches[i] if caches else None, start_pos, use_cache)
            new_caches.append(c)
        return self.norm_f(x), (new_caches if use_cache else None)
