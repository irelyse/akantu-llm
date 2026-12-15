import torch
import torch.nn as nn
import torch.nn.functional as F

from akantu.models.embeddings import RotaryEmbedding


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.block_size, cfg.rope_theta)
        self.dropout = cfg.dropout

    def forward(self, x, cache=None, start_pos: int = 0, use_cache: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = self.rope(q, start_pos)
        k = self.rope(k, start_pos)

        if cache is not None:  # KV cache: ongeraho k,v nshya ku za kera
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        past = k.size(2) - T
        p = self.dropout if self.training else 0.0
        if past == 0:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        else:
            mask = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril(diagonal=past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), ((k, v) if use_cache else None)
