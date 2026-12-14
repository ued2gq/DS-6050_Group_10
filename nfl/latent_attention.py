import torch
import torch.nn as nn
from .rope import apply_rope

class LatentSelfAttention(nn.Module):
    def __init__(self, dim, heads, latent, dropout, rotary=False):
        super().__init__()
        assert dim % heads == 0 and (dim // heads) % 2 == 0
        self.heads, self.head_dim, self.rotary = heads, dim // heads, rotary
        self.q_proj = nn.Linear(dim, dim)
        self.kv_down = nn.Linear(dim, latent)
        self.k_proj = nn.Linear(latent, dim)
        self.v_proj = nn.Linear(latent, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x, valid):
        B, T, D = x.shape
        def split(z):
            return z.reshape(B, T, self.heads, self.head_dim).transpose(1, 2)
        latent = self.kv_down(x)
        q, k, v = split(self.q_proj(x)), split(self.k_proj(latent)), split(self.v_proj(latent))
        if self.rotary:
            q, k = apply_rope(q), apply_rope(k)
        # SDPA bool mask: True means an allowed key (unlike MultiheadAttention).
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))
