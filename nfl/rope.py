import torch

def apply_rope(x):
    # x: [batch, heads, time, head_dim]; adjacent pairs rotate by position.
    d = x.size(-1)
    positions = torch.arange(x.size(-2), device=x.device, dtype=torch.float32)
    inv_freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device).float() / d)
    angle = positions[:, None] * inv_freq[None, :]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even*cos - odd*sin, even*sin + odd*cos], dim=-1).flatten(-2)
