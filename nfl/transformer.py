import torch
import torch.nn as nn
from .config import NEIGHBOR_DIM
from .rms_norm import RMSNorm
from .latent_attention import LatentSelfAttention

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, latent, dropout, rotary=False):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.attention = LatentSelfAttention(dim, heads, latent, dropout, rotary)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4*dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid):
        x = x + self.dropout(self.attention(self.norm1(x), valid))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x * valid.unsqueeze(-1).to(x.dtype)

class TrajectoryTransformer(nn.Module):
    def __init__(self, input_dim, static_dim, dim, heads, latent, n_layers, dropout):
        super().__init__()
        self.target_proj = nn.Linear(input_dim, dim)
        self.neighbor_proj = nn.Linear(NEIGHBOR_DIM, dim)
        self.temporal = nn.ModuleList([TransformerBlock(dim, heads, latent, dropout, True)
                                       for _ in range(n_layers)])
        self.spatial = TransformerBlock(dim, heads, latent, dropout)
        self.query_proj = nn.Linear(static_dim + 2 + 2, dim)
        self.future_block = TransformerBlock(dim, heads, latent, dropout, True)
        self.query_norm, self.memory_norm = RMSNorm(dim), RMSNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.out = nn.Sequential(RMSNorm(dim), nn.Linear(dim, 2))

    def forward(self, src, src_lengths, static, velocity, horizon,
                neighbors, neighbor_lengths, tgt=None, target_mask=None,
                teacher_forcing_ratio=0.0):
        B, K, T, F = neighbors.shape
        S = src.size(1)
        # Target and neighbor sequences share the temporal Transformer weights.
        own = self.target_proj(src)
        other = self.neighbor_proj(neighbors).reshape(B*K, T, -1)
        lengths = neighbor_lengths.to(src.device).reshape(-1)
        own_lengths = src_lengths.to(src.device)
        own_valid = torch.arange(S, device=src.device)[None, :] < own_lengths[:, None]
        other_valid = torch.arange(T, device=src.device)[None, :] < lengths.clamp_min(1)[:, None]
        for block in self.temporal:
            own = block(own, own_valid)
            other = block(other, other_valid)
        rows = torch.arange(B, device=src.device)
        own_token = own[rows, own_lengths-1]
        neighbor_tokens = other[torch.arange(B*K, device=src.device), lengths.clamp_min(1)-1].reshape(B,K,-1)
        player_valid = torch.cat([torch.ones(B,1,dtype=torch.bool,device=src.device),
                                  neighbor_lengths.to(src.device)>0], dim=1)
        players = torch.cat([own_token[:, None], neighbor_tokens], dim=1)
        players = self.spatial(players, player_valid)
        memory = torch.cat([own, players], dim=1)
        memory_valid = torch.cat([own_valid, player_valid], dim=1)

        H = int(horizon.max().item())
        steps = torch.arange(1,H+1,device=src.device,dtype=src.dtype).view(1,H,1).expand(B,-1,-1)
        h = horizon.to(src.device).view(B,1,1)
        future_valid = steps.squeeze(-1) <= h.squeeze(-1)
        q = self.query_proj(torch.cat([static[:,None].expand(-1,H,-1),
                                       velocity[:,None].expand(-1,H,-1),
                                       steps/10.0, steps/h.clamp_min(1)],dim=-1))
        q = self.future_block(q, future_valid)
        normalized_memory = self.memory_norm(memory)
        context, _ = self.cross(self.query_norm(q), normalized_memory, normalized_memory,
                                key_padding_mask=~memory_valid, need_weights=False)
        correction = self.out(q + context)
        return (velocity[:,None] * steps + correction) * future_valid.unsqueeze(-1)
