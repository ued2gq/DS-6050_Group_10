import random
import torch
import torch.nn as nn
from .config import NEIGHBOR_DIM
from .encoder_gru import EncoderGRU
from .decoder_gru import DecoderGRU

class PlayerAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.query = nn.Linear(hid_dim, hid_dim, bias=False)
        self.key = nn.Linear(hid_dim, hid_dim, bias=False)
        self.score = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, neighbors, valid):
        energy = self.score(torch.tanh(self.query(hidden).unsqueeze(1)
                                       + self.key(neighbors))).squeeze(-1)
        weights = torch.softmax(energy.masked_fill(~valid, -1e4), dim=1)
        weights = weights * valid.to(weights.dtype)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        context = torch.bmm(weights.unsqueeze(1), neighbors).squeeze(1)
        return context, weights


class AttentionSeq2Seq(nn.Module):
    def __init__(self, input_dim, static_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.encoder = EncoderGRU(input_dim, hid_dim, n_layers, dropout)
        self.neighbor_encoder = EncoderGRU(NEIGHBOR_DIM, hid_dim, n_layers, dropout)
        self.attention = PlayerAttention(hid_dim)
        self.decoder = DecoderGRU(static_dim + hid_dim, hid_dim, n_layers, dropout)

    def forward(self, src, src_lengths, static, velocity, horizon,
                neighbors, neighbor_lengths, tgt=None, target_mask=None,
                teacher_forcing_ratio=0.0):
        B, K, T, F = neighbors.shape
        hidden = self.encoder(src, src_lengths)
        lengths = neighbor_lengths.reshape(-1)
        # Pack requires nonzero lengths; masked dummy tracks contribute no context.
        neighbor_hidden = self.neighbor_encoder(neighbors.reshape(B*K, T, F),
                                               lengths.clamp_min(1))[-1].reshape(B, K, -1)
        valid = neighbor_lengths.to(src.device) > 0
        previous = src.new_zeros(B, 2)
        predictions = []
        for t in range(int(horizon.max().item())):
            context, _ = self.attention(hidden[-1], neighbor_hidden, valid)
            prediction, hidden = self.decoder(previous, hidden,
                                               torch.cat([static, context], dim=1),
                                               velocity, t+1, horizon)
            predictions.append(prediction)
            if self.training and tgt is not None and random.random() < teacher_forcing_ratio:
                previous = (torch.where(target_mask[:, t, None], tgt[:, t], prediction)
                            if target_mask is not None else tgt[:, t])
            else:
                previous = prediction
        return torch.stack(predictions, dim=1)
