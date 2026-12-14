import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

class EncoderGRU(nn.Module):

    def __init__(self, input_dim, hid_dim, n_layers, dropout):
        super().__init__()

        self.GRU = nn.GRU(
            input_size=input_dim,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):

        tensor_of_embedded_sequences = self.dropout(src)

        packed_sequence = pack_padded_sequence(
            tensor_of_embedded_sequences,
            src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, tensor_with_final_hidden_states = self.GRU(
            packed_sequence
        )

        return tensor_with_final_hidden_states
