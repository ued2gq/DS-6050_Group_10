import torch
import torch.nn as nn

class DecoderGRU(nn.Module):

    def __init__(self, static_dim, hid_dim, n_layers, dropout):
        super().__init__()

        self.GRU = nn.GRU(
            input_size=2 + static_dim + 2,
            hidden_size=hid_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )

        self.linear_layer = nn.Linear(hid_dim, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, static, velocity, step, horizon):

        B = input.shape[0]

        step_tensor = static.new_full((B, 1), float(step))
        horizon_tensor = horizon.to(static.device).float().unsqueeze(1)

        decoder_features = torch.cat([
            input / 10.0,
            static,
            step_tensor / 10.0,
            step_tensor / horizon_tensor.clamp_min(1.0)
        ], dim=1)

        tensor_of_output_features, tensor_with_final_hidden_states = self.GRU(
            decoder_features.unsqueeze(1),
            hidden
        )

        tensor_of_output_features = tensor_of_output_features.squeeze(1)

        correction = self.linear_layer(
            self.dropout(tensor_of_output_features)
        )

        tensor_of_predicted_displacements = (
            velocity * step_tensor + correction
        )

        return (
            tensor_of_predicted_displacements,
            tensor_with_final_hidden_states
        )
