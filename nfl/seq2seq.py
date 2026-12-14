import random
import torch
import torch.nn as nn

class Seq2Seq(nn.Module):

    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(
        self,
        src,
        src_lengths,
        static,
        velocity,
        horizon,
        tgt=None,
        target_mask=None,
        teacher_forcing_ratio=0.0
    ):

        batch_size = src.shape[0]
        tgt_len = int(horizon.max().item())

        tensor_with_final_hidden_states = self.encoder(
            src, src_lengths
        )

        # Start at zero displacement from release position
        input = torch.zeros(
            batch_size, 2,
            device=self.device,
            dtype=src.dtype
        )

        future_predictions = []

        for t in range(tgt_len):

            prediction, tensor_with_final_hidden_states = self.decoder(
                input,
                tensor_with_final_hidden_states,
                static,
                velocity,
                step=t + 1,
                horizon=horizon
            )

            future_predictions.append(prediction)

            teacher_force = (
                self.training
                and tgt is not None
                and random.random() < teacher_forcing_ratio
            )

            if teacher_force:

                if target_mask is not None:
                    input = torch.where(
                        target_mask[:, t].unsqueeze(1),
                        tgt[:, t, :],
                        prediction
                    )
                else:
                    input = tgt[:, t, :]

            else:
                input = prediction

        return torch.stack(future_predictions, dim=1)
