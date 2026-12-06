"""Model 1 - LSTM sequence autoencoder (trained from scratch, no pretrained weights).

encoder: LSTM over the window -> last hidden state -> linear bottleneck (latent)
decoder: latent repeated W times -> LSTM -> linear head reconstructing the target features at every step
Input  = target features + missingness flags; output = target features only.
"""
import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, window: int, hidden: int = 64, latent: int = 16,
                 layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.window = window
        self.encoder = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        return self.to_latent(h[-1])

    def forward(self, x: torch.Tensor) -> dict:
        z = self.encode(x)
        dec, _ = self.decoder(z.unsqueeze(1).repeat(1, self.window, 1))
        return {"recon": self.head(dec), "z": z}

    @staticmethod
    def loss(out: dict, target: torch.Tensor, mask: torch.Tensor, **_) -> dict:
        se = (out["recon"] - target) ** 2 * mask
        mse = se.sum() / mask.sum().clamp_min(1.0)
        return {"loss": mse, "recon": mse}
