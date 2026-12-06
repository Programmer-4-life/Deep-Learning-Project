"""Model 2 - GRU sequence autoencoder. Same experimental set-up as the LSTM autoencoder, GRU cells."""
import torch
from torch import nn


class GRUAutoencoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, window: int, hidden: int = 64, latent: int = 16,
                 layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.window = window
        self.encoder = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.GRU(latent, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.encoder(x)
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
