"""Model 3 - Recurrent Variational Autoencoder (GRU encoder/decoder, Gaussian latent and Gaussian decoder).

Learns a latent distribution q(z|x) of normal market windows. The decoder outputs a mean AND a log-variance
per feature and time step, so two anomaly scores are available:
  * reconstruction error  - squared error of the decoder mean at z = mu (comparable to the AEs),
  * probabilistic score   - Monte-Carlo estimate of the negative log-likelihood -E_q[log p(x|z)]
                            ("reconstruction probability", An & Cho 2015).
Loss = masked Gaussian NLL + beta * KL(q(z|x) || N(0, I)), with linear KL warm-up.
"""
import math

import torch
from torch import nn

LOG2PI = math.log(2 * math.pi)


class VariationalAutoencoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, window: int, hidden: int = 64, latent: int = 16,
                 layers: int = 1, beta: float = 1.0, **_):
        super().__init__()
        self.window, self.beta = window, beta
        self.encoder = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.decoder = nn.GRU(latent, hidden, num_layers=layers, batch_first=True)
        self.out_mu = nn.Linear(hidden, out_dim)
        self.out_logvar = nn.Linear(hidden, out_dim)

    def encode(self, x):
        _, h = self.encoder(x)
        return self.mu(h[-1]), self.logvar(h[-1]).clamp(-8, 8)

    def decode(self, z):
        dec, _ = self.decoder(z.unsqueeze(1).repeat(1, self.window, 1))
        return self.out_mu(dec), self.out_logvar(dec).clamp(-6, 6)

    def forward(self, x, sample: bool = True):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        x_mu, x_logvar = self.decode(z)
        return {"recon": x_mu, "recon_logvar": x_logvar, "mu": mu, "logvar": logvar, "z": z}

    @staticmethod
    def gaussian_nll(target, x_mu, x_logvar):
        return 0.5 * (LOG2PI + x_logvar + (target - x_mu) ** 2 / torch.exp(x_logvar))

    def loss(self, out, target, mask, kl_weight: float = 1.0):
        nll = (self.gaussian_nll(target, out["recon"], out["recon_logvar"]) * mask).sum() / mask.sum().clamp_min(1.0)
        kl = -0.5 * torch.mean(torch.sum(1 + out["logvar"] - out["mu"] ** 2 - out["logvar"].exp(), dim=1))
        kl_per_elem = kl / (target.shape[1] * target.shape[2])          # same scale as the per-element NLL
        mse = (((out["recon"] - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
        return {"loss": nll + self.beta * kl_weight * kl_per_elem, "recon": mse, "nll": nll, "kl": kl}

    @torch.no_grad()
    def nll_score(self, x, target, mc_samples: int = 10):
        """Per-element MC negative log-likelihood [B, W, F] averaged over latent samples."""
        mu, logvar = self.encode(x)
        acc = torch.zeros_like(target)
        for _ in range(mc_samples):
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            x_mu, x_logvar = self.decode(z)
            acc += self.gaussian_nll(target, x_mu, x_logvar)
        return acc / mc_samples
