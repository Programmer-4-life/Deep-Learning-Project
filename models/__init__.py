from models.gru_autoencoder import GRUAutoencoder
from models.lstm_autoencoder import LSTMAutoencoder
from models.variational_autoencoder import VariationalAutoencoder

REGISTRY = {"lstm_ae": LSTMAutoencoder, "gru_ae": GRUAutoencoder, "vae": VariationalAutoencoder}


def build_model(name: str, in_dim: int, out_dim: int, window: int, params: dict):
    p = {k: v for k, v in params.items() if k not in ("kl_warmup_epochs", "mc_samples")}
    return REGISTRY[name](in_dim=in_dim, out_dim=out_dim, window=window, **p)
