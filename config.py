"""Central configuration. Every path, split date, hyper-parameter, threshold and seed lives here so that
every run is reproducible and documented in one place."""
import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
# A run tag (env PSX_RUN_TAG, set by `main.py --symbols ...`) keeps a one-stock / small-group run's windows,
# synthetic sets, checkpoints and results separate from the full-universe experiment.
RUN_TAG = os.environ.get("PSX_RUN_TAG", "")
_SUFFIX = f"_{RUN_TAG}" if RUN_TAG else ""
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_STOCKS = DATA_PROCESSED / "stocks"            # one CSV per symbol (load one stock at a time)
DATA_WINDOWS = DATA_PROCESSED / f"windows{_SUFFIX}"
DATA_SYNTHETIC = ROOT / "data" / f"synthetic{_SUFFIX}"
RESULTS = ROOT / f"results{_SUFFIX}"
CHECKPOINTS = RESULTS / "checkpoints"
FIGURES = RESULTS / "figures"

PSX_CSV = DATA_RAW / "psx_historical_data_clean.csv"
PSX_REPAIR_CSV = DATA_RAW / "psx_repair.csv"        # produced by preprocessing/psx_date_repair.py (optional)
NCCPL_CSV = DATA_RAW / "NCCPL_UIN_Settlement.csv"

# --------------------------------------------------------------------------- reproducibility
SEED = 42
TORCH_THREADS = 1                                   # 1 thread per run is fastest+stable on i5-7th gen (benchmarked)
PARALLEL_RUNS = 3                                   # independent training runs in parallel processes

# --------------------------------------------------------------------------- data decisions
SETTLEMENT_COLUMN = "UIN Percentage Volume"         # chosen by the user (corr 0.999 with % Value)
UNIVERSE_SIZE = 100                                 # top-N liquid ordinary equities
UNIVERSE_MIN_TRAIN_COVERAGE = 0.80                  # share of verified train-period trading days present
# Universe is selected ONLY from the first fold's training period (no look-ahead selection bias).

# --------------------------------------------------------------------------- walk-forward folds
# Expanding window. Each fold: train = [DATA_START, train_end], val = (train_end, val_end],
# test = (val_end, test_end]. Normalisation stats come from train, thresholds from val; test is untouched.
DATA_START = "2022-06-01"
FOLDS = [
    {"name": "fold1", "train_end": "2024-06-30", "val_end": "2024-12-31", "test_end": "2025-06-30"},
    {"name": "fold2", "train_end": "2024-12-31", "val_end": "2025-06-30", "test_end": "2025-12-31"},
    {"name": "fold3", "train_end": "2025-06-30", "val_end": "2025-12-31", "test_end": "2026-11-06"},
]

# --------------------------------------------------------------------------- windows
WINDOW = 10                                         # 10 observed trading days of the stock (observation-indexed)
MAX_GAP_DAYS_IN_WINDOW = 3                          # missing calendar trading days tolerated inside one window span
CLIP_Z = 20.0                                       # robust z-scores clipped to +/- this value

# --------------------------------------------------------------------------- experiments E1-E4
PRICE_FEATURES = ["open_rel", "high_rel", "low_rel", "close_rel", "ret_cc", "range_rel", "ret_oc"]
VOLUME_FEATURES = ["log_volume", "volume_change"]
SETTLEMENT_FEATURES = ["settlement_ratio", "settlement_change"]
EXPERIMENTS = {
    "E1": {"name": "Price only", "groups": ["price"]},
    "E2": {"name": "Price + Volume", "groups": ["price", "volume"]},
    "E3": {"name": "Price + Settlement", "groups": ["price", "settlement"]},
    "E4": {"name": "Price + Volume + Settlement", "groups": ["price", "volume", "settlement"]},
}
GROUP_FEATURES = {"price": PRICE_FEATURES, "volume": VOLUME_FEATURES, "settlement": SETTLEMENT_FEATURES}

# --------------------------------------------------------------------------- models
MODELS = ["lstm_ae", "gru_ae", "vae"]
MODEL_PARAMS = {
    "lstm_ae": {"hidden": 64, "latent": 16, "layers": 1, "dropout": 0.0},
    "gru_ae": {"hidden": 64, "latent": 16, "layers": 1, "dropout": 0.0},
    "vae": {"hidden": 64, "latent": 16, "layers": 1, "beta": 1.0, "kl_warmup_epochs": 5, "mc_samples": 10},
}
TRAIN = {
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "max_epochs": 30,
    "patience": 5,                                  # early stopping on validation loss
    "grad_clip": 1.0,
    # "train primarily on normal observations": drop training windows whose max |robust z| exceeds this
    # quantile of the training distribution (computed per fold, training data only).
    "normal_trim_quantile": 0.99,
}

# --------------------------------------------------------------------------- anomaly detection
THRESHOLD_QUANTILE = 0.99                           # of VALIDATION scores (clean validation data only)
GROUP_THRESHOLD_QUANTILE = 0.99

# --------------------------------------------------------------------------- synthetic injection
SYNTHETIC = {
    "rate": 0.01,                                   # share of stock-days injected per anomaly type
    "min_spacing": WINDOW,                          # days between injections of the same stock
    "price_shock_sigma": (4.0, 8.0),                # multiples of the stock's train std of daily return
    "volume_spike_mult": (5.0, 15.0),
    "settlement_shift_sigma": (4.0, 8.0),           # multiples of train std of settlement change
    "settlement_shift_min_pp": 15.0,                # at least 15 percentage points
}
