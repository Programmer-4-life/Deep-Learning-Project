"""Basic transformations, sliding windows and leakage-free per-stock normalisation.

Only simple transformations of the raw fields are used (NO technical indicators):
  ret_cc            close-to-close % change  = CLOSE / LDCP - 1       (LDCP = PSX official previous close)
  range_rel         intraday range / close   = (HIGH - LOW) / CLOSE
  ret_oc            open-to-close % change   = CLOSE / OPEN - 1
  open/high/low/close_rel  log(P_t / LDCP of the first day in the window) - the raw OHLC levels expressed
                    relative to the window's starting price so that stocks priced at Rs 2 and Rs 2,000 (and
                    the 2023-2026 market re-rating) are on one scale. This is a per-window re-scaling of the
                    raw prices, not an indicator.
  log_volume        log(1 + VOLUME)
  volume_change     log(1 + V_t) - log(1 + V_{t-1})  (log-scaled daily volume % change; the raw % change is
                    kept in the output files). Only when the previous calendar trading day exists.
  settlement_ratio  NCCPL UIN Percentage Volume / 100
  settlement_change settlement_ratio_t - settlement_ratio_{t-1} (previous calendar trading day; NCCPL is
                    complete on calendar days, so this survives PSX gaps)

Missingness: never filled with 0 or with future values. A missing value becomes NaN, its mask is 0 (excluded
from the loss and from error scores) and the model input carries the explicit flags `gap_before` and
`settlement_missing`.

Normalisation: per stock, per feature, robust z-score ((x - median) / (IQR / 1.349)) fitted on that stock's
TRAINING windows of the current fold only, then clipped to +/- CLIP_Z.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

ALL_FEATURES = config.PRICE_FEATURES + config.VOLUME_FEATURES + config.SETTLEMENT_FEATURES
FLAG_NAMES = ["gap_before", "settlement_missing"]
META_COLS = ["symbol", "date", "CLOSE", "VOLUME", "settlement_ratio_pct", "ret_cc", "volume_pct_change",
             "settlement_change_pp", "gap_before", "settlement_missing"]


def load_stock(symbol: str) -> pd.DataFrame:
    """One stock's calendar-indexed rows (one file per symbol; never the whole market at once)."""
    return pd.read_csv(config.DATA_STOCKS / f"{symbol}.csv", parse_dates=["date"]).sort_values("date")


def daily_features(cal: pd.DataFrame) -> pd.DataFrame:
    """Calendar-indexed stock frame -> observation-indexed frame (traded days only) with basic features."""
    d = cal.sort_values("date").reset_index(drop=True).copy()
    t = d["traded"].astype(bool)
    for c in ["LDCP", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]:
        d.loc[~t, c] = np.nan
    prev_t = t.shift(1, fill_value=False)

    d["ret_cc"] = d["CLOSE"] / d["LDCP"] - 1
    d["range_rel"] = (d["HIGH"] - d["LOW"]) / d["CLOSE"]
    d["ret_oc"] = d["CLOSE"] / d["OPEN"] - 1
    for c in ["OPEN", "HIGH", "LOW", "CLOSE", "LDCP"]:
        d[f"log_{c.lower()}"] = np.log(d[c])
    d["log_volume"] = np.log1p(d["VOLUME"])
    d["volume_change"] = np.where(prev_t, d["log_volume"] - d["log_volume"].shift(1), np.nan)
    d["volume_pct_change"] = np.where(prev_t, d["VOLUME"] / d["VOLUME"].shift(1) - 1, np.nan)

    s = d["settlement_ratio_pct"] / 100.0
    d["settlement_ratio"] = s
    d["settlement_change"] = s - s.shift(1)              # NaN automatically if either day is missing
    d["settlement_change_pp"] = d["settlement_change"] * 100
    d["settlement_missing"] = s.isna().astype(int)

    # calendar days skipped since the previous traded observation
    pos = np.arange(len(d))
    obs = d[t].copy()
    tp = pos[t.to_numpy()]
    obs["gap_before"] = (np.diff(np.r_[tp[0] - 1, tp]) - 1) if len(tp) else np.array([], int)
    return obs.reset_index(drop=True)


def make_windows(obs: pd.DataFrame, window: int = config.WINDOW, max_gap: int = config.MAX_GAP_DAYS_IN_WINDOW):
    """Return raw (unnormalised) windows X[N, W, F] (NaN = missing), flags[N, W, 2], end-row indices."""
    n = len(obs)
    if n < window:
        return (np.empty((0, window, len(ALL_FEATURES)), np.float32), np.empty((0, window, 2), np.float32),
                np.empty(0, int))
    gap = obs["gap_before"].to_numpy(float)
    base = obs[["ret_cc", "range_rel", "ret_oc", "log_volume", "volume_change", "settlement_ratio",
                "settlement_change"]].to_numpy(float)
    logp = obs[["log_open", "log_high", "log_low", "log_close"]].to_numpy(float)
    log_ldcp = obs["log_ldcp"].to_numpy(float)
    flags = np.stack([np.minimum(gap, 1.0), obs["settlement_missing"].to_numpy(float)], axis=1)

    ends = np.arange(window - 1, n)
    idx = ends[:, None] - np.arange(window - 1, -1, -1)[None, :]           # [N, W] row indices
    span_gaps = gap[idx[:, 1:]].sum(axis=1)                                 # gaps inside the window span
    keep = span_gaps <= max_gap
    idx, ends = idx[keep], ends[keep]

    rel = logp[idx] - log_ldcp[idx[:, 0]][:, None, None]                    # [N, W, 4]
    b = base[idx]
    # feature order must match ALL_FEATURES
    X = np.concatenate([rel, b[:, :, 0:3], b[:, :, 3:5], b[:, :, 5:7]], axis=2).astype(np.float32)
    # the first day's change features look back outside the window -> keep them (they are past data)
    return X, flags[idx].astype(np.float32), ends


@dataclass
class Scaler:
    median: np.ndarray
    scale: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.median) / self.scale
        return np.clip(Z, -config.CLIP_Z, config.CLIP_Z)


def fit_scaler(X_train: np.ndarray) -> Scaler:
    flat = X_train.reshape(-1, X_train.shape[-1])
    med = np.nanmedian(flat, axis=0)
    q75, q25 = np.nanpercentile(flat, 75, axis=0), np.nanpercentile(flat, 25, axis=0)
    scale = (q75 - q25) / 1.349
    std = np.nanstd(flat, axis=0)
    scale = np.where(scale > 1e-8, scale, np.where(std > 1e-8, std, 1.0))   # e.g. ratios stuck at 100%
    med = np.where(np.isnan(med), 0.0, med)
    return Scaler(med.astype(np.float32), scale.astype(np.float32))


@dataclass
class FoldData:
    X: np.ndarray            # [N, W, F] normalised, NaN -> 0
    mask: np.ndarray         # [N, W, F] 1 = observed
    flags: np.ndarray        # [N, W, 2]
    split: np.ndarray        # 'train' | 'val' | 'test'
    meta: pd.DataFrame       # end-day raw values per window
    scalers: dict = field(default_factory=dict)
    labels: np.ndarray | None = None      # synthetic: 1 = injected at end day
    contaminated: np.ndarray | None = None  # synthetic: injected day inside window but not at end


def split_of(dates: pd.Series, fold: dict) -> np.ndarray:
    d = pd.to_datetime(dates)
    return np.select([d <= fold["train_end"], d <= fold["val_end"], d <= fold["test_end"]],
                     ["train", "val", "test"], default="after")


def build_fold(fold: dict, symbols: list[str], scalers: dict | None = None,
               transform_raw: Callable[[str, pd.DataFrame], tuple[pd.DataFrame, set]] | None = None,
               keep_splits=("train", "val", "test")) -> FoldData:
    """Build windows for all `symbols`, one stock at a time. If `scalers` is None they are fitted on each
    stock's training windows (fold train period only). `transform_raw(symbol, cal_df)` may modify the raw
    daily data (synthetic injection) and returns (df, set_of_injected_dates)."""
    Xs, Ms, Fs, Ss, metas, labs, conts = [], [], [], [], [], [], []
    fitted = {} if scalers is None else scalers
    for sym in symbols:
        cal = load_stock(sym)
        cal = cal[cal["date"] <= fold["test_end"]]
        injected: set = set()
        if transform_raw is not None:
            cal, injected = transform_raw(sym, cal)
        obs = daily_features(cal)
        X, flags, ends = make_windows(obs)
        if len(ends) == 0:
            continue
        sp = split_of(obs["date"].iloc[ends], fold)
        if scalers is None:
            tr = sp == "train"
            if tr.sum() < 50:            # not enough training history for this stock in this fold
                continue
            fitted[sym] = fit_scaler(X[tr])
        if sym not in fitted:
            continue
        sel = np.isin(sp, keep_splits)
        X, flags, ends, sp = X[sel], flags[sel], ends[sel], sp[sel]
        mask = (~np.isnan(X)).astype(np.float32)
        Z = np.nan_to_num(fitted[sym].transform(X), nan=0.0).astype(np.float32)
        meta = obs.iloc[ends][[c for c in META_COLS if c in obs.columns]].reset_index(drop=True)
        meta["symbol"] = sym
        if transform_raw is not None:
            dates = obs["date"].to_numpy()
            win_dates = dates[ends[:, None] - np.arange(config.WINDOW - 1, -1, -1)[None, :]]
            inj = np.isin(win_dates, np.array(sorted(injected), dtype="datetime64[ns]")) if injected else \
                np.zeros_like(win_dates, bool)
            labs.append(inj[:, -1].astype(int))
            conts.append(inj[:, :-1].any(axis=1) & ~inj[:, -1])
        Xs.append(Z), Ms.append(mask), Fs.append(flags), Ss.append(sp), metas.append(meta)
    if not Xs:
        raise ValueError("No windows built - check symbols / fold dates.")
    return FoldData(
        X=np.concatenate(Xs), mask=np.concatenate(Ms), flags=np.concatenate(Fs), split=np.concatenate(Ss),
        meta=pd.concat(metas, ignore_index=True), scalers=fitted,
        labels=np.concatenate(labs) if labs else None, contaminated=np.concatenate(conts) if conts else None)


def experiment_view(fd: FoldData, exp: str, idx: np.ndarray | None = None):
    """Select the feature columns of experiment E1-E4. Returns (inputs, targets, mask, feature_names)."""
    groups = config.EXPERIMENTS[exp]["groups"]
    names = [f for g in groups for f in config.GROUP_FEATURES[g]]
    cols = [ALL_FEATURES.index(f) for f in names]
    flag_cols = [0] + ([1] if "settlement" in groups else [])
    sl = slice(None) if idx is None else idx
    tgt = fd.X[sl][:, :, cols]
    msk = fd.mask[sl][:, :, cols]
    inp = np.concatenate([tgt, fd.flags[sl][:, :, flag_cols]], axis=2)
    return inp, tgt, msk, names


def save_fold(fd: FoldData, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=fd.X, mask=fd.mask, flags=fd.flags, split=fd.split)
    fd.meta.to_csv(path.with_suffix(".meta.csv"), index=False)
    pd.DataFrame({s: np.r_[sc.median, sc.scale] for s, sc in fd.scalers.items()},
                 index=[f"median_{f}" for f in ALL_FEATURES] + [f"scale_{f}" for f in ALL_FEATURES]
                 ).to_csv(path.with_suffix(".scalers.csv"))


def load_fold(path: Path) -> FoldData:
    z = np.load(path, allow_pickle=False)
    meta = pd.read_csv(path.with_suffix(".meta.csv"), parse_dates=["date"])
    sc = pd.read_csv(path.with_suffix(".scalers.csv"), index_col=0)
    k = len(ALL_FEATURES)
    scalers = {s: Scaler(sc[s].values[:k].astype(np.float32), sc[s].values[k:].astype(np.float32)) for s in sc.columns}
    return FoldData(z["X"], z["mask"], z["flags"], z["split"], meta, scalers)


def fold_path(fold_name: str) -> Path:
    return config.DATA_WINDOWS / f"{fold_name}.npz"


def universe(symbols: list[str] | None = None) -> list[str]:
    u = pd.read_csv(config.DATA_PROCESSED / "universe.csv")["symbol"].tolist()
    return [s for s in u if (symbols is None or s in symbols)]


def main(symbols: list[str] | None = None, folds: list[str] | None = None):
    syms = universe(symbols)
    for fold in config.FOLDS:
        if folds and fold["name"] not in folds:
            continue
        fd = build_fold(fold, syms)
        save_fold(fd, fold_path(fold["name"]))
        counts = pd.Series(fd.split).value_counts().to_dict()
        print(f"{fold['name']}: {len(fd.scalers)} stocks, windows {counts}, "
              f"missing-value share {1 - fd.mask.mean():.3%}, gap-flag share {fd.flags[:, :, 0].mean():.3%}")


if __name__ == "__main__":
    main()
