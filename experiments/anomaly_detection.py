"""Anomaly scoring, validation-only thresholds and anomaly categorisation.

Scoring is ONLINE: each window is scored on its LAST day (the day being assessed), so the score of day t uses
only days <= t. Per day we compute
  * price / volume / settlement reconstruction error = mean squared error over that group's features
    (missing values excluded via the mask),
  * overall score: AEs - mean squared error over all of the experiment's features;
                   VAE - Monte-Carlo negative log-likelihood (probabilistic score); its plain
                         reconstruction error is reported as well.
Thresholds: THRESHOLD_QUANTILE of the VALIDATION scores of the same fold (overall and per group).
The test set is never used to choose a threshold.

Category of a flagged day = the feature groups whose own error exceeds their validation threshold:
'price', 'volume', 'settlement', 'price+volume', ..., 'price+volume+settlement'; if the overall score is
above threshold but no single group is, the category is 'joint_pattern' (unusual combination).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from preprocessing.feature_engineering import FoldData, experiment_view  # noqa: E402

GROUPS = ["price", "volume", "settlement"]


@torch.no_grad()
def score(model, model_name: str, fd: FoldData, exp: str, idx: np.ndarray, batch: int = 2048) -> pd.DataFrame:
    inp, tgt, msk, names = experiment_view(fd, exp, idx)
    groups = config.EXPERIMENTS[exp]["groups"]
    gcols = {g: [names.index(f) for f in config.GROUP_FEATURES[g]] for g in groups}
    se_all, nll_all = [], []
    torch.manual_seed(config.SEED)
    for s in range(0, len(inp), batch):
        x = torch.from_numpy(inp[s:s + batch])
        y = torch.from_numpy(tgt[s:s + batch])
        if model_name == "vae":
            out = model(x, sample=False)
            nll_all.append(model.nll_score(x, y, config.MODEL_PARAMS["vae"]["mc_samples"])[:, -1, :].numpy())
        else:
            out = model(x)
        se_all.append(((out["recon"] - y) ** 2)[:, -1, :].numpy())
    se = np.concatenate(se_all)
    m = msk[:, -1, :]

    def masked_mean(a, cols):
        w = m[:, cols]
        return np.where(w.sum(1) > 0, (a[:, cols] * w).sum(1) / np.maximum(w.sum(1), 1), np.nan)

    allc = list(range(len(names)))
    res = pd.DataFrame({"recon_error": masked_mean(se, allc)})
    for g in GROUPS:
        res[f"{g}_error"] = masked_mean(se, gcols[g]) if g in gcols else np.nan
    if model_name == "vae":
        res["nll_score"] = masked_mean(np.concatenate(nll_all), allc)
        res["overall_score"] = res["nll_score"]
    else:
        res["overall_score"] = res["recon_error"]
    return res


def fit_thresholds(val_scores: pd.DataFrame, exp: str) -> dict:
    thr = {"overall": float(np.nanquantile(val_scores["overall_score"], config.THRESHOLD_QUANTILE))}
    for g in config.EXPERIMENTS[exp]["groups"]:
        thr[g] = float(np.nanquantile(val_scores[f"{g}_error"], config.GROUP_THRESHOLD_QUANTILE))
    return thr


def apply_thresholds(scores: pd.DataFrame, thr: dict, exp: str) -> pd.DataFrame:
    out = scores.copy()
    groups = config.EXPERIMENTS[exp]["groups"]
    out["anomaly_flag"] = (out["overall_score"] > thr["overall"]).astype(int)
    for g in GROUPS:
        out[f"{g}_anomaly_score"] = out[f"{g}_error"] / thr[g] if g in groups else np.nan
    exceed = pd.DataFrame({g: out[f"{g}_error"] > thr[g] for g in groups})
    combo = exceed.apply(lambda r: "+".join([g for g in groups if r[g]]), axis=1)
    out["anomaly_category"] = np.where(out["anomaly_flag"] == 1, np.where(combo == "", "joint_pattern", combo),
                                       "normal")
    out["overall_anomaly_score"] = out["overall_score"] / thr["overall"]
    return out


PRED_COLUMNS = ["date", "symbol", "CLOSE", "VOLUME", "settlement_ratio_pct", "overall_score",
                "overall_anomaly_score", "price_anomaly_score", "volume_anomaly_score", "settlement_anomaly_score",
                "price_error", "volume_error", "settlement_error", "recon_error", "anomaly_flag",
                "anomaly_category", "ret_cc", "volume_pct_change", "settlement_change_pp", "gap_before",
                "settlement_missing"]


def predictions_frame(meta: pd.DataFrame, scored: pd.DataFrame, model_name: str, exp: str, fold: str) -> pd.DataFrame:
    df = pd.concat([meta.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
    df = df[[c for c in PRED_COLUMNS if c in df.columns]].rename(columns={
        "CLOSE": "close", "VOLUME": "volume", "settlement_ratio_pct": "settlement_ratio_pct"})
    df.insert(0, "fold", fold)
    df.insert(0, "experiment", exp)
    df.insert(0, "model", model_name)
    return df
