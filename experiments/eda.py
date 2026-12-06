"""Exploratory data analysis (before any deep learning) on the 100-stock universe.

Descriptive only: no model choice, hyper-parameter or threshold is tuned from these statistics.

Anomaly *candidates* use a past-only rolling 20-observation robust z-score per stock
(z_t = (x_t - median(x_{t-20..t-1})) / (1.4826 * MAD(x_{t-20..t-1}))). A day is a candidate in a
dimension when |z| > 4. These are candidates for inspection, NOT labels - a large price move on high volume
with a normal settlement pattern is usually ordinary news-driven trading.

Disagreement cases:
  price_without_volume       |z_ret| > 4 and z_volume < 1      (price moved, volume did not)
  volume_without_price       z_volume > 4 and |z_ret| < 1      (heavy trading, flat price)
  settlement_only            |z_settlement| > 4, |z_ret| < 2 and |z_volume| < 2
  price_settlement_opposite  |z_ret| > 3 and |z_settlement| > 3 with opposite signs

Run:  python -m experiments.eda
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from preprocessing.feature_engineering import daily_features, load_stock, universe  # noqa: E402
from visualization import plots  # noqa: E402

Z = 4.0


def rolling_robust_z(x: pd.Series, w: int = 20) -> pd.Series:
    past = x.shift(1).rolling(w, min_periods=15)
    med = past.median()
    mad = past.apply(lambda a: np.nanmedian(np.abs(a - np.nanmedian(a))), raw=True)
    return (x - med) / (1.4826 * mad.replace(0, np.nan))


def main():
    syms = universe()
    frames = []
    for s in syms:                                       # one stock at a time
        o = daily_features(load_stock(s))
        o["symbol"] = s
        o["volume_z"] = (o["log_volume"] - o["log_volume"].mean()) / o["log_volume"].std()
        o["z_ret"] = rolling_robust_z(o["ret_cc"])
        o["z_volume"] = rolling_robust_z(o["log_volume"])
        o["z_settlement"] = rolling_robust_z(o["settlement_ratio_pct"])
        frames.append(o)
    df = pd.concat(frames, ignore_index=True)
    out = config.RESULTS / "eda"
    out.mkdir(parents=True, exist_ok=True)

    desc = df[["ret_cc", "ret_oc", "range_rel", "VOLUME", "volume_pct_change", "settlement_ratio_pct",
               "settlement_change_pp"]].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    desc.to_csv(out / "eda_descriptive_statistics.csv")
    corr = df[["ret_cc", "range_rel", "ret_oc", "log_volume", "volume_change", "settlement_ratio_pct",
               "settlement_change_pp"]].assign(abs_ret=df["ret_cc"].abs()).corr(method="spearman")
    corr.to_csv(out / "eda_spearman_correlations.csv")

    zr, zv, zs = df["z_ret"], df["z_volume"], df["z_settlement"]
    df["cand_price"] = zr.abs() > Z
    df["cand_volume"] = zv > Z
    df["cand_settlement"] = zs.abs() > Z
    df["price_without_volume"] = (zr.abs() > Z) & (zv < 1)
    df["volume_without_price"] = (zv > Z) & (zr.abs() < 1)
    df["settlement_only"] = (zs.abs() > Z) & (zr.abs() < 2) & (zv.abs() < 2)
    df["price_settlement_opposite"] = (zr.abs() > 3) & (zs.abs() > 3) & (np.sign(zr) != np.sign(zs))
    flags = ["cand_price", "cand_volume", "cand_settlement", "price_without_volume", "volume_without_price",
             "settlement_only", "price_settlement_opposite"]
    cands = df[df[flags].any(axis=1)][["symbol", "date", "CLOSE", "VOLUME", "settlement_ratio_pct", "ret_cc",
                                       "volume_pct_change", "settlement_change_pp", "z_ret", "z_volume",
                                       "z_settlement"] + flags]
    cands.to_csv(out / "eda_anomaly_candidates.csv", index=False)
    per_stock = df.groupby("symbol")[flags].sum().rename(columns={"cand_price": "price", "cand_volume": "volume",
                                                                  "cand_settlement": "settlement"})
    per_stock["total"] = per_stock[["price", "volume", "settlement"]].sum(axis=1)
    per_stock.reset_index().to_csv(out / "eda_stockwise_candidates.csv", index=False)
    overlap = pd.Series({
        "stock_days": len(df),
        "price_candidates": int(df["cand_price"].sum()),
        "volume_candidates": int(df["cand_volume"].sum()),
        "settlement_candidates": int(df["cand_settlement"].sum()),
        "price_and_volume": int((df["cand_price"] & df["cand_volume"]).sum()),
        "price_and_settlement": int((df["cand_price"] & df["cand_settlement"]).sum()),
        "volume_and_settlement": int((df["cand_volume"] & df["cand_settlement"]).sum()),
        "all_three": int((df["cand_price"] & df["cand_volume"] & df["cand_settlement"]).sum()),
        **{k: int(df[k].sum()) for k in flags[3:]},
        "share_of_large_price_moves_with_high_volume": float((df["cand_price"] & (zv > 2)).sum() / max(df["cand_price"].sum(), 1)),
    })
    overlap.to_csv(out / "eda_candidate_overlap.csv", header=["value"])

    plots.eda_distributions(df)
    plots.eda_relationships(df)
    plots.eda_rolling(df, ["OGDC", "HUBC", "TRG", "SYS"])
    plots.eda_candidates(per_stock.reset_index())
    print(desc.round(4).to_string())
    print(overlap.to_string())


if __name__ == "__main__":
    main()
