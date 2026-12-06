"""Controlled synthetic anomaly injection (for evaluation only - never used for training or thresholds).

Anomalies are injected into the RAW daily data of the TEST period of a fold. The perturbed data then go
through exactly the same feature pipeline and the scalers fitted on the clean training data. Sizes are
expressed relative to each stock's own TRAINING-period variability (no test statistics are used).

Types
  price_shock                 close moves k*sigma_ret (k ~ U(4,8)), high/low widened to contain it;
                              next day's LDCP = shocked close (shock then natural continuation)
  volume_spike                volume x U(5,15), prices unchanged
  settlement_shift            settlement ratio moves by max(k*sigma_settle_change, 15 pp), k ~ U(4,8)
  price_volume_divergence     volume x U(5,15) while price stays flat (open=close=LDCP, range 0.4%)
  price_settlement_divergence price shock with the settlement ratio moving sharply in the OPPOSITE direction
  combined                    price shock + volume spike + settlement shift on the same day

Note: k*sigma moves can exceed PSX's daily circuit limit for volatile stocks; they are a controlled stress
test, not a claim about how real manipulation looks.
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

TYPES = ["price_shock", "volume_spike", "settlement_shift", "price_volume_divergence",
         "price_settlement_divergence", "combined"]
NEEDS_SETTLEMENT = {"settlement_shift", "price_settlement_divergence", "combined"}
S = config.SYNTHETIC


class Injector:
    def __init__(self, kind: str, fold: dict):
        assert kind in TYPES
        self.kind, self.fold = kind, fold
        self.injected: dict[str, list] = {}

    def _rng(self, sym):
        return np.random.default_rng([config.SEED, TYPES.index(self.kind), zlib.crc32(self.fold["name"].encode()),
                                      zlib.crc32(sym.encode())])

    def __call__(self, sym: str, cal: pd.DataFrame):
        d = cal.sort_values("date").reset_index(drop=True).copy()
        rng = self._rng(sym)
        t = d["traded"].astype(bool)
        train = t & (d["date"] <= self.fold["train_end"])
        ret = (d["CLOSE"] / d["LDCP"] - 1)[train]
        sig_r = float(np.clip(ret.std(), 0.005, 0.10))
        sc = d["settlement_ratio_pct"].diff()[train & d["settlement_ratio_pct"].notna()]
        sig_s = float(np.nan_to_num(sc.std(), nan=5.0))

        test = t & (d["date"] > self.fold["val_end"]) & (d["date"] <= self.fold["test_end"])
        if self.kind in NEEDS_SETTLEMENT:
            test &= d["settlement_ratio_pct"].notna()
        cand = np.where(test)[0]
        n_inj = int(round(S["rate"] * test.sum()))
        if n_inj == 0 or len(cand) == 0:
            self.injected[sym] = []
            return d, set()
        rng.shuffle(cand)
        chosen = []
        traded_pos = np.cumsum(t.to_numpy())               # observation index for spacing
        for c in cand:
            if all(abs(traded_pos[c] - traded_pos[o]) >= S["min_spacing"] for o in chosen):
                chosen.append(c)
            if len(chosen) >= n_inj:
                break
        tpos = np.where(t)[0]
        for i in chosen:
            nxt = tpos[tpos > i]
            nxt = nxt[0] if len(nxt) else None
            k = self.kind
            sign = rng.choice([-1, 1])
            if k in ("price_shock", "price_settlement_divergence", "combined"):
                self._price_shock(d, i, nxt, sign, sig_r, rng)
            if k in ("volume_spike", "combined", "price_volume_divergence"):
                d.loc[i, "VOLUME"] = d.loc[i, "VOLUME"] * rng.uniform(*S["volume_spike_mult"])
            if k == "price_volume_divergence":
                L = d.loc[i, "LDCP"]
                d.loc[i, ["OPEN", "CLOSE"]] = L
                d.loc[i, "HIGH"], d.loc[i, "LOW"] = L * 1.002, L * 0.998
                if nxt is not None:
                    d.loc[nxt, "LDCP"] = L
            if k == "settlement_shift" or k == "combined":
                self._settle_shift(d, i, rng.choice([-1, 1]), sig_s, rng)
            if k == "price_settlement_divergence":
                self._settle_shift(d, i, -sign, sig_s, rng)
        dates = set(d.loc[chosen, "date"])
        self.injected[sym] = sorted(dates)
        return d, dates

    @staticmethod
    def _price_shock(d, i, nxt, sign, sig_r, rng):
        L = d.loc[i, "LDCP"]
        move = min(rng.uniform(*S["price_shock_sigma"]) * sig_r, 0.9 if sign < 0 else 5.0)
        c = L * (1 + sign * move)
        d.loc[i, "CLOSE"] = c
        d.loc[i, "HIGH"] = max(d.loc[i, "HIGH"], c)
        d.loc[i, "LOW"] = min(d.loc[i, "LOW"], c)
        if nxt is not None:
            d.loc[nxt, "LDCP"] = c

    @staticmethod
    def _settle_shift(d, i, sign, sig_s, rng):
        r = d.loc[i, "settlement_ratio_pct"]
        delta = max(rng.uniform(*S["settlement_shift_sigma"]) * sig_s, S["settlement_shift_min_pp"])
        if not (0.5 <= r + sign * delta <= 100):
            sign = -sign                                     # go to the feasible side
        d.loc[i, "settlement_ratio_pct"] = float(np.clip(r + sign * delta, 0.5, 100.0))
