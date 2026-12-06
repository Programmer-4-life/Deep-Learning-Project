"""Cleaning and merging of PSX OHLCV and NCCPL UIN settlement data.

Steps (all decisions are documented in README.md -> "Assumptions"):
  1. PSX: drop 'No data available in table' placeholder rows, parse numbers, drop PSX dates that failed
     the NCCPL cross-check (stale tables saved under the wrong date), then add verified repaired dates
     from data/raw/psx_repair.csv if that file exists.
  2. NCCPL: drop the undated row and exact duplicate rows; '-' becomes NaN (never 0).
  3. Instrument classification: keep ordinary equities only (exclude sukuk, TFCs, government securities,
     letters of rights, preference shares, ETFs, mutual funds, REITs and modarabas).
  4. Trading calendar = NCCPL settlement dates (complete, verified). A calendar day without verified PSX
     data is a *market-level gap*; a day where a stock did not trade (OPEN=HIGH=LOW=0 or VOLUME=0) is a
     *stock-level gap*. Gaps stay NaN - nothing is filled with future data.
  5. Left-join NCCPL onto PSX on (date, symbol); settlement_missing=1 if no NCCPL row or '-'.
  6. Universe: top-N ordinary equities by median traded value (CLOSE x VOLUME) with enough coverage,
     computed on fold-1 TRAINING dates only.

Run:  python -m preprocessing.data_cleaning
Outputs: data/processed/merged_panel.csv, data/processed/universe.csv,
         data/processed/stocks/<SYMBOL>.csv, data/processed/cleaning_summary.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from preprocessing import data_inspection as di  # noqa: E402

NAME_EXCLUDE = re.compile(r"SUKUK|TFC|TERM FINANCE|CERT|\bLOR\b|RIGHT|PREF|\bP\.?S\.?$|R\.P\.S|ETF|EXCHANGE TRADED|"
                          r"FUND|REIT|MODARABA|IJARA|GOP|BOND", re.I)
CODE_EXCLUDE = re.compile(r"^P\d{2}[A-Z]{3}\d{6}$|^PK\d{2}TB\d{6}$|^KFGB|TFC\d*$|^[A-Z]{3,}SC\d*$|^[A-Z]{2,}R\d$|"
                          r"PS[A-Z]?$|ETF$")
PSX_NUM = ["LDCP", "OPEN", "HIGH", "LOW", "CLOSE", "CHANGE", "VOLUME"]


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False),
                         errors="coerce")


def load_psx(summary: dict) -> pd.DataFrame:
    raw = pd.read_csv(config.PSX_CSV, dtype=str)
    ph = raw["SYMBOL"].str.contains("No data available", na=False)
    df = raw[~ph].copy()
    df["date"] = pd.to_datetime(df["Date"])
    for c in PSX_NUM:
        df[c] = _num(df[c])
    df["CHANGE_PCT"] = _num(df["CHANGE (%)"])
    summary["psx_placeholder_rows_dropped"] = int(ph.sum())

    integ_path = config.DATA_PROCESSED / "psx_date_integrity.csv"
    if not integ_path.exists():
        raise FileNotFoundError("Run `python -m preprocessing.data_inspection` first (creates psx_date_integrity.csv).")
    integ = pd.read_csv(integ_path, parse_dates=["date"])
    bad_dates = set(integ.loc[~integ["date_verified"], "date"])
    n_before = len(df)
    df = df[~df["date"].isin(bad_dates)]
    summary["psx_unverified_dates_dropped"] = len(bad_dates)
    summary["psx_rows_on_unverified_dates_dropped"] = int(n_before - len(df))

    if config.PSX_REPAIR_CSV.exists():
        rep = pd.read_csv(config.PSX_REPAIR_CSV, dtype=str)
        rep["date"] = pd.to_datetime(rep["Date"])
        for c in PSX_NUM:
            rep[c] = _num(rep[c])
        rep["CHANGE_PCT"] = _num(rep["CHANGE (%)"])
        rep = rep[~rep["date"].isin(set(df["date"]))].drop_duplicates(["date", "SYMBOL"])
        df = pd.concat([df, rep], ignore_index=True)
        summary["psx_repaired_dates_added"] = int(rep["date"].nunique())
    else:
        summary["psx_repaired_dates_added"] = 0

    df = df.drop_duplicates(["date", "SYMBOL"]).rename(columns={"SYMBOL": "symbol"})
    df["traded"] = (df["VOLUME"] > 0) & (df["OPEN"] > 0) & (df["HIGH"] > 0) & (df["LOW"] > 0) & (df["CLOSE"] > 0) \
        & (df["LDCP"] > 0)
    summary["psx_rows_no_trade"] = int((~df["traded"]).sum())
    return df[["date", "symbol", "LDCP", "OPEN", "HIGH", "LOW", "CLOSE", "CHANGE", "CHANGE_PCT", "VOLUME", "traded"]]


def load_nccpl(summary: dict) -> pd.DataFrame:
    raw = pd.read_csv(config.NCCPL_CSV, dtype=str)
    n0 = len(raw)
    df = raw.dropna(subset=["Date"]).drop_duplicates()
    summary["nccpl_rows_dropped_undated_or_duplicate"] = int(n0 - len(df))
    df["date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    out = pd.DataFrame({
        "date": df["date"], "symbol": df["Symbol"].str.strip(), "name": df["Name"].str.strip(),
        "nccpl_trade_volume": _num(df["Trade Volume"]),
        "uin_settlement_volume": _num(df["UIN Settlement Volume"]),
        "settlement_ratio_pct": _num(df[config.SETTLEMENT_COLUMN]),     # '-' -> NaN, never 0
    })
    summary["nccpl_settlement_ratio_dash_rows"] = int(out["settlement_ratio_pct"].isna().sum())
    return out.drop_duplicates(["date", "symbol"])


def classify_instruments(psx: pd.DataFrame, nc: pd.DataFrame) -> pd.DataFrame:
    names = nc.drop_duplicates("symbol", keep="last").set_index("symbol")["name"]
    syms = pd.Index(sorted(set(psx["symbol"])))
    rec = pd.DataFrame({"symbol": syms, "name": names.reindex(syms).values})
    by_name = rec["name"].fillna("").str.contains(NAME_EXCLUDE)
    by_code = rec["symbol"].str.contains(CODE_EXCLUDE)
    rec["instrument"] = np.where(by_name | by_code, "non_equity", "equity")
    rec["exclusion_reason"] = np.where(by_name, "name", np.where(by_code, "code", ""))
    return rec


def detect_symbol_renames(psx: pd.DataFrame, nc: pd.DataFrame, equities: list[str]) -> pd.DataFrame:
    """PSX historical pages label the whole history with the CURRENT ticker, NCCPL uses the ticker valid on
    each date (e.g. SHEL->WAFI, GHNL->GAL, PIAA->PIAHCLA). For a PSX equity whose NCCPL history starts late,
    find the NCCPL symbol that ended before that start and whose Trade Volume matches the PSX VOLUME on the
    earlier days (>= 15% of days within 0.1% and >= 5x the next-best candidate)."""
    nfirst = nc.groupby("symbol")["date"].min()
    nlast = nc.groupby("symbol")["date"].max()
    pfirst = psx[psx["traded"]].groupby("symbol")["date"].min()
    ntv = nc.set_index(["date", "symbol"])["nccpl_trade_volume"]
    rows = []
    for s in equities:
        if s not in pfirst.index:
            continue
        start = nfirst.get(s, pd.Timestamp.max)
        if start <= pfirst[s] + pd.Timedelta(days=30):
            continue
        pre = psx[(psx["symbol"] == s) & psx["traded"] & (psx["date"] < start)][["date", "VOLUME"]]
        if len(pre) < 20:
            continue
        cands = nlast[(nlast < start) & (nlast >= start - pd.Timedelta(days=15))].index
        scores = {}
        for c in cands:
            ref = ntv.reindex(pd.MultiIndex.from_arrays([pre["date"], [c] * len(pre)]))
            scores[c] = np.isclose(pre["VOLUME"].values, ref.values, rtol=1e-3).mean()
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best, best_hits = ranked[0] if ranked else (None, 0.0)
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        # unrelated symbols match on ~0-1% of days; require >=15% and >=5x the runner-up
        if best is not None and best_hits >= 0.15 and best_hits >= 5 * max(runner_up, 1e-9):
            rows.append({"psx_symbol": s, "nccpl_old_symbol": best, "old_symbol_last_date": nlast[best].date(),
                         "new_symbol_first_date": start.date(), "volume_match_share": round(best_hits, 3)})
    return pd.DataFrame(rows, columns=["psx_symbol", "nccpl_old_symbol", "old_symbol_last_date",
                                       "new_symbol_first_date", "volume_match_share"])


def apply_renames(nc: pd.DataFrame, renames: pd.DataFrame) -> pd.DataFrame:
    nc = nc.copy()
    for r in renames.itertuples():
        m = (nc["symbol"] == r.nccpl_old_symbol) & (nc["date"] < pd.Timestamp(r.new_symbol_first_date))
        nc.loc[m, "symbol"] = r.psx_symbol
    return nc.drop_duplicates(["date", "symbol"], keep="last")


def detect_duplicate_series(psx: pd.DataFrame, renames: pd.DataFrame) -> list[str]:
    """A PSX symbol that is the old ticker of a renamed company AND repeats the new ticker's rows is a
    duplicated series (e.g. PIAA duplicates PIAHCLA before the 2024 restructuring) -> drop it."""
    drop = []
    key = ["date", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]
    for r in renames.itertuples():
        old = psx[(psx["symbol"] == r.nccpl_old_symbol) & psx["traded"]][key]
        if old.empty:
            continue
        new = psx[(psx["symbol"] == r.psx_symbol) & psx["traded"]][key]
        same = old.merge(new, on=key).shape[0] / len(old)
        if same >= 0.5:
            drop.append(r.nccpl_old_symbol)
    return drop


def build_panel(psx: pd.DataFrame, nc: pd.DataFrame, equities: list[str]) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    calendar = pd.DatetimeIndex(sorted(nc["date"].unique()))
    verified_market_days = set(psx["date"])
    p = psx[psx["symbol"].isin(equities)]
    m = p.merge(nc.drop(columns=["name"]), on=["date", "symbol"], how="left")
    # reindex every equity to the full calendar so gaps are explicit rows
    idx = pd.MultiIndex.from_product([equities, calendar], names=["symbol", "date"])
    m = m.set_index(["symbol", "date"]).reindex(idx).reset_index()
    m["market_data_available"] = m["date"].isin(verified_market_days)
    m["traded"] = m["traded"].astype("boolean").fillna(False).astype(bool)
    m["settlement_missing"] = m["settlement_ratio_pct"].isna().astype(int)
    return m, calendar


def select_universe(panel: pd.DataFrame, summary: dict) -> pd.DataFrame:
    f1 = config.FOLDS[0]
    tr = panel[(panel["date"] >= config.DATA_START) & (panel["date"] <= f1["train_end"])]
    n_market_days = tr.loc[tr["market_data_available"], "date"].nunique()
    g = tr[tr["traded"]].assign(value=lambda d: d["CLOSE"] * d["VOLUME"]).groupby("symbol").agg(
        traded_days=("date", "size"), median_traded_value=("value", "median"),
        settlement_coverage=("settlement_missing", lambda s: 1 - s.mean()))
    g["train_coverage"] = g["traded_days"] / n_market_days
    eligible = g[g["train_coverage"] >= config.UNIVERSE_MIN_TRAIN_COVERAGE]
    uni = eligible.sort_values("median_traded_value", ascending=False).head(config.UNIVERSE_SIZE).reset_index()
    uni["liquidity_rank"] = np.arange(1, len(uni) + 1)
    summary["universe_selection_period"] = f"{config.DATA_START} .. {f1['train_end']} (fold-1 train only)"
    summary["universe_eligible_equities"] = int(len(eligible))
    summary["universe_size"] = int(len(uni))
    return uni


def main():
    summary: dict = {}
    psx = load_psx(summary)
    nc = load_nccpl(summary)
    inst = classify_instruments(psx, nc)
    equities = inst.loc[inst["instrument"] == "equity", "symbol"].tolist()
    renames = detect_symbol_renames(psx, nc, equities)
    nc = apply_renames(nc, renames)
    dup = detect_duplicate_series(psx, renames)
    equities = [s for s in equities if s not in dup]
    inst.loc[inst["symbol"].isin(dup), ["instrument", "exclusion_reason"]] = ["duplicate_series", "duplicate"]
    summary["symbol_renames_detected"] = renames.apply(
        lambda r: f"{r.nccpl_old_symbol}->{r.psx_symbol}", axis=1).tolist() if len(renames) else []
    summary["duplicate_psx_series_dropped"] = dup
    renames.to_csv(config.DATA_PROCESSED / "symbol_renames.csv", index=False)
    summary["psx_symbols"] = int(len(inst))
    summary["equity_symbols"] = int(len(equities))
    panel, calendar = build_panel(psx, nc, equities)
    summary["calendar_trading_days"] = int(len(calendar))
    summary["calendar_days_with_verified_psx"] = int(panel.loc[panel["market_data_available"], "date"].nunique())
    summary["calendar_days_missing_psx"] = summary["calendar_trading_days"] - summary["calendar_days_with_verified_psx"]

    uni = select_universe(panel, summary)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.DATA_STOCKS.mkdir(parents=True, exist_ok=True)
    inst.to_csv(config.DATA_PROCESSED / "instrument_classification.csv", index=False)
    panel.to_csv(config.DATA_PROCESSED / "merged_panel.csv", index=False)
    uni.to_csv(config.DATA_PROCESSED / "universe.csv", index=False)
    for old in config.DATA_STOCKS.glob("*.csv"):
        old.unlink()
    for sym, g in panel[panel["symbol"].isin(uni["symbol"])].groupby("symbol"):
        g.sort_values("date").to_csv(config.DATA_STOCKS / f"{sym}.csv", index=False)
    u = panel[panel["symbol"].isin(uni["symbol"])]
    summary["universe_rows"] = int(len(u))
    summary["universe_traded_rows"] = int(u["traded"].sum())
    summary["universe_settlement_missing_share_on_traded_days"] = round(
        float(u.loc[u["traded"], "settlement_missing"].mean()), 4)
    (config.DATA_PROCESSED / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Universe (top 15):", uni["symbol"].head(15).tolist())


if __name__ == "__main__":
    main()
