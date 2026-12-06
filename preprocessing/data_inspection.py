"""Step 0 - raw data inspection for PSX daily OHLCV and NCCPL UIN-wise settlement CSVs.

Reads both files as text first (so placeholder tokens such as 'No data available in table' or '-' are
counted rather than silently coerced), then reports shape, columns, dtypes, date range, symbols,
missingness, duplicates, symbol inconsistencies, invalid values / outliers, and join-key diagnostics.

Run:  python -m preprocessing.data_inspection
Output: printed report + results/data_inspection_report.md
"""
from __future__ import annotations

import io
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import config  # noqa: E402

PSX_NUM = ["LDCP", "OPEN", "HIGH", "LOW", "CLOSE", "CHANGE", "CHANGE (%)", "VOLUME"]
NCCPL_NUM = ["Trade Volume", "Trade Value", "UIN Settlement Volume", "UIN Settlement Value",
             "UIN Percentage Volume", "UIN Percentage Value"]
# Debt / government-security / sukuk style instrument codes (not ordinary equities).
NON_EQUITY_RE = re.compile(r"(?:TFC\d*$|^[A-Z]{3,}SC\d*$|^P\d{2}[A-Z]{3}\d{6}$|^PK\d{2}TB\d{6}$|^KFGB|GIS|GHS|FRR)")
# Rights-letter style codes (e.g. ASCR2, JSBLR1): ticker + "R" + digit.
RIGHTS_RE = re.compile(r"^[A-Z]{2,}R\d$")
DATE_AGREEMENT_MIN = 0.20  # min share of PSX VOLUME values equal to NCCPL Trade Volume on the same date


class Report:
    def __init__(self):
        self.buf = io.StringIO()

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line)
        self.buf.write(line + "\n")

    def h(self, title):
        self(f"\n## {title}\n")

    def table(self, df: pd.DataFrame | pd.Series):
        if isinstance(df, pd.Series):
            df = df.to_frame()
        self("```\n" + df.to_string() + "\n```")


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(),
                         errors="coerce")


def basic_profile(r: Report, name: str, raw: pd.DataFrame, num_cols, date_col, sym_col, date_fmt):
    r.h(f"{name}: structure")
    r(f"- shape: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    r(f"- columns: {list(raw.columns)}")
    inferred = pd.read_csv(io.StringIO(raw.head(5000).to_csv(index=False))).dtypes
    r("- dtypes as read by pandas (sample-inferred; object = text/mixed):")
    r.table(inferred.rename("dtype"))

    df = raw.copy()
    df["_date"] = pd.to_datetime(df[date_col], format=date_fmt, errors="coerce")
    for c in num_cols:
        df[c + "_num"] = to_num(df[c])

    r.h(f"{name}: dates and symbols")
    r(f"- date range: {df['_date'].min().date()} -> {df['_date'].max().date()}")
    r(f"- unique dates: {df['_date'].nunique():,}; unparseable/missing dates: {df['_date'].isna().sum()}")
    r(f"- unique symbols: {df[sym_col].nunique():,}")
    per_day = df.groupby("_date").size()
    r(f"- rows per date: min {per_day.min()}, median {per_day.median():.0f}, max {per_day.max()}")

    r.h(f"{name}: missing / placeholder values")
    miss = pd.DataFrame({
        "empty_NaN": raw.isna().sum(),
        "non_numeric_tokens": pd.Series({c: int((df[c + "_num"].isna() & raw[c].notna()).sum()) for c in num_cols}),
    }).fillna(0).astype(int)
    r.table(miss)
    for c in num_cols:
        tok = raw.loc[df[c + "_num"].isna() & raw[c].notna(), c].value_counts().head(3)
        if len(tok):
            r(f"  - {c}: tokens {tok.to_dict()}")

    r.h(f"{name}: duplicates")
    full = raw.duplicated().sum()
    key = df.duplicated(["_date", sym_col]).sum()
    key_conf = df[df.duplicated(["_date", sym_col], keep=False)].drop_duplicates().duplicated(
        ["_date", sym_col]).sum()
    r(f"- exact duplicate rows: {full:,}")
    r(f"- duplicate (date, symbol) keys: {key:,} (of which with CONFLICTING values: {key_conf:,})")

    r.h(f"{name}: symbol consistency")
    syms = pd.Series(raw[sym_col].dropna().unique())
    ws = syms[syms != syms.str.strip()]
    lc = syms[syms != syms.str.upper()]
    nonalnum = syms[~syms.str.fullmatch(r"[A-Za-z0-9]+")]
    noneq = syms[syms.str.contains(NON_EQUITY_RE)]
    r(f"- with leading/trailing whitespace: {len(ws)} {list(ws[:10])}")
    r(f"- not upper-case: {len(lc)} {list(lc[:10])}")
    r(f"- containing non-alphanumeric chars: {len(nonalnum)} {list(nonalnum[:10])}")
    rights = syms[syms.str.fullmatch(RIGHTS_RE)]
    r(f"- debt/govt-security/sukuk-like codes (TFC, SC, P01GIS..., PK12TB..., KFGB): {len(noneq)} e.g. {list(noneq[:8])}")
    r(f"- rights-letter-like codes (TICKER + R + digit): {len(rights)} e.g. {list(rights[:8])}")
    return df


def inspect_psx(r: Report):
    raw = pd.read_csv(config.PSX_CSV, dtype=str)
    df = basic_profile(r, "PSX OHLCV", raw, PSX_NUM, "Date", "SYMBOL", "%Y-%m-%d")
    ph = df["SYMBOL"].str.contains("No data available", na=False)
    r(f"- placeholder rows (SYMBOL='No data available in table'): {ph.sum()} on {df.loc[ph, '_date'].nunique()} dates")
    d = df[~ph].copy()
    o, h, l, c, v, ldcp = (d[x + "_num"] for x in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "LDCP"])

    r.h("PSX OHLCV: invalid values and outliers (placeholder rows excluded)")
    checks = {
        "HIGH < LOW": (h < l),
        "OPEN outside [LOW, HIGH]": (o < l - 1e-9) | (o > h + 1e-9),
        "CLOSE outside [LOW, HIGH]": (c < l - 1e-9) | (c > h + 1e-9),
        "any price <= 0": (d[[x + "_num" for x in ["OPEN", "HIGH", "LOW", "CLOSE"]]] <= 0).any(axis=1),
        "VOLUME == 0": (v == 0),
        "VOLUME < 0": (v < 0),
        "CHANGE != CLOSE - LDCP (|diff|>0.011)": ((c - ldcp) - d["CHANGE_num"]).abs() > 0.011,
    }
    r.table(pd.Series({k: int(m.sum()) for k, m in checks.items()}, name="rows"))
    pct = d["CHANGE (%)_num"]
    r("- CHANGE (%) quantiles:")
    r.table(pct.quantile([0, .001, .01, .5, .99, .999, 1]).round(2).rename("CHANGE (%)"))
    nt = (o == 0) & (h == 0) & (l == 0)
    r(f"- rows with OPEN=HIGH=LOW=0 (no trade that day; CLOSE carried from LDCP): {int(nt.sum()):,} "
      f"(of which VOLUME==0: {int((nt & (v == 0)).sum()):,})")
    r(f"- rows with CLOSE == 0 (matured/delisted instruments, -100% change): {int((c == 0).sum()):,}")
    sane = (o > 0) & (l > 0) & (c >= l - 1e-9) & (c <= h + 1e-9) & (v > 0)
    r(f"- CLOSE outside [LOW, HIGH] with OHLC all > 0 and VOLUME > 0: {int(((c < l - 1e-9) | (c > h + 1e-9))[(o > 0) & (l > 0) & (v > 0)].sum()):,} "
      f"(PSX CLOSE is a closing-session price; on thinly traded stocks it can stay at LDCP)")
    r(f"- 'clean traded' rows (all prices > 0, VOLUME > 0, LOW<=CLOSE<=HIGH): {int(sane.sum()):,}")
    r(f"- |CHANGE (%)| > 10 (beyond usual PSX circuit band, could be corporate action/ex-date/new listing): "
      f"{int((pct.abs() > 10).sum()):,} rows")
    r(f"- |CHANGE (%)| > 30: {int((pct.abs() > 30).sum()):,} rows")
    r("- VOLUME quantiles:")
    r.table(v.quantile([0, .01, .25, .5, .75, .99, .999, 1]).rename("VOLUME"))

    # LDCP continuity: LDCP should equal previous observed CLOSE when no trading day is missing.
    d = d.sort_values(["SYMBOL", "_date"])
    prev_close = d.groupby("SYMBOL")["CLOSE_num"].shift()
    ok = (d["LDCP_num"] - prev_close).abs() <= 0.011
    has_prev = prev_close.notna()
    r(f"- LDCP == previous observed CLOSE for {ok[has_prev].mean():.1%} of rows with a previous row "
      f"(mismatches reflect missing days, non-trading days for that stock, or price adjustments)")
    obs = d.groupby("SYMBOL").size()
    r(f"- observations per symbol: min {obs.min()}, median {obs.median():.0f}, max {obs.max()}; "
      f"symbols with >=500 rows: {(obs >= 500).sum()}")
    return d


def inspect_nccpl(r: Report):
    raw = pd.read_csv(config.NCCPL_CSV, dtype=str)
    df = basic_profile(r, "NCCPL UIN settlement", raw, NCCPL_NUM, "Date", "Symbol", "%d-%m-%Y")
    d = df.dropna(subset=["_date"]).drop_duplicates(subset=list(raw.columns))
    tv, sv = d["Trade Volume_num"], d["UIN Settlement Volume_num"]
    pv, pval = d["UIN Percentage Volume_num"], d["UIN Percentage Value_num"]

    r.h("NCCPL UIN settlement: invalid values and outliers (exact duplicates and undated row excluded)")
    recomputed = 100 * sv / tv.replace(0, np.nan)
    checks = {
        "UIN % Volume < 0 or > 100": (pv < 0) | (pv > 100),
        "UIN % Value < 0 or > 100": (pval < 0) | (pval > 100),
        "Settlement Volume > Trade Volume": sv > tv + 1e-6,
        "Trade Volume == 0": tv == 0,
        "UIN % Volume != 100*SettVol/TradeVol (|diff|>0.01)": (recomputed - pv).abs() > 0.01,
        "'-' in UIN % Volume": pv.isna(),
        "'-' in UIN % Value": pval.isna(),
    }
    r.table(pd.Series({k: int(m.sum()) for k, m in checks.items()}, name="rows"))
    r("- UIN Percentage Volume / Value distribution:")
    r.table(pd.concat([pv.describe(), pval.describe()], axis=1).round(2))
    r(f"- share of rows exactly 100%: volume {np.mean(pv == 100):.1%}, value {np.mean(pval == 100):.1%}")
    r(f"- correlation(UIN % Volume, UIN % Value): {pv.corr(pval):.3f}")
    dash = d[pv.isna()]
    r(f"- rows with '-' UIN % Volume: Trade Volume describe -> {dash['Trade Volume_num'].describe()[['min', '50%', 'max']].to_dict()}")
    return d


def inspect_join(r: Report, psx: pd.DataFrame, nc: pd.DataFrame):
    r.h("Join-key analysis: PSX (Date, SYMBOL) <-> NCCPL (Date, Symbol)")
    pdts, ndts = set(psx["_date"]), set(nc["_date"])
    r(f"- dates: PSX {len(pdts)}, NCCPL {len(ndts)}, common {len(pdts & ndts)}")
    only_n = sorted(ndts - pdts)
    only_p = sorted(pdts - ndts)
    r(f"- dates in NCCPL but missing from PSX: {len(only_n)} (first: {[str(x.date()) for x in only_n[:8]]})")
    r(f"- dates in PSX but missing from NCCPL: {len(only_p)} {[str(x.date()) for x in only_p[:8]]}")
    by_year = pd.DataFrame({
        "nccpl_dates": pd.Series(sorted(ndts)).dt.year.value_counts(),
        "psx_dates": pd.Series(sorted(pdts)).dt.year.value_counts(),
    }).sort_index()
    r.table(by_year)

    ps, ns = set(psx["SYMBOL"]), set(nc["Symbol"])
    r(f"- symbols: PSX {len(ps)}, NCCPL {len(ns)}, common {len(ps & ns)}")
    r(f"- PSX-only symbols: {len(ps - ns)} e.g. {sorted(ps - ns)[:15]}")
    r(f"- NCCPL-only symbols: {len(ns - ps)} e.g. {sorted(ns - ps)[:15]}")

    ncu = nc.drop_duplicates(["_date", "Symbol"])
    m = psx.merge(ncu, left_on=["_date", "SYMBOL"], right_on=["_date", "Symbol"], how="left", indicator=True)
    r(f"- PSX rows matched to NCCPL on (date, symbol): {(m['_merge'] == 'both').mean():.1%} "
      f"({(m['_merge'] == 'both').sum():,} / {len(m):,})")
    mm = m[m["_merge"] == "both"]
    ratio = mm["Trade Volume_num"] / mm["VOLUME_num"].replace(0, np.nan)
    r("- NCCPL 'Trade Volume' / PSX 'VOLUME' on matched rows (1.0 = same quantity):")
    r.table(ratio.quantile([.01, .05, .25, .5, .75, .95, .99]).round(3).rename("ratio"))
    r(f"- share of matched rows where ratio within 1%: {((ratio - 1).abs() < 0.01).mean():.1%}")
    nc_in_psxdates = nc[nc["_date"].isin(pdts)]
    m2 = nc_in_psxdates.merge(psx[["_date", "SYMBOL"]], left_on=["_date", "Symbol"],
                              right_on=["_date", "SYMBOL"], how="left", indicator=True)
    r(f"- NCCPL rows (on PSX dates) with no PSX row: {(m2['_merge'] == 'left_only').sum():,}")


def date_alignment(psx: pd.DataFrame, nc: pd.DataFrame) -> pd.DataFrame:
    """For every PSX date D and offset k in -2..2, share of PSX symbols (VOLUME>0) whose VOLUME equals NCCPL
    Trade Volume (rtol 0.1%) on the k-th NCCPL date relative to D. A healthy date peaks at k=0; a date whose
    table was saved from a stale page peaks at k=-1/-2 or has near-zero agreement everywhere."""
    ndates = np.array(sorted(nc["_date"].unique()))
    nd = {d: g.drop_duplicates("Symbol").set_index("Symbol")["Trade Volume_num"] for d, g in nc.groupby("_date")}
    cols = [f"agree_{k:+d}" for k in (-2, -1, 0, 1, 2)]
    rows = []
    for d, g in psx[psx["VOLUME_num"] > 0].groupby("_date"):
        i = int(np.searchsorted(ndates, np.datetime64(d)))       # first NCCPL date >= D
        same = i < len(ndates) and pd.Timestamp(ndates[i]) == d
        # NCCPL index for each offset: k<0 -> k-th previous NCCPL date, k>0 -> k-th next, 0 -> D itself.
        idx = {0: i if same else None}
        for k in (1, 2):
            idx[-k] = i - k
            idx[k] = i + k if same else i + k - 1
        rec = {"date": d, "date_in_nccpl": same}
        for k, j in idx.items():
            val = np.nan
            if j is not None and 0 <= j < len(ndates):
                ref = nd[pd.Timestamp(ndates[j])]
                gg = g[g["SYMBOL"].isin(ref.index)]
                if len(gg):
                    val = float(np.mean(np.isclose(gg["VOLUME_num"].values, ref.loc[gg["SYMBOL"]].values, rtol=1e-3)))
            rec[f"agree_{k:+d}"] = val
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["best_offset"] = out[cols].fillna(-1).values.argmax(axis=1) - 2
    out["date_verified"] = out["agree_+0"].fillna(0) >= DATE_AGREEMENT_MIN
    return out


def inspect_date_integrity(r: Report, psx: pd.DataFrame, nc: pd.DataFrame):
    r.h("PSX date integrity (cross-checked against NCCPL Trade Volume)")
    al = date_alignment(psx, nc)
    r(f"- same-date agreement (share of PSX volumes == NCCPL trade volume): median {al['agree_+0'].median():.2f}, "
      f"IQR {al['agree_+0'].quantile(.25):.2f}-{al['agree_+0'].quantile(.75):.2f}")
    r(f"- PSX dates whose best-matching NCCPL date is a PREVIOUS day (stale page saved under a new date): "
      f"{int((al['best_offset'] < 0).sum())}")
    r(f"- PSX dates with same-date agreement < {DATE_AGREEMENT_MIN:.0%} -> UNVERIFIED, excluded downstream: "
      f"{int((~al['date_verified']).sum())} of {len(al)}")
    r(f"- first unverified dates: {[str(x.date()) for x in al.loc[~al['date_verified'], 'date'][:12]]}")
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    al.to_csv(config.DATA_PROCESSED / "psx_date_integrity.csv", index=False)
    r(f"- per-date table saved to data/processed/psx_date_integrity.csv")


def main():
    r = Report()
    r("# Data Inspection Report - PSX OHLCV & NCCPL UIN-wise Settlement\n")
    r(f"Files: `{config.PSX_CSV.name}`, `{config.NCCPL_CSV.name}`. Fundamental data: not provided / excluded.")
    psx = inspect_psx(r)
    nc = inspect_nccpl(r)
    inspect_join(r, psx, nc)
    inspect_date_integrity(r, psx, nc)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS / "data_inspection_report.md"
    out.write_text(r.buf.getvalue(), encoding="utf-8")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
