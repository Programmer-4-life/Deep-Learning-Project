"""Targeted repair of the PSX daily table for dates that are missing or hold the wrong day's data.

Why: data_inspection.py found PSX dates whose volumes match NCCPL's *previous* trading day (stale page
saved under a new date) and NCCPL trading days absent from the PSX file. The original Selenium scraper
typed a date, clicked Search and paged through a DataTable; if the AJAX reload was slow it re-read the
previous table.

How this fixes it:
  * opens dps.psx.com.pk/historical in a real (undetected) Chrome via SeleniumBase so the site's bot
    protection is satisfied,
  * for each target date sends the page's own request (POST /historical, form field date=YYYY-MM-DD)
    from inside the page and parses the full HTML table it returns - no pagination, no stale DOM,
  * accepts a date only if its VOLUME column agrees with NCCPL Trade Volume on the SAME date
    (same check and threshold as the inspection) and differs from the previous trading day,
  * appends accepted rows to data/raw/psx_repair.csv (resume-safe); rejected/empty dates are logged in
    data/raw/psx_repair_log.csv with the reason.

The original raw CSV is never modified. data_cleaning.py drops unverified dates from the original file
and adds the verified repaired dates.

Run:  python -m preprocessing.psx_date_repair            (all target dates)
      python -m preprocessing.psx_date_repair --limit 3  (quick test)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from preprocessing.data_inspection import DATE_AGREEMENT_MIN  # noqa: E402

URL = "https://dps.psx.com.pk/historical"
REPAIR_CSV = config.DATA_RAW / "psx_repair.csv"
REPAIR_LOG = config.DATA_RAW / "psx_repair_log.csv"
COLUMNS = ["SYMBOL", "LDCP", "OPEN", "HIGH", "LOW", "CLOSE", "CHANGE", "CHANGE (%)", "VOLUME", "Date"]
DELAY = 1.5
MAX_RETRIES = 3

FETCH_JS = """
const cb = arguments[arguments.length - 1];
fetch('/historical', {method: 'POST', credentials: 'same-origin',
  headers: {'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
            'X-Requested-With': 'XMLHttpRequest'},
  body: 'date=' + encodeURIComponent(arguments[0])})
 .then(r => r.text().then(t => cb(JSON.stringify({status: r.status, body: t}))))
 .catch(e => cb(JSON.stringify({status: -1, body: String(e)})));
"""


def load_nccpl_volumes() -> dict[pd.Timestamp, pd.Series]:
    n = pd.read_csv(config.NCCPL_CSV, dtype=str).dropna(subset=["Date"]).drop_duplicates()
    n["_date"] = pd.to_datetime(n["Date"], format="%d-%m-%Y")
    n["tv"] = pd.to_numeric(n["Trade Volume"].str.replace(",", ""), errors="coerce")
    return {d: g.drop_duplicates("Symbol").set_index("Symbol")["tv"] for d, g in n.groupby("_date")}


def target_dates(nccpl: dict) -> list[pd.Timestamp]:
    integ = pd.read_csv(config.DATA_PROCESSED / "psx_date_integrity.csv", parse_dates=["date"])
    verified = set(integ.loc[integ["date_verified"], "date"])
    unverified_psx = set(integ.loc[~integ["date_verified"], "date"])
    # every NCCPL trading day without verified PSX data, plus PSX dates not in NCCPL (to confirm holiday)
    return sorted((set(nccpl) - verified) | unverified_psx)


def agreement(df: pd.DataFrame, ref: pd.Series | None) -> float:
    if ref is None:
        return np.nan
    v = pd.to_numeric(df["VOLUME"].astype(str).str.replace(",", ""), errors="coerce")
    m = (v > 0) & df["SYMBOL"].isin(ref.index)
    if not m.any():
        return 0.0
    return float(np.mean(np.isclose(v[m].values, ref.loc[df.loc[m, "SYMBOL"]].values, rtol=1e-3)))


def parse_table(html: str, iso: str) -> pd.DataFrame:
    if "<table" not in html:
        return pd.DataFrame(columns=COLUMNS)
    t = pd.read_html(io.StringIO(html))[0]
    t.columns = [str(c).strip().upper() for c in t.columns]
    t = t.rename(columns={"CHANGE(%)": "CHANGE (%)"})
    missing = [c for c in COLUMNS[:-1] if c not in t.columns]
    if missing:
        raise RuntimeError(f"unexpected table columns {list(t.columns)}")
    t = t[COLUMNS[:-1]].copy()
    t = t[~t["SYMBOL"].astype(str).str.contains("No data available", na=False)]
    t = t[~t["SYMBOL"].astype(str).str.contains("-", na=False)]   # same rule as the original scraper
    t = t.drop_duplicates(subset=["SYMBOL"], keep="first")
    t["Date"] = iso
    return t


def open_page(sb):
    """Open the historical page. If the site shows a human-verification challenge, the user completes it
    manually in the browser window; the script just waits (up to 3 minutes) for the page to load."""
    sb.uc_open_with_reconnect(URL, reconnect_time=4)
    if not sb.is_element_present("#historicalDatePicker"):
        print("If a verification check is shown in the browser, please complete it there - waiting...")
    sb.wait_for_element_present("#historicalDatePicker", timeout=180)
    time.sleep(2)
    sb.driver.set_script_timeout(90)


def fetch(sb, iso: str) -> pd.DataFrame:
    raw = json.loads(sb.driver.execute_async_script(FETCH_JS, iso))
    if raw["status"] != 200:
        raise RuntimeError(f"HTTP {raw['status']}: {raw['body'][:120]}")
    return parse_table(raw["body"], iso)


def log(rec: dict):
    pd.DataFrame([rec]).to_csv(REPAIR_LOG, mode="a", header=not REPAIR_LOG.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from seleniumbase import SB

    nccpl = load_nccpl_volumes()
    todo = target_dates(nccpl)
    done = set()
    if REPAIR_CSV.exists():
        done |= set(pd.read_csv(REPAIR_CSV, usecols=["Date"])["Date"])
    if REPAIR_LOG.exists():
        lg = pd.read_csv(REPAIR_LOG)
        done |= set(lg.loc[lg["status"].isin(["holiday"]), "date"])
    todo = [d for d in todo if d.strftime("%Y-%m-%d") not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} PSX dates to repair.")
    ndates = sorted(nccpl)

    with SB(uc=True, test=False) as sb:   # visible browser window
        open_page(sb)
        for k, d in enumerate(todo, 1):
            iso = d.strftime("%Y-%m-%d")
            df = None
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    df = fetch(sb, iso)
                    break
                except Exception as e:  # network / bot-check / parse problems -> reload and retry
                    print(f"[{iso}] attempt {attempt} failed: {e}")
                    time.sleep(5 * attempt)
                    try:
                        open_page(sb)
                    except Exception as e2:
                        print(f"   reload failed: {e2}")
            if df is None:
                log({"date": iso, "status": "failed", "rows": 0, "agree_same": np.nan, "agree_prev": np.nan})
                continue
            ref = nccpl.get(d)
            prev = [x for x in ndates if x < d]
            a0 = agreement(df, ref)
            a1 = agreement(df, nccpl[prev[-1]]) if prev else np.nan
            if df.empty:
                status = "holiday" if ref is None else "empty"
            elif ref is None:
                status = "no_nccpl_reference"
            elif a0 >= DATE_AGREEMENT_MIN and not (a1 > a0):
                status = "ok"
            else:
                status = "rejected"
            if status == "ok":
                df.to_csv(REPAIR_CSV, mode="a", header=not REPAIR_CSV.exists(), index=False)
            log({"date": iso, "status": status, "rows": len(df), "agree_same": a0, "agree_prev": a1})
            print(f"[{iso}] {status}: {len(df)} rows, agree same-day {a0:.2f}, prev-day {a1:.2f} ({k}/{len(todo)})")
            time.sleep(DELAY)
    print("Finished. Re-run to retry failed/rejected dates.")


if __name__ == "__main__":
    main()
