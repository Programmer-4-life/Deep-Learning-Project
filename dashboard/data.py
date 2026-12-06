"""Cached loaders for every artefact the pipeline writes. The dashboard only READS results; nothing is recomputed
or re-trained here, so every number shown comes from the experiment outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402

RES = ROOT / "results"
PROC = ROOT / "data" / "processed"

MODEL_LABEL = {"lstm_ae": "LSTM-AE", "gru_ae": "GRU-AE", "vae": "VAE"}
MODELS = list(MODEL_LABEL)
EXPS = list(cfg.EXPERIMENTS)
EXP_LABEL = {k: f"{k} · {v['name']}" for k, v in cfg.EXPERIMENTS.items()}
GROUPS = ["price", "volume", "settlement"]
ANOMALY_TYPES = ["price_shock", "volume_spike", "settlement_shift", "price_volume_divergence",
                 "price_settlement_divergence", "combined"]
TYPE_LABEL = {
    "price_shock": "Price shock",
    "volume_spike": "Volume spike",
    "settlement_shift": "Settlement shift",
    "price_volume_divergence": "Price–volume divergence",
    "price_settlement_divergence": "Price–settlement divergence",
    "combined": "Combined (all three)",
}
RANDOM_PR_AUC = 0.0116          # positive rate of the synthetic sets (research_findings.md)


def _label(df: pd.DataFrame) -> pd.DataFrame:
    if "model" in df.columns:
        df["Model"] = df["model"].map(MODEL_LABEL).fillna(df["model"])
    return df


@st.cache_data(show_spinner=False)
def read_csv(rel: str, **kw) -> pd.DataFrame:
    p = ROOT / rel
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_json(rel: str) -> dict:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def read_text(rel: str) -> str:
    p = ROOT / rel
    return p.read_text(encoding="utf-8") if p.exists() else ""


def comparison() -> pd.DataFrame:
    return _label(read_csv("results/model_comparison.csv"))


def by_fold() -> pd.DataFrame:
    return _label(read_csv("results/model_comparison_by_fold.csv"))


def synthetic() -> pd.DataFrame:
    return _label(read_csv("results/synthetic_results.csv"))


def significance() -> pd.DataFrame:
    return read_csv("results/significance_tests.csv")


def primary() -> dict:
    p = read_json("results/primary_configuration.json")
    return {"model": p.get("model", "vae"), "experiment": p.get("experiment", "E4"),
            "rule": p.get("selection_rule", "")}


@st.cache_data(show_spinner=False)
def training_logs() -> pd.DataFrame:
    frames = []
    for f in sorted((RES / "checkpoints").glob("fold*/*_log.csv")):
        model, exp = f.stem[: -len("_log")].rsplit("_", 1)
        d = pd.read_csv(f)
        d["model"], d["experiment"], d["fold"] = model, exp, f.parent.name
        frames.append(d)
    return _label(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False)
def run_summaries() -> pd.DataFrame:
    rows = []
    for f in sorted((RES / "runs").glob("fold*/*_summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        row = {k: v for k, v in s.items() if not isinstance(v, dict)}
        for g, v in (s.get("thresholds") or {}).items():
            row[f"thr_{g}"] = v
        rows.append(row)
    return _label(pd.DataFrame(rows)) if rows else pd.DataFrame()


@st.cache_data(show_spinner="Loading predictions…")
def predictions(model: str, exp: str) -> pd.DataFrame:
    p = RES / "predictions" / f"{model}_{exp}_predictions.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p, parse_dates=["date"])
    return d.sort_values(["symbol", "date"]).reset_index(drop=True)


def figure_paths(sub: str) -> list[Path]:
    return sorted((RES / "figures" / sub).glob("*.png"))
