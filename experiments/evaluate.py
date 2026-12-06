"""Evaluation of one trained (model, experiment, fold).

Three clearly separated evaluation regimes:
  1. Unsupervised, real market data (test split) - NO ground-truth labels exist, so no accuracy is
     claimed. We report score distributions, flag rates and category mixes; flagged days are candidates
     for expert review, not proof of manipulation, insider trading or fraud.
  2. Expert-validated cases - none were available for this study. results/expert_validation_template.csv
     lets a domain expert label flagged cases later; evaluate_expert_labels() then scores them.
  3. Synthetic injection (controlled) - known labels on perturbed copies of the TEST split, using the
     threshold fixed on clean validation data. Metrics: precision, recall, F1, FPR, PR-AUC, ROC-AUC and
     detection delay.

Labelling for synthetic data: a window is POSITIVE if its last day is an injected day. Windows that contain
an injected day at an earlier position are 'contaminated' - excluded from point metrics (they are neither a
clean negative nor the injected day) but used for detection delay: delay = number of observed trading days
between the injected day and the first flagged day among the next WINDOW days (0 = same day).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from experiments.anomaly_detection import apply_thresholds, fit_thresholds, predictions_frame, score  # noqa: E402
from preprocessing.feature_engineering import FoldData, build_fold  # noqa: E402
from preprocessing.synthetic_anomalies import TYPES, Injector  # noqa: E402


def binary_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"n_pos": int(y.sum()), "n_neg": int((y == 0).sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
           "fpr": fp / (fp + tn) if fp + tn else 0.0}
    ok = ~np.isnan(s)
    if len(np.unique(y[ok])) == 2:
        out["pr_auc"] = float(average_precision_score(y[ok], s[ok]))
        out["roc_auc"] = float(roc_auc_score(y[ok], s[ok]))
        out["pr_auc_baseline"] = float(y[ok].mean())
    return out


def detection_delays(pred: pd.DataFrame, injected: dict) -> dict:
    """pred: per-window rows with symbol, date, anomaly_flag (all test windows incl. contaminated)."""
    delays, missed = [], 0
    for sym, dates in injected.items():
        g = pred[pred["symbol"] == sym].sort_values("date")
        if g.empty:
            continue
        gd, gf = g["date"].to_numpy(), g["anomaly_flag"].to_numpy()
        for d in dates:
            pos = np.searchsorted(gd, np.datetime64(d))
            seg = gf[pos:pos + config.WINDOW]
            if pos < len(gd) and gd[pos] == np.datetime64(d):
                hit = np.where(seg == 1)[0]
                if len(hit):
                    delays.append(int(hit[0]))
                else:
                    missed += 1
    n = len(delays) + missed
    return {"detected_within_window": len(delays) / n if n else np.nan,
            "mean_delay_days": float(np.mean(delays)) if delays else np.nan,
            "median_delay_days": float(np.median(delays)) if delays else np.nan,
            "n_injections_scored": n}


def synthetic_path(fold_name: str, kind: str) -> Path:
    return config.DATA_SYNTHETIC / f"{fold_name}_{kind}.npz"


def build_synthetic_sets(fold: dict, fd, symbols: list[str], force: bool = False):
    """Inject each anomaly type into the fold's TEST period once (independent of model/experiment), normalise
    with the clean fold's training scalers and cache to data/synthetic/."""
    for kind in TYPES:
        p = synthetic_path(fold["name"], kind)
        if p.exists() and not force:
            continue
        inj = Injector(kind, fold)
        sfd = build_fold(fold, symbols, scalers=fd.scalers, transform_raw=inj, keep_splits=("test",))
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, X=sfd.X, mask=sfd.mask, flags=sfd.flags, labels=sfd.labels,
                            contaminated=sfd.contaminated)
        sfd.meta[["symbol", "date"]].to_csv(p.with_suffix(".meta.csv"), index=False)
        pd.DataFrame([(s, d) for s, ds in inj.injected.items() for d in ds],
                     columns=["symbol", "injected_date"]).to_csv(p.with_suffix(".injections.csv"), index=False)
        print(f"  synthetic {fold['name']} {kind}: {int(sfd.labels.sum())} injected end-days, "
              f"{len(sfd.X)} windows")


def load_synthetic_sets(fold_name: str) -> dict:
    out = {}
    for kind in TYPES:
        p = synthetic_path(fold_name, kind)
        z = np.load(p)
        meta = pd.read_csv(p.with_suffix(".meta.csv"), parse_dates=["date"])
        inj = pd.read_csv(p.with_suffix(".injections.csv"), parse_dates=["injected_date"])
        injected = {s: sorted(g["injected_date"]) for s, g in inj.groupby("symbol")}
        sfd = FoldData(z["X"], z["mask"], z["flags"], np.array(["test"] * len(z["X"])), meta,
                       labels=z["labels"], contaminated=z["contaminated"].astype(bool))
        out[kind] = (sfd, injected)
    return out


def evaluate_run(model, model_name: str, exp: str, fold: dict, fd, syn_sets: dict, info: dict):
    """Returns (real_predictions_df, run_summary_dict, synthetic_rows_list, thresholds)."""
    va = np.where(fd.split == "val")[0]
    te = np.where(fd.split == "test")[0]
    val_scores = score(model, model_name, fd, exp, va)
    thr = fit_thresholds(val_scores, exp)
    test_scores = apply_thresholds(score(model, model_name, fd, exp, te), thr, exp)
    preds = predictions_frame(fd.meta.iloc[te], test_scores, model_name, exp, fold["name"])

    summary = {
        "model": model_name, "experiment": exp, "fold": fold["name"],
        "best_val_loss": info["best_val_loss"], "epochs_run": info["epochs_run"],
        "train_seconds": info["train_seconds"], "n_params": info["n_params"],
        "threshold_overall": thr["overall"],
        "val_score_median": float(val_scores["overall_score"].median()),
        "test_score_median": float(test_scores["overall_score"].median()),
        "test_score_p99": float(test_scores["overall_score"].quantile(0.99)),
        "val_recon_error_mean": float(val_scores["recon_error"].mean()),
        "test_recon_error_mean": float(test_scores["recon_error"].mean()),
        "test_recon_error_median": float(test_scores["recon_error"].median()),
        "real_test_windows": int(len(te)),
        "real_test_flag_rate": float(test_scores["anomaly_flag"].mean()),
    }
    for g in ["price", "volume", "settlement"]:
        summary[f"test_{g}_error_mean"] = float(test_scores[f"{g}_error"].mean()) if g in thr else np.nan
    cats = test_scores.loc[test_scores["anomaly_flag"] == 1, "anomaly_category"].value_counts(normalize=True)
    for c, v in cats.items():
        summary[f"real_cat_share_{c}"] = float(v)

    syn_rows = []
    for kind, (sfd, injected) in syn_sets.items():
        s_scores = apply_thresholds(score(model, model_name, sfd, exp, np.arange(len(sfd.X))), thr, exp)
        keep = ~sfd.contaminated
        row = {"model": model_name, "experiment": exp, "fold": fold["name"], "anomaly_type": kind,
               **binary_metrics(sfd.labels[keep], s_scores["overall_score"].to_numpy()[keep], thr["overall"])}
        allp = pd.concat([sfd.meta[["symbol", "date"]], s_scores[["anomaly_flag", "anomaly_category"]]], axis=1)
        row.update(detection_delays(allp, injected))
        pos_cat = s_scores.loc[(sfd.labels == 1) & (s_scores["anomaly_flag"] == 1), "anomaly_category"]
        row["top_category_on_detected"] = pos_cat.value_counts().idxmax() if len(pos_cat) else ""
        syn_rows.append(row)
    return preds, summary, syn_rows, thr


def evaluate_expert_labels(pred: pd.DataFrame, labels_csv: Path) -> dict:
    """labels_csv columns: symbol, date, expert_label (1 = confirmed anomalous, 0 = normal)."""
    lab = pd.read_csv(labels_csv, parse_dates=["date"]).dropna(subset=["expert_label"])
    m = pred.merge(lab, on=["symbol", "date"])
    if m.empty:
        return {"n_labelled": 0}
    # overall_anomaly_score = score / validation threshold, so the decision threshold is 1.0
    return {"n_labelled": len(m), **binary_metrics(m["expert_label"].astype(int).to_numpy(),
                                                   m["overall_anomaly_score"].to_numpy(), 1.0)}
