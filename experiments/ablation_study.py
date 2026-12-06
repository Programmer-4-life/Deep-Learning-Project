"""Full experimental grid: 3 architectures x 4 feature sets (E1-E4) x walk-forward folds, plus aggregation
into the comparison / ablation tables that answer the research questions.

Every combination is trained and evaluated in its own process (CPU, 1 thread each, PARALLEL_RUNS at a time);
finished runs are skipped on re-run (resumable). Per-run outputs: results/runs/<fold>/<model>_<exp>_*.

Run:  python -m experiments.ablation_study                 (everything)
      python -m experiments.ablation_study --aggregate-only
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RUNS = config.RESULTS / "runs"
PRED_DIR = config.RESULTS / "predictions"
METRICS = ["precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "detected_within_window", "mean_delay_days"]


def run_paths(fold: str, model: str, exp: str) -> dict:
    d = RUNS / fold
    d.mkdir(parents=True, exist_ok=True)
    b = d / f"{model}_{exp}"
    return {"summary": b.with_name(b.name + "_summary.json"), "preds": b.with_name(b.name + "_predictions.csv"),
            "synthetic": b.with_name(b.name + "_synthetic.csv")}


def run_combo(model_name: str, exp: str, fold_name: str, force: bool = False) -> str:
    """Train (or load) and evaluate one combination. Executed in a worker process."""
    from experiments.evaluate import evaluate_run, load_synthetic_sets
    from experiments.train import load_trained, set_seed, train_one
    from preprocessing.feature_engineering import fold_path, load_fold

    p = run_paths(fold_name, model_name, exp)
    if p["summary"].exists() and not force:
        return f"[skip] {fold_name} {model_name} {exp}"
    set_seed()
    fold = next(f for f in config.FOLDS if f["name"] == fold_name)
    fd = load_fold(fold_path(fold_name))
    train_one(model_name, exp, fold_name, fd=fd, force=force, verbose=False)
    model, info = load_trained(model_name, exp, fold_name)
    preds, summary, syn_rows, thr = evaluate_run(model, model_name, exp, fold, fd, load_synthetic_sets(fold_name), info)
    preds.to_csv(p["preds"], index=False)
    pd.DataFrame(syn_rows).to_csv(p["synthetic"], index=False)
    summary["thresholds"] = thr
    p["summary"].write_text(json.dumps(summary, indent=2, default=float))
    return (f"[done] {fold_name} {model_name} {exp}: epochs {info['epochs_run']}, {info['train_seconds']}s, "
            f"real flag rate {summary['real_test_flag_rate']:.3%}, "
            f"synthetic mean PR-AUC {np.nanmean([r.get('pr_auc', np.nan) for r in syn_rows]):.3f}")


def prepare(symbols=None, folds=None, force_synthetic=False):
    from experiments.evaluate import build_synthetic_sets
    from preprocessing import feature_engineering as fe
    syms = fe.universe(symbols)
    for fold in config.FOLDS:
        if folds and fold["name"] not in folds:
            continue
        if not fe.fold_path(fold["name"]).exists():
            fe.main(symbols, [fold["name"]])
        fd = fe.load_fold(fe.fold_path(fold["name"]))
        build_synthetic_sets(fold, fd, syms, force=force_synthetic)


def run_grid(models=None, exps=None, folds=None, workers=config.PARALLEL_RUNS, force=False):
    combos = [(m, e, f["name"]) for f in config.FOLDS if not folds or f["name"] in folds
              for m in (models or config.MODELS) for e in (exps or list(config.EXPERIMENTS))]
    print(f"{len(combos)} combinations, {workers} parallel workers")
    if workers <= 1:
        for c in combos:
            print(run_combo(*c, force=force), flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_combo, *c, force): c for c in combos}
        for fu in as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception as e:  # report and continue with the rest of the grid
                print(f"[FAILED] {futs[fu]}: {e!r}", flush=True)


# ----------------------------------------------------------------------------------------------- aggregation
def _paired_test(df: pd.DataFrame, a: str, b: str, metric: str) -> dict:
    """Wilcoxon signed-rank test, pairs matched on (model, fold, anomaly_type): b - a."""
    pa = df[df["experiment"] == a].set_index(["model", "fold", "anomaly_type"])[metric]
    pb = df[df["experiment"] == b].set_index(["model", "fold", "anomaly_type"])[metric]
    j = pd.concat([pa, pb], axis=1, keys=["a", "b"]).dropna()
    diff = j["b"] - j["a"]
    res = {"comparison": f"{b} vs {a}", "metric": metric, "n_pairs": len(j),
           "mean_a": j["a"].mean(), "mean_b": j["b"].mean(), "mean_diff": diff.mean(),
           "median_diff": diff.median(), "share_b_better": float((diff > 0).mean()) if len(j) else np.nan}
    try:
        res["wilcoxon_p"] = float(wilcoxon(diff).pvalue) if len(j) >= 6 and (diff != 0).any() else np.nan
    except ValueError:
        res["wilcoxon_p"] = np.nan
    return res


def aggregate():
    summaries = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/*_summary.json"))]
    if not summaries:
        print("No finished runs to aggregate.")
        return
    S = pd.DataFrame([{k: v for k, v in s.items() if k != "thresholds"} for s in summaries])
    syn = pd.concat([pd.read_csv(p) for p in sorted(RUNS.glob("*/*_synthetic.csv"))], ignore_index=True)
    syn.to_csv(config.RESULTS / "synthetic_results.csv", index=False)

    macro = syn.groupby(["model", "experiment", "fold"])[METRICS].mean().add_prefix("syn_").reset_index()
    comp = S.merge(macro, on=["model", "experiment", "fold"], how="left")
    comp.to_csv(config.RESULTS / "model_comparison_by_fold.csv", index=False)
    keycols = ["best_val_loss", "test_recon_error_mean", "real_test_flag_rate"] + [f"syn_{m}" for m in METRICS]
    mean = comp.groupby(["model", "experiment"])[keycols].agg(["mean", "std"])
    mean.columns = [f"{a}_{b}" for a, b in mean.columns]
    mean = mean.reset_index()
    mean.to_csv(config.RESULTS / "model_comparison.csv", index=False)

    # feature-group ablation: experiment x anomaly type (mean over architectures and folds)
    abl = syn.groupby(["experiment", "anomaly_type"])[["pr_auc", "roc_auc", "f1", "recall", "precision", "fpr",
                                                         "mean_delay_days"]].mean().reset_index()
    abl.to_csv(config.RESULTS / "feature_ablation.csv", index=False)
    abl_model = syn.groupby(["model", "experiment", "anomaly_type"])[["pr_auc", "f1", "recall"]].mean().reset_index()
    abl_model.to_csv(config.RESULTS / "feature_ablation_by_model.csv", index=False)

    tests = []
    for metric in ["pr_auc", "f1"]:
        for a, b in [("E1", "E2"), ("E1", "E3"), ("E2", "E4"), ("E3", "E4"), ("E1", "E4"), ("E2", "E3")]:
            tests.append(_paired_test(syn, a, b, metric))
    # settlement contribution restricted to settlement-related anomaly types / to price+volume types
    sett_types = ["settlement_shift", "price_settlement_divergence", "combined"]
    pv_types = ["price_shock", "volume_spike", "price_volume_divergence"]
    for name, types in [("settlement-related types", sett_types), ("price/volume-only types", pv_types)]:
        sub = syn[syn["anomaly_type"].isin(types)]
        for a, b in [("E1", "E3"), ("E2", "E4")]:
            r = _paired_test(sub, a, b, "pr_auc")
            r["comparison"] += f" ({name})"
            tests.append(r)
    for a, b in combinations(config.MODELS, 2):               # architecture comparison, matched on exp/fold/type
        x = syn.set_index(["experiment", "fold", "anomaly_type", "model"])["pr_auc"].unstack("model").dropna()
        d = x[b] - x[a]
        tests.append({"comparison": f"{b} vs {a}", "metric": "pr_auc", "n_pairs": len(d), "mean_a": x[a].mean(),
                      "mean_b": x[b].mean(), "mean_diff": d.mean(), "median_diff": d.median(),
                      "share_b_better": float((d > 0).mean()),
                      "wilcoxon_p": float(wilcoxon(d).pvalue) if len(d) >= 6 and (d != 0).any() else np.nan})
    pd.DataFrame(tests).to_csv(config.RESULTS / "significance_tests.csv", index=False)

    # predictions: one CSV per model x experiment, all test folds (each date is in exactly one test fold)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    allp = []
    for m in config.MODELS:
        for e in config.EXPERIMENTS:
            fs = sorted(RUNS.glob(f"*/{m}_{e}_predictions.csv"))
            if fs:
                df = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in fs], ignore_index=True)
                df.to_csv(PRED_DIR / f"{m}_{e}_predictions.csv", index=False)
                allp.append(df)
    P = pd.concat(allp, ignore_index=True)

    # settlement-unique real anomalies: flagged with settlement (E3/E4) but not without it (E1/E2), same model
    key = ["model", "fold", "symbol", "date"]
    flags = P.pivot_table(index=key, columns="experiment", values="anomaly_flag", aggfunc="first").reset_index()
    rows = []
    for m, g in flags.groupby("model"):
        for with_s, without in [("E3", "E1"), ("E4", "E2")]:
            if with_s in g and without in g:
                rows.append({"model": m, "with_settlement": with_s, "without": without,
                             "flagged_with": int(g[with_s].sum()), "flagged_without": int(g[without].sum()),
                             "only_with_settlement": int(((g[with_s] == 1) & (g[without] == 0)).sum()),
                             "only_without_settlement": int(((g[with_s] == 0) & (g[without] == 1)).sum()),
                             "both": int(((g[with_s] == 1) & (g[without] == 1)).sum())})
    pd.DataFrame(rows).to_csv(config.RESULTS / "settlement_overlap_real.csv", index=False)
    uniq = flags[(flags["E4"] == 1) & (flags["E2"] == 0)] if {"E4", "E2"} <= set(flags) else flags.iloc[:0]
    detail = P[P["experiment"] == "E4"].merge(uniq[key], on=key)
    detail.sort_values("overall_anomaly_score", ascending=False).to_csv(
        config.RESULTS / "settlement_unique_anomalies.csv", index=False)

    # primary configuration = best architecture by mean synthetic PR-AUC on E4
    best_model = mean[mean["experiment"] == "E4"].sort_values("syn_pr_auc_mean", ascending=False)["model"].iloc[0]
    best = P[(P["model"] == best_model) & (P["experiment"] == "E4")].sort_values(["symbol", "date"])
    bdir = PRED_DIR / "by_stock"
    bdir.mkdir(exist_ok=True)
    for old in bdir.glob("*.csv"):
        old.unlink()
    for sym, g in best.groupby("symbol"):
        g.to_csv(bdir / f"{sym}.csv", index=False)
    (config.RESULTS / "primary_configuration.json").write_text(json.dumps(
        {"model": best_model, "experiment": "E4",
         "selection_rule": "highest mean synthetic PR-AUC across folds and anomaly types (E4)"}, indent=2))
    top = best[best["anomaly_flag"] == 1].sort_values("overall_anomaly_score", ascending=False).head(200)
    tmpl = top[["symbol", "date", "close", "volume", "settlement_ratio_pct", "overall_anomaly_score",
                "anomaly_category"]].copy()
    tmpl["expert_label"] = ""
    tmpl["expert_notes"] = ""
    tmpl.to_csv(config.RESULTS / "expert_validation_template.csv", index=False)
    print(mean.round(4).to_string())
    print(f"Primary configuration: {best_model} E4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--experiments", nargs="*")
    ap.add_argument("--folds", nargs="*")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--workers", type=int, default=config.PARALLEL_RUNS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    if not a.aggregate_only:
        prepare(a.symbols, a.folds)
        run_grid(a.models, a.experiments, a.folds, a.workers, a.force)
    aggregate()
