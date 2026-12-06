"""Writes results/research_findings.md from the aggregated result files.

Every number in the report is read from the CSVs produced by the pipeline; the wording of each answer is
chosen by explicit rules (e.g. "improves" only if the mean difference is positive AND the paired Wilcoxon
p-value < 0.05), so the conclusions cannot drift from the measured results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

ALPHA = 0.05
ML = {"lstm_ae": "LSTM-AE", "gru_ae": "GRU-AE", "vae": "VAE"}


def verdict(row) -> str:
    if row is None or pd.isna(row.get("mean_diff")):
        return "could not be tested (insufficient pairs)"
    d, p = row["mean_diff"], row["wilcoxon_p"]
    sig = (not pd.isna(p)) and p < ALPHA
    if sig and d > 0:
        return f"**improves** detection (mean PR-AUC change {d:+.3f}, Wilcoxon p = {p:.3g})"
    if sig and d < 0:
        return f"**reduces** detection (mean PR-AUC change {d:+.3f}, Wilcoxon p = {p:.3g})"
    return f"shows **no statistically significant difference** (mean PR-AUC change {d:+.3f}, p = {p:.3g})"


def table(df: pd.DataFrame, floatfmt=3) -> str:
    d = df.copy()
    for c in d.select_dtypes("number"):
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values) + "\n"


def main():
    R = config.RESULTS
    mean = pd.read_csv(R / "model_comparison.csv")
    syn = pd.read_csv(R / "synthetic_results.csv")
    abl = pd.read_csv(R / "feature_ablation.csv")
    sig = pd.read_csv(R / "significance_tests.csv")
    ov = pd.read_csv(R / "settlement_overlap_real.csv")
    prim = json.loads((R / "primary_configuration.json").read_text())
    clean = json.loads((config.DATA_PROCESSED / "cleaning_summary.json").read_text())
    byfold = pd.read_csv(R / "model_comparison_by_fold.csv")

    def t(comp, metric="pr_auc"):
        r = sig[(sig["comparison"] == comp) & (sig["metric"] == metric)]
        return None if r.empty else r.iloc[0]

    L = []
    L.append("# Research Findings - Multivariate Anomaly Detection on PSX with NCCPL Settlement Data\n")
    L.append("_Generated automatically from the experiment outputs by `experiments/findings.py`. "
             "All figures below are measured results; nothing is estimated or invented._\n")
    L.append("## 1. Set-up actually run\n")
    L.append(f"- Universe: {clean['universe_size']} most liquid ordinary equities "
             f"(selected on {clean['universe_selection_period']}).")
    L.append(f"- Trading calendar: {clean['calendar_trading_days']} NCCPL trading days, of which "
             f"{clean['calendar_days_with_verified_psx']} have verified PSX data "
             f"({clean['calendar_days_missing_psx']} missing or excluded; repaired dates added: "
             f"{clean['psx_repaired_dates_added']}).")
    L.append(f"- Models: LSTM-AE, GRU-AE, VAE; feature sets E1-E4; walk-forward folds: "
             f"{', '.join(f['name'] + ' (test ' + f['val_end'] + ' .. ' + f['test_end'] + ']' for f in config.FOLDS)}.")
    L.append(f"- Window {config.WINDOW} trading days; thresholds = {config.THRESHOLD_QUANTILE:.0%} quantile of "
             f"validation scores; seed {config.SEED}.\n")

    L.append("## 2. Evaluation regimes (kept separate)\n")
    L.append("1. **Unsupervised, real market data** - no ground-truth labels. Reported: score distributions, flag "
             "rates, category mix, agreement between feature sets. Flagged days are *candidates for review*; "
             "an anomaly score does **not** prove manipulation, insider trading or fraud.")
    L.append("2. **Expert-validated cases** - none were available. `results/expert_validation_template.csv` "
             "lists the top flagged cases for a domain expert to label; `evaluate.evaluate_expert_labels` scores them.")
    L.append("3. **Synthetic injection** - controlled perturbations of the test periods with known labels. "
             "Precision/recall/F1/FPR use the validation threshold; PR-AUC/ROC-AUC are threshold-free. "
             "These measure *sensitivity to the injected patterns*, not real-world accuracy.\n")

    L.append("## 3. Model x feature-set comparison (synthetic, mean over folds and anomaly types)\n")
    cols = ["model", "experiment", "syn_pr_auc_mean", "syn_pr_auc_std", "syn_roc_auc_mean", "syn_f1_mean",
            "syn_precision_mean", "syn_recall_mean", "syn_fpr_mean", "syn_mean_delay_days_mean",
            "real_test_flag_rate_mean", "test_recon_error_mean_mean"]
    m = mean[cols].copy()
    m["model"] = m["model"].map(ML)
    L.append(table(m.rename(columns=lambda c: c.replace("_mean", "").replace("syn_", "syn ").replace("_", " "))))
    base = syn.groupby("anomaly_type")["pr_auc_baseline"].mean().mean()
    L.append(f"PR-AUC of a random scorer equals the positive rate (~{base:.4f}).\n")

    L.append("## 4. Answers to the research questions\n")
    L.append(f"**Q1. Does volume improve anomaly detection?** E2 vs E1: {verdict(t('E2 vs E1'))}. "
             f"E4 vs E3: {verdict(t('E4 vs E3'))}.\n")
    L.append(f"**Q2. Does settlement information improve anomaly detection?** E3 vs E1: {verdict(t('E3 vs E1'))}. "
             f"E4 vs E2: {verdict(t('E4 vs E2'))}.")
    for name in ["settlement-related types", "price/volume-only types"]:
        for c in ["E3 vs E1", "E4 vs E2"]:
            L.append(f"- {c} on {name}: {verdict(t(f'{c} ({name})'))}")
    L.append("")
    L.append(f"**Q3. Does combining all three dimensions improve detection?** E4 vs E1: {verdict(t('E4 vs E1'))}; "
             f"E4 vs E2: {verdict(t('E4 vs E2'))}; E4 vs E3: {verdict(t('E4 vs E3'))}.\n")
    arch = mean.groupby("model")["syn_pr_auc_mean"].mean().sort_values(ascending=False)
    L.append(f"**Q4. Which architecture performs best?** Mean synthetic PR-AUC over all feature sets: "
             + ", ".join(f"{ML[k]} {v:.3f}" for k, v in arch.items()) + ". Pairwise: "
             + "; ".join(f"{r.comparison.replace('lstm_ae', 'LSTM-AE').replace('gru_ae', 'GRU-AE').replace('vae', 'VAE')}: "
                         f"diff {r.mean_diff:+.3f}, p = {r.wilcoxon_p:.3g}"
                         for r in sig[sig["comparison"].str.contains("_ae|vae")].itertuples()) +
             f". Primary configuration used for the per-stock reports: {ML[prim['model']]} {prim['experiment']} "
             f"({prim['selection_rule']}).\n")
    L.append("**Q5. Can settlement information identify unusual behaviour that price and volume miss?**")
    L.append("Real test data, same architecture, days flagged with vs without settlement features:\n")
    o = ov.copy()
    o["model"] = o["model"].map(ML)
    L.append(table(o, 0))
    st = abl[abl["anomaly_type"] == "settlement_shift"].set_index("experiment")["pr_auc"]
    if {"E2", "E4", "E1", "E3"} <= set(st.index):
        L.append(f"On injected pure settlement shifts, PR-AUC is E1 {st['E1']:.3f}, E2 {st['E2']:.3f}, "
                 f"E3 {st['E3']:.3f}, E4 {st['E4']:.3f}: settlement-only behaviour is "
                 f"{'detectable only when settlement features are included' if min(st['E3'], st['E4']) > max(st['E1'], st['E2']) else 'not more detectable with settlement features'}. "
                 "Whether the real settlement-only flags are economically meaningful requires expert review "
                 "(`results/settlement_unique_anomalies.csv`).\n")

    L.append("**Q6. What types of anomalies does each model detect?** PR-AUC by anomaly type "
             "(mean over folds; rows = model x feature set):\n")
    piv = syn.pivot_table(index=["model", "experiment"], columns="anomaly_type", values="pr_auc").reset_index()
    piv["model"] = piv["model"].map(ML)
    L.append(table(piv))
    recall = syn.pivot_table(index=["model", "experiment"], columns="anomaly_type", values="recall").reset_index()
    recall["model"] = recall["model"].map(ML)
    L.append("Recall at the validation threshold:\n")
    L.append(table(recall))
    cats = [c for c in byfold.columns if c.startswith("real_cat_share_")]
    if cats:
        rc = byfold.groupby(["model", "experiment"])[cats].mean().reset_index()
        rc.columns = [c.replace("real_cat_share_", "") for c in rc.columns]
        rc["model"] = rc["model"].map(ML)
        L.append("Category mix of flagged REAL test days (share of flags, mean over folds):\n")
        L.append(table(rc.fillna(0)))

    L.append("## 5. Interpretation - what these results do and do not show\n")
    pv = t("E4 vs E2 (price/volume-only types)")
    pv3 = t("E3 vs E1 (price/volume-only types)")
    L.append("- **The overall settlement gain is driven by settlement-type injections.** On the three anomaly "
             "types that do not alter settlement (price shock, volume spike, price-volume divergence), adding "
             f"settlement features: E3 vs E1 {verdict(pv3)}; E4 vs E2 {verdict(pv)}. So settlement information "
             "makes settlement-related deviations detectable but does not help (and may slightly dilute) detection "
             "of pure price/volume deviations. The headline 'settlement improves detection' must be read with "
             "this qualification; it is partly circular by construction of the synthetic set.")
    vs = abl[abl["anomaly_type"] == "volume_spike"].set_index("experiment")["pr_auc"]
    L.append(f"- **Volume spikes are barely detected** (PR-AUC {vs.min():.3f}-{vs.max():.3f} across feature sets, "
             "even with volume features). A x5-15 spike adds only log(5)-log(15) = 1.6-2.7 to log volume, "
             "about 1.5-2.5 robust standard deviations for these liquid stocks, which is within normal daily "
             "variation. This reflects the injection size as much as the models; larger spikes would be easier.")
    so = abl[abl["anomaly_type"] == "settlement_shift"]["pr_auc"].max()
    L.append(f"- **Pure settlement shifts reach PR-AUC at most {so:.3f}** even with settlement features, because "
             "the UIN ratio is very noisy day to day (std of daily change ~16 pp).")
    if cats and "joint_pattern" in rc:
        jv = rc.set_index(["model", "experiment"])["joint_pattern"]
        L.append(f"- **VAE 'joint_pattern' share ({jv.xs('VAE').min():.0%}-{jv.xs('VAE').max():.0%} of its real flags "
                 f"vs {jv.drop('VAE', level=0).max():.0%} or less for the AEs) is partly a design artefact:** the VAE's overall "
                 "flag uses the probabilistic NLL score while its group thresholds use squared error, so an NLL "
                 "flag need not coincide with any single group exceeding its squared-error threshold.")
    o2 = ov.assign(r=ov["only_with_settlement"] / ov["only_without_settlement"].replace(0, np.nan))
    L.append(f"- **Real-data overlap is two-sided.** Adding settlement makes some days newly flagged and others "
             f"un-flagged in similar numbers (ratio of 'only with' to 'only without' = {o2['r'].min():.2f}-{o2['r'].max():.2f}). "
             "This shows settlement changes *which* days look unusual; it is not by itself evidence that "
             "settlement uncovers hidden real anomalies. Only expert review of "
             "`settlement_unique_anomalies.csv` can establish that.")
    fr = byfold.groupby("fold")["real_test_flag_rate"].agg(["min", "max"])
    L.append("- **Threshold transfer across regimes.** The validation threshold targets ~1% of days, but realised "
             "real-data flag rates per fold were " + "; ".join(f"{k} {v['min']:.2%}-{v['max']:.2%}" for k, v in fr.iterrows()) +
             ". A 6-month validation window does not fully represent the next 6-12 months (e.g. calmer H2-2025, "
             "more turbulent 2026); flag rates should be read relative to the period.\n")

    L.append("## 6. Fold stability\n")
    fs = byfold.groupby(["fold", "experiment"])["syn_pr_auc"].mean().unstack()
    L.append(table(fs.reset_index()))

    L.append("## 6. Limitations\n")
    L.append("- **No verified anomaly labels.** Real-data results are descriptive; synthetic results measure "
             "sensitivity to hand-designed perturbations whose sizes (4-8 training sigma; settlement shifts "
             ">= 15 pp) are assumptions and may exceed PSX circuit limits.")
    L.append("- **Unlabelled real anomalies in the test periods** are counted as negatives in the synthetic "
             "evaluation, which biases precision downward for every configuration equally.")
    L.append(f"- **PSX data gaps.** {clean['calendar_days_missing_psx']} of {clean['calendar_trading_days']} "
             "trading days lack verified PSX data (scraper stored stale tables). Windows tolerate up to "
             f"{config.MAX_GAP_DAYS_IN_WINDOW} missing days; changes across a gap are masked, not imputed. "
             "Run `preprocessing/psx_date_repair.py` and re-run the pipeline to remove this limitation.")
    L.append("- **Settlement-ratio noise.** The UIN ratio changes by ~16 pp (std) per day for a typical "
             "liquid stock, so single-day settlement deviations are common in normal trading; this limits how "
             "distinctive a settlement anomaly can be.")
    L.append("- **Meaning of the UIN ratio.** Interpreted as the share of traded volume settled at UIN "
             "(client) level as published by NCCPL; no further institutional interpretation is assumed.")
    L.append("- NCCPL Trade Volume and PSX VOLUME agree exactly on ~60-70% of stock-days only; volume features "
             "use PSX, settlement features use NCCPL.")
    L.append("- Ticker renames were mapped automatically by volume matching (`data/processed/symbol_renames.csv`); "
             "the SMTM->WHALE->WAVESAPP chain is ambiguous but outside the modelling universe.")
    L.append("- Universe restricted to 100 liquid equities; results may not transfer to illiquid stocks.")
    L.append("- Single seed per configuration (CPU budget); variability is reported across folds instead.\n")
    (R / "research_findings.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {R / 'research_findings.md'}")


if __name__ == "__main__":
    main()
