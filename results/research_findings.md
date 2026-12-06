# Research Findings - Multivariate Anomaly Detection on PSX with NCCPL Settlement Data

_Generated automatically from the experiment outputs by `experiments/findings.py`. All figures below are measured results; nothing is estimated or invented._

## 1. Set-up actually run

- Universe: 100 most liquid ordinary equities (selected on 2022-06-01 .. 2024-06-30 (fold-1 train only)).
- Trading calendar: 1100 NCCPL trading days, of which 871 have verified PSX data (229 missing or excluded; repaired dates added: 0).
- Models: LSTM-AE, GRU-AE, VAE; feature sets E1-E4; walk-forward folds: fold1 (test 2024-12-31 .. 2025-06-30], fold2 (test 2025-06-30 .. 2025-12-31], fold3 (test 2025-12-31 .. 2026-11-06].
- Window 10 trading days; thresholds = 99% quantile of validation scores; seed 42.

## 2. Evaluation regimes (kept separate)

1. **Unsupervised, real market data** - no ground-truth labels. Reported: score distributions, flag rates, category mix, agreement between feature sets. Flagged days are *candidates for review*; an anomaly score does **not** prove manipulation, insider trading or fraud.
2. **Expert-validated cases** - none were available. `results/expert_validation_template.csv` lists the top flagged cases for a domain expert to label; `evaluate.evaluate_expert_labels` scores them.
3. **Synthetic injection** - controlled perturbations of the test periods with known labels. Precision/recall/F1/FPR use the validation threshold; PR-AUC/ROC-AUC are threshold-free. These measure *sensitivity to the injected patterns*, not real-world accuracy.

## 3. Model x feature-set comparison (synthetic, mean over folds and anomaly types)

| model | experiment | syn pr auc | syn pr auc std | syn roc auc | syn f1 | syn precision | syn recall | syn fpr | syn delay days | real test flag rate | test recon error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GRU-AE | E1 | 0.171 | 0.031 | 0.764 | 0.201 | 0.180 | 0.278 | 0.016 | 1.473 | 0.016 | 0.384 |
| GRU-AE | E2 | 0.223 | 0.039 | 0.873 | 0.248 | 0.207 | 0.351 | 0.015 | 1.139 | 0.015 | 0.438 |
| GRU-AE | E3 | 0.257 | 0.029 | 0.827 | 0.280 | 0.237 | 0.430 | 0.019 | 0.951 | 0.019 | 0.454 |
| GRU-AE | E4 | 0.299 | 0.043 | 0.939 | 0.328 | 0.274 | 0.479 | 0.016 | 0.692 | 0.016 | 0.484 |
| LSTM-AE | E1 | 0.187 | 0.044 | 0.770 | 0.205 | 0.182 | 0.296 | 0.017 | 1.390 | 0.017 | 0.328 |
| LSTM-AE | E2 | 0.235 | 0.046 | 0.882 | 0.260 | 0.222 | 0.371 | 0.015 | 1.000 | 0.015 | 0.345 |
| LSTM-AE | E3 | 0.247 | 0.029 | 0.830 | 0.263 | 0.223 | 0.410 | 0.019 | 1.062 | 0.019 | 0.400 |
| LSTM-AE | E4 | 0.293 | 0.047 | 0.944 | 0.311 | 0.250 | 0.497 | 0.019 | 0.660 | 0.019 | 0.441 |
| VAE | E1 | 0.257 | 0.023 | 0.766 | 0.296 | 0.239 | 0.404 | 0.011 | 2.144 | 0.010 | 0.882 |
| VAE | E2 | 0.291 | 0.035 | 0.871 | 0.379 | 0.308 | 0.502 | 0.011 | 1.013 | 0.011 | 0.835 |
| VAE | E3 | 0.344 | 0.013 | 0.830 | 0.361 | 0.293 | 0.485 | 0.011 | 1.278 | 0.010 | 0.812 |
| VAE | E4 | 0.415 | 0.042 | 0.931 | 0.430 | 0.355 | 0.566 | 0.011 | 0.322 | 0.011 | 0.809 |

PR-AUC of a random scorer equals the positive rate (~0.0116).

## 4. Answers to the research questions

**Q1. Does volume improve anomaly detection?** E2 vs E1: **improves** detection (mean PR-AUC change +0.045, Wilcoxon p = 2.87e-06). E4 vs E3: **improves** detection (mean PR-AUC change +0.052, Wilcoxon p = 1.06e-07).

**Q2. Does settlement information improve anomaly detection?** E3 vs E1: **improves** detection (mean PR-AUC change +0.078, Wilcoxon p = 1.64e-05). E4 vs E2: **improves** detection (mean PR-AUC change +0.086, Wilcoxon p = 9.43e-05).
- E3 vs E1 on settlement-related types: **improves** detection (mean PR-AUC change +0.163, Wilcoxon p = 1.49e-08)
- E4 vs E2 on settlement-related types: **improves** detection (mean PR-AUC change +0.184, Wilcoxon p = 1.49e-08)
- E3 vs E1 on price/volume-only types: shows **no statistically significant difference** (mean PR-AUC change -0.007, p = 0.239)
- E4 vs E2 on price/volume-only types: **reduces** detection (mean PR-AUC change -0.012, Wilcoxon p = 0.0174)

**Q3. Does combining all three dimensions improve detection?** E4 vs E1: **improves** detection (mean PR-AUC change +0.130, Wilcoxon p = 3.23e-09); E4 vs E2: **improves** detection (mean PR-AUC change +0.086, Wilcoxon p = 9.43e-05); E4 vs E3: **improves** detection (mean PR-AUC change +0.052, Wilcoxon p = 1.06e-07).

**Q4. Which architecture performs best?** Mean synthetic PR-AUC over all feature sets: VAE 0.327, LSTM-AE 0.241, GRU-AE 0.237. Pairwise: GRU-AE vs LSTM-AE: diff -0.003, p = 0.286; VAE vs LSTM-AE: diff +0.086, p = 2.53e-09; VAE vs GRU-AE: diff +0.089, p = 2.2e-09. Primary configuration used for the per-stock reports: VAE E4 (highest mean synthetic PR-AUC across folds and anomaly types (E4)).

**Q5. Can settlement information identify unusual behaviour that price and volume miss?**
Real test data, same architecture, days flagged with vs without settlement features:

| model | with_settlement | without | flagged_with | flagged_without | only_with_settlement | only_without_settlement | both |
|---|---|---|---|---|---|---|---|
| GRU-AE | E3 | E1 | 655 | 564 | 228 | 137 | 427 |
| GRU-AE | E4 | E2 | 523 | 512 | 170 | 159 | 353 |
| LSTM-AE | E3 | E1 | 674 | 607 | 214 | 147 | 460 |
| LSTM-AE | E4 | E2 | 639 | 533 | 230 | 124 | 409 |
| VAE | E3 | E1 | 331 | 340 | 138 | 147 | 193 |
| VAE | E4 | E2 | 294 | 289 | 136 | 131 | 158 |

On injected pure settlement shifts, PR-AUC is E1 0.014, E2 0.014, E3 0.156, E4 0.185: settlement-only behaviour is detectable only when settlement features are included. Whether the real settlement-only flags are economically meaningful requires expert review (`results/settlement_unique_anomalies.csv`).

**Q6. What types of anomalies does each model detect?** PR-AUC by anomaly type (mean over folds; rows = model x feature set):

| model | experiment | combined | price_settlement_divergence | price_shock | price_volume_divergence | settlement_shift | volume_spike |
|---|---|---|---|---|---|---|---|
| GRU-AE | E1 | 0.331 | 0.323 | 0.327 | 0.022 | 0.013 | 0.011 |
| GRU-AE | E2 | 0.352 | 0.394 | 0.417 | 0.097 | 0.014 | 0.062 |
| GRU-AE | E3 | 0.507 | 0.497 | 0.346 | 0.017 | 0.165 | 0.011 |
| GRU-AE | E4 | 0.523 | 0.526 | 0.418 | 0.086 | 0.184 | 0.055 |
| LSTM-AE | E1 | 0.360 | 0.346 | 0.368 | 0.021 | 0.014 | 0.011 |
| LSTM-AE | E2 | 0.371 | 0.410 | 0.433 | 0.117 | 0.014 | 0.066 |
| LSTM-AE | E3 | 0.484 | 0.492 | 0.362 | 0.017 | 0.117 | 0.012 |
| LSTM-AE | E4 | 0.502 | 0.534 | 0.397 | 0.088 | 0.183 | 0.056 |
| VAE | E1 | 0.513 | 0.474 | 0.514 | 0.015 | 0.014 | 0.011 |
| VAE | E2 | 0.524 | 0.432 | 0.471 | 0.202 | 0.013 | 0.102 |
| VAE | E3 | 0.716 | 0.693 | 0.444 | 0.016 | 0.186 | 0.011 |
| VAE | E4 | 0.785 | 0.755 | 0.447 | 0.210 | 0.189 | 0.101 |

Recall at the validation threshold:

| model | experiment | combined | price_settlement_divergence | price_shock | price_volume_divergence | settlement_shift | volume_spike |
|---|---|---|---|---|---|---|---|
| GRU-AE | E1 | 0.542 | 0.553 | 0.525 | 0.015 | 0.022 | 0.011 |
| GRU-AE | E2 | 0.571 | 0.678 | 0.661 | 0.134 | 0.007 | 0.055 |
| GRU-AE | E3 | 0.780 | 0.816 | 0.610 | 0.014 | 0.348 | 0.011 |
| GRU-AE | E4 | 0.810 | 0.875 | 0.639 | 0.114 | 0.389 | 0.046 |
| LSTM-AE | E1 | 0.543 | 0.579 | 0.610 | 0.012 | 0.022 | 0.009 |
| LSTM-AE | E2 | 0.590 | 0.699 | 0.704 | 0.159 | 0.017 | 0.058 |
| LSTM-AE | E3 | 0.757 | 0.827 | 0.611 | 0.006 | 0.248 | 0.013 |
| LSTM-AE | E4 | 0.797 | 0.908 | 0.663 | 0.143 | 0.411 | 0.057 |
| VAE | E1 | 0.785 | 0.813 | 0.815 | 0.004 | 0.002 | 0.004 |
| VAE | E2 | 0.837 | 0.808 | 0.807 | 0.339 | 0.000 | 0.223 |
| VAE | E3 | 0.922 | 0.934 | 0.703 | 0.004 | 0.343 | 0.004 |
| VAE | E4 | 0.944 | 0.956 | 0.672 | 0.329 | 0.315 | 0.182 |

Category mix of flagged REAL test days (share of flags, mean over folds):

| model | experiment | price | price+volume | volume | joint_pattern | settlement | price+settlement | volume+settlement | price+volume+settlement |
|---|---|---|---|---|---|---|---|---|---|
| GRU-AE | E1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| GRU-AE | E2 | 0.802 | 0.094 | 0.078 | 0.027 | 0.000 | 0.000 | 0.000 | 0.000 |
| GRU-AE | E3 | 0.794 | 0.000 | 0.000 | 0.039 | 0.207 | 0.062 | 0.000 | 0.000 |
| GRU-AE | E4 | 0.704 | 0.055 | 0.034 | 0.030 | 0.136 | 0.033 | 0.059 | 0.005 |
| LSTM-AE | E1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LSTM-AE | E2 | 0.766 | 0.173 | 0.043 | 0.026 | 0.000 | 0.000 | 0.000 | 0.000 |
| LSTM-AE | E3 | 0.807 | 0.000 | 0.000 | 0.027 | 0.131 | 0.066 | 0.000 | 0.000 |
| LSTM-AE | E4 | 0.684 | 0.086 | 0.032 | 0.035 | 0.142 | 0.056 | 0.047 | 0.015 |
| VAE | E1 | 0.593 | 0.000 | 0.000 | 0.407 | 0.000 | 0.000 | 0.000 | 0.000 |
| VAE | E2 | 0.446 | 0.073 | 0.126 | 0.354 | 0.000 | 0.000 | 0.000 | 0.000 |
| VAE | E3 | 0.496 | 0.000 | 0.000 | 0.249 | 0.222 | 0.034 | 0.000 | 0.000 |
| VAE | E4 | 0.383 | 0.036 | 0.071 | 0.336 | 0.124 | 0.015 | 0.053 | 0.012 |

## 5. Interpretation - what these results do and do not show

- **The overall settlement gain is driven by settlement-type injections.** On the three anomaly types that do not alter settlement (price shock, volume spike, price-volume divergence), adding settlement features: E3 vs E1 shows **no statistically significant difference** (mean PR-AUC change -0.007, p = 0.239); E4 vs E2 **reduces** detection (mean PR-AUC change -0.012, Wilcoxon p = 0.0174). So settlement information makes settlement-related deviations detectable but does not help (and may slightly dilute) detection of pure price/volume deviations. The headline 'settlement improves detection' must be read with this qualification; it is partly circular by construction of the synthetic set.
- **Volume spikes are barely detected** (PR-AUC 0.011-0.077 across feature sets, even with volume features). A x5-15 spike adds only log(5)-log(15) = 1.6-2.7 to log volume, about 1.5-2.5 robust standard deviations for these liquid stocks, which is within normal daily variation. This reflects the injection size as much as the models; larger spikes would be easier.
- **Pure settlement shifts reach PR-AUC at most 0.185** even with settlement features, because the UIN ratio is very noisy day to day (std of daily change ~16 pp).
- **VAE 'joint_pattern' share (25%-41% of its real flags vs 4% or less for the AEs) is partly a design artefact:** the VAE's overall flag uses the probabilistic NLL score while its group thresholds use squared error, so an NLL flag need not coincide with any single group exceeding its squared-error threshold.
- **Real-data overlap is two-sided.** Adding settlement makes some days newly flagged and others un-flagged in similar numbers (ratio of 'only with' to 'only without' = 0.94-1.85). This shows settlement changes *which* days look unusual; it is not by itself evidence that settlement uncovers hidden real anomalies. Only expert review of `settlement_unique_anomalies.csv` can establish that.
- **Threshold transfer across regimes.** The validation threshold targets ~1% of days, but realised real-data flag rates per fold were fold1 0.62%-2.23%; fold2 0.31%-1.06%; fold3 1.01%-3.38%. A 6-month validation window does not fully represent the next 6-12 months (e.g. calmer H2-2025, more turbulent 2026); flag rates should be read relative to the period.

## 6. Fold stability

| fold | E1 | E2 | E3 | E4 |
|---|---|---|---|---|
| fold1 | 0.168 | 0.208 | 0.256 | 0.293 |
| fold2 | 0.223 | 0.259 | 0.296 | 0.341 |
| fold3 | 0.223 | 0.282 | 0.297 | 0.372 |

## 6. Limitations

- **No verified anomaly labels.** Real-data results are descriptive; synthetic results measure sensitivity to hand-designed perturbations whose sizes (4-8 training sigma; settlement shifts >= 15 pp) are assumptions and may exceed PSX circuit limits.
- **Unlabelled real anomalies in the test periods** are counted as negatives in the synthetic evaluation, which biases precision downward for every configuration equally.
- **PSX data gaps.** 229 of 1100 trading days lack verified PSX data (scraper stored stale tables). Windows tolerate up to 3 missing days; changes across a gap are masked, not imputed. Run `preprocessing/psx_date_repair.py` and re-run the pipeline to remove this limitation.
- **Settlement-ratio noise.** The UIN ratio changes by ~16 pp (std) per day for a typical liquid stock, so single-day settlement deviations are common in normal trading; this limits how distinctive a settlement anomaly can be.
- **Meaning of the UIN ratio.** Interpreted as the share of traded volume settled at UIN (client) level as published by NCCPL; no further institutional interpretation is assumed.
- NCCPL Trade Volume and PSX VOLUME agree exactly on ~60-70% of stock-days only; volume features use PSX, settlement features use NCCPL.
- Ticker renames were mapped automatically by volume matching (`data/processed/symbol_renames.csv`); the SMTM->WHALE->WAVESAPP chain is ambiguous but outside the modelling universe.
- Universe restricted to 100 liquid equities; results may not transfer to illiquid stocks.
- Single seed per configuration (CPU budget); variability is reported across folds instead.
