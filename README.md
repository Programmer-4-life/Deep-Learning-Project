# Deep Learning-Based Multivariate Anomaly Detection in the Pakistan Stock Exchange (PSX)

Research code for an MS AI thesis. It asks whether **NCCPL UIN-wise settlement ratios** improve
deep-learning anomaly detection on PSX equities compared with price-only and price + volume models.

* Three architectures trained from scratch in PyTorch on CPU: **LSTM autoencoder**, **GRU autoencoder** and a
  **recurrent variational autoencoder**.
* Four feature sets: **E1** price, **E2** price + volume, **E3** price + settlement, **E4** all three.
* Chronological **expanding-window walk-forward** evaluation (3 folds). Normalisation is fitted on train data,
  thresholds on validation data, and the test set is used for neither.
* Outputs per day: an overall anomaly score, per-group (price / volume / settlement) reconstruction errors, a
  flag and a category.

No technical indicators, fundamentals, LLMs or pretrained models are used, and the system does not make price
predictions or give buy/sell signals.

> **An anomaly score is a statistical deviation from patterns learned on past data. It is not evidence of
> manipulation, insider trading or fraud.**

---

## 1. Installation

Requires Python 3.10+ (developed on 3.11). No GPU is needed.

```bash
cd psx-anomaly-detection
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Put the raw files in `data/raw/`:

| file | content |
|---|---|
| `psx_historical_data_clean.csv` | PSX daily table: SYMBOL, LDCP, OPEN, HIGH, LOW, CLOSE, CHANGE, CHANGE (%), VOLUME, Date |
| `NCCPL_UIN_Settlement.csv` | NCCPL "Sett Info UIN Wise": Date, Symbol, Name, Trade Volume/Value, UIN Settlement Volume/Value, UIN Percentage Volume/Value |

The fundamentals file is deliberately not used.

## 2. Running

```bash
python main.py                         # full pipeline: inspect -> clean -> eda -> features -> run -> aggregate -> figures -> findings
python main.py --stages inspect        # data quality report only
python main.py --stages run --workers 2 --models gru_ae --experiments E2 E4 --folds fold1
python main.py --symbols OGDC HUBC LUCK  # one stock or a small group (writes to results_<tag>/)
```

| stage | module | output |
|---|---|---|
| inspect | `preprocessing/data_inspection.py` | `results/data_inspection_report.md`, `data/processed/psx_date_integrity.csv` |
| clean | `preprocessing/data_cleaning.py` | `data/processed/merged_panel.csv`, `universe.csv`, `stocks/<SYMBOL>.csv`, `symbol_renames.csv`, `cleaning_summary.json` |
| eda | `experiments/eda.py` | `results/eda/*.csv`, `results/figures/eda/*.png` |
| features | `preprocessing/feature_engineering.py` | `data/processed/windows/fold*.npz` (+ meta, scalers) |
| run | `experiments/ablation_study.py` → `train.py`, `evaluate.py`, `anomaly_detection.py` | `results/checkpoints/`, `results/runs/` |
| aggregate | `experiments/ablation_study.py` | comparison, ablation, significance and prediction CSVs |
| figures | `visualization/plots.py` | `results/figures/results/`, `results/figures/stocks/` |
| findings | `experiments/findings.py` | `results/research_findings.md` |

**Runtime** on an i5-7th gen with 8 GB RAM: inspection, cleaning and features take about 2 minutes, EDA about
1 minute, and the full grid (36 trainings plus evaluation) about 1.5–2 hours with 3 parallel single-thread
workers. Training checkpoints every epoch, so an interrupted run resumes where it stopped and finished runs are
skipped. Each stock's data is stored and processed as its own file.

### 2.1 Presentation dashboard

An interactive, animated Streamlit dashboard presents the whole study. It reads the outputs in `results/` and
`data/processed/` and does not retrain anything:

```bash
pip install streamlit plotly
streamlit run dashboard/app.py
```

Pages: Overview, Data & quality, Method (animated architecture diagrams), Training (epoch-by-epoch loss replay),
Results (animated E1→E4 ablation and fold comparison, significance tests), Settlement deep-dive, Anomaly explorer
(per-stock view with an adjustable threshold, a test-period replay and a universe-wide "market pulse") and Findings.

### 2.2 Repairing the PSX scrape (recommended, run by you)

The inspection found that **65 PSX dates hold another day's table** (60 of them are copies of the previous
day) and **172 trading days are missing** from the PSX file. `preprocessing/psx_date_repair.py` re-downloads
only those dates:

```bash
python -m preprocessing.psx_date_repair --limit 3   # quick test
python -m preprocessing.psx_date_repair             # all target dates (resume-safe)
```

The script opens a **visible Chrome window**. If PSX shows a human-verification check, complete it by hand;
the script waits up to 3 minutes. For each date it sends the page's own `POST /historical` request, which
avoids the pagination and stale-page problem, and only keeps a date if its volumes match NCCPL's for that same
date. The original CSV is never changed: verified rows go to `data/raw/psx_repair.csv`, and the reason for each
accepted or rejected date goes to `psx_repair_log.csv`.

Then rebuild everything:

```bash
python main.py --fresh
```

---

## 3. Method

### 3.1 Data quality findings (from `results/data_inspection_report.md`)

* **PSX:** 393,576 rows, 795 symbols, 2022-06-01 to 2026-11-06. The file includes:
  * 52 `"No data available in table"` placeholder rows;
  * 7,472 rows with OPEN = HIGH = LOW = 0, meaning no trade that day (CLOSE is carried from LDCP);
  * 1,537 matured instruments with CLOSE = 0 (shown as −100%);
  * government securities, TFCs, sukuk, rights and preference shares mixed in with equities.
* **NCCPL:** 471,098 rows, 764 symbols, 1,100 trading days. It has 1,578 exact duplicate rows (none with
  conflicting values), 1 row without a date, and `-` in about 690 settlement cells. Internal consistency is
  perfect: percentages lie in [0, 100], settled volume never exceeds traded volume, and the percentage always
  equals settled ÷ traded.
* **Join key:** (Date, Symbol). PSX dates are `YYYY-MM-DD` and NCCPL dates are `DD-MM-YYYY`.
* **PSX date integrity:** each PSX date is checked by comparing its VOLUME column with NCCPL Trade Volume on
  the same and neighbouring dates. On a healthy day 47–77% of stocks match exactly (IQR). On 65 dates fewer
  than 20% match, and 60 of those match the *previous* NCCPL day instead. Those dates are excluded.
* **Ticker renames:** PSX labels the full history with today's ticker, while NCCPL uses the ticker valid on
  each date (for example SHEL→WAFI, GHNL→GAL, PIAA→PIAHCLA). 19 renames were detected automatically by
  volume matching, and 19 duplicated old-ticker PSX series were dropped.

### 3.2 Preprocessing

| raw field | transformation (no technical indicators) |
|---|---|
| OPEN, HIGH, LOW, CLOSE | `log(P_t / LDCP of the window's first day)`: raw OHLC levels rescaled within each window so Rs 2 and Rs 2,000 stocks share one scale |
| CLOSE, LDCP | `ret_cc = CLOSE / LDCP − 1`: close-to-close change against PSX's official previous close |
| HIGH, LOW, CLOSE | `range_rel = (HIGH − LOW) / CLOSE` |
| OPEN, CLOSE | `ret_oc = CLOSE / OPEN − 1` |
| VOLUME | `log(1 + VOLUME)`; `volume_change = log(1+V_t) − log(1+V_{t−1})` (log-scaled % change; the raw % change is in the outputs) |
| UIN Percentage Volume | `settlement_ratio` (%/100); `settlement_change` = day-on-day difference |

* **Missing settlement values** are never set to 0 or filled from the future. They stay NaN, get a
  `settlement_missing` flag as a model input, and are masked out of the loss and of every error score.
* **Gaps:** windows are 10 *observed* trading days of a stock, spanning at most 3 missing calendar days. A
  `gap_before` flag is an input. Day-to-day changes across a gap are masked rather than computed.
* **Normalisation:** robust z-score per stock and per feature, using the median and IQR/1.349 of that stock's
  **training** windows in the current fold, clipped at ±20. Each stock therefore has its own baseline for price
  scale, volume level and typical settlement ratio.
* **Universe:** the 100 most liquid ordinary equities by median traded value, among those with at least 80%
  of trading days present, measured only on the first fold's training period.

### 3.3 Splits (chronological, expanding window)

| fold | train | validation | test |
|---|---|---|---|
| fold1 | 2022-06-01 – 2024-06-30 | 2024-07 – 2024-12 | 2025-01 – 2025-06 |
| fold2 | 2022-06-01 – 2024-12-31 | 2025-01 – 2025-06 | 2025-07 – 2025-12 |
| fold3 | 2022-06-01 – 2025-06-30 | 2025-07 – 2025-12 | 2026-01 – 2026-11-06 |

A window belongs to the split of its last day. Windows may look back into earlier periods, which is past data
only. Each test day appears in exactly one fold.

### 3.4 Models (`models/`, hyperparameters in `config.py`)

| | encoder | bottleneck | decoder | loss | anomaly score |
|---|---|---|---|---|---|
| LSTM-AE | LSTM(64) | linear → 16 | latent repeated over 10 steps → LSTM(64) → linear | masked MSE | squared error on the last day |
| GRU-AE | GRU(64) | linear → 16 | same with GRU | masked MSE | squared error on the last day |
| VAE | GRU(64) | μ, log σ² ∈ R¹⁶ | GRU(64) → mean and log-variance per feature | masked Gaussian NLL + β·KL (β = 1, 5-epoch warm-up) | Monte-Carlo NLL (10 samples) on the last day, plus reconstruction error |

* **Inputs:** the experiment's features plus missingness flags. **Outputs:** the features only.
* **Training:** Adam (lr 1e-3, weight decay 1e-5), batch 256, up to 30 epochs, early stopping after 5 epochs
  without improvement in validation loss, gradient clipping at 1.0, seed 42, deterministic algorithms,
  1 CPU thread per run.
* **Normal-only training:** training windows whose maximum |z| is above the 99th percentile of the training
  distribution are dropped.

### 3.5 Anomaly detection

* **Online scoring:** day *t* is scored from the window that ends on *t*, so only past information is used.
* **Thresholds:** the 99th percentile of **validation** scores, both overall and per feature group.
* **Categories:** `price`, `volume`, `settlement`, any combination such as `price+settlement`, or
  `joint_pattern` (the overall score is high but no single group exceeds its own threshold).
* `*_anomaly_score` = group error ÷ group threshold, so values ≥ 1 are unusual for that group.

### 3.6 Evaluation

* **Real market data (unsupervised):** score distributions, flag rates, category mix, and overlap between
  feature sets (which days are flagged only when settlement features are included). No accuracy is claimed.
* **Expert validation:** no labels were available. `results/expert_validation_template.csv` is provided for
  an expert to fill in.
* **Synthetic injection** (`preprocessing/synthetic_anomalies.py`): 1% of test stock-days per type receive a
  price shock, volume spike, settlement shift, price–volume divergence, price–settlement divergence, or all
  three at once. Sizes are set relative to each stock's *training* variability. Metrics: precision, recall,
  F1 and FPR at the validation threshold; PR-AUC and ROC-AUC; detection delay. Windows that contain an injected
  day before their last day are excluded from the point metrics.
* **Statistics:** paired Wilcoxon signed-rank tests on PR-AUC, matched on (model, fold, anomaly type).

---

## 4. Deliverables

| # | deliverable | location |
|---|---|---|
| 1 | modular implementation | `preprocessing/`, `models/`, `experiments/`, `visualization/`, `main.py`, `config.py` |
| 2 | requirements | `requirements.txt` |
| 3 | README | this file |
| 4 | data inspection report | `results/data_inspection_report.md` |
| 5 | processed datasets | `data/processed/` (merged panel, per-stock files, windows), `data/synthetic/` |
| 6 | model checkpoints | `results/checkpoints/<fold>/<model>_<exp>.pt` (+ `.json` metadata, `_log.csv` training curves) |
| 7 | per-stock anomaly predictions | `results/predictions/<model>_<exp>_predictions.csv`; primary config per stock: `results/predictions/by_stock/<SYMBOL>.csv` |
| 8 | model comparison | `results/model_comparison.csv` (mean ± std over folds), `results/model_comparison_by_fold.csv` |
| 9 | feature ablation | `results/feature_ablation.csv`, `feature_ablation_by_model.csv`, `significance_tests.csv`, `settlement_overlap_real.csv`, `settlement_unique_anomalies.csv` |
| 10 | visualisations | `results/figures/{eda,results,stocks}/` |
| 11 | findings and limitations | `results/research_findings.md` |

Prediction columns: `date, symbol, close, volume, settlement_ratio_pct, overall_score, overall_anomaly_score,
price_anomaly_score, volume_anomaly_score, settlement_anomaly_score, price_error, volume_error,
settlement_error, recon_error, anomaly_flag, anomaly_category`, plus the raw daily changes and missingness
flags.

## 5. Assumptions

1. The **settlement ratio** is NCCPL `UIN Percentage Volume` (chosen by the author; its correlation with the
   value-based version is 0.999). It is read as the share of traded volume that NCCPL reports as settled at
   UIN level. No further institutional meaning is assumed.
2. **Volume** comes from PSX `VOLUME`. NCCPL `Trade Volume` matches it exactly on only about 60–70% of
   stock-days (different coverage), so it is not used as a feature.
3. A PSX date is valid only if at least 20% of its stock volumes equal NCCPL trade volume on the same date
   (healthy days: median 60%).
4. A stock-day with OPEN, HIGH or LOW = 0, or VOLUME = 0, is a non-trading day for that stock, not a
   zero-return day.
5. Rows where CLOSE lies outside [LOW, HIGH] (16k, mostly thinly traded stocks where CLOSE stays at LDCP) are
   kept as published.
6. Synthetic anomaly sizes (4–8 σ, volume ×5–15, settlement shift ≥ 15 pp) are design choices for a stress
   test, not estimates of real manipulation patterns.
7. Each configuration is trained with one seed because of the CPU budget. Variability is reported across folds.
