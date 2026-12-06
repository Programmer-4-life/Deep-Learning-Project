"""All figures (matplotlib, static PNG for the thesis).

Colour rules: experiments E1-E4 always use the same categorical slot (never cycled); anomalies use the
reserved 'critical' red AND a distinct marker shape (never colour alone); magnitude heatmaps use one blue
ramp; one y-axis per panel (multi-measure views are stacked panels, never dual axes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
EXP_COLOR = {"E1": SERIES[0], "E2": SERIES[1], "E3": SERIES[2], "E4": SERIES[3]}
MODEL_COLOR = {"lstm_ae": SERIES[0], "gru_ae": SERIES[1], "vae": SERIES[2]}
MODEL_LABEL = {"lstm_ae": "LSTM-AE", "gru_ae": "GRU-AE", "vae": "VAE"}
CRITICAL = "#d03b3b"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
CAT_COLOR = {"price": SERIES[0], "volume": SERIES[1], "settlement": SERIES[2], "joint_pattern": SERIES[6]}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 1.4, "figure.dpi": 110,
    })


def save(fig, name: str, sub: str = ""):
    out = config.FIGURES / sub
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def _clip(s: pd.Series, lo=0.005, hi=0.995):
    """Central 99% of the values (tails dropped, not piled into edge bins) - stated in the axis labels."""
    s = s.dropna()
    return s[s.between(s.quantile(lo), s.quantile(hi))]


# ------------------------------------------------------------------------------------------------- EDA
def eda_distributions(df: pd.DataFrame):
    style()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, (c, t) in zip(ax, [("ret_cc", "Close-to-close change"), ("ret_oc", "Open-to-close change"),
                              ("range_rel", "Intraday range / close")]):
        a.hist(_clip(df[c]) * 100, bins=120, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
        a.set_yscale("log"), a.set_title(t), a.set_xlabel("% (central 99% of days)")
    ax[0].set_ylabel("stock-days (log scale)")
    save(fig, "eda_price_distributions", "eda")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(df["log_volume"].dropna(), bins=100, color=SERIES[1], edgecolor=SURFACE, linewidth=0.3)
    ax[0].set_title("Daily volume"), ax[0].set_xlabel("log(1 + volume)")
    ax[1].hist(_clip(df["volume_change"]), bins=120, color=SERIES[1], edgecolor=SURFACE, linewidth=0.3)
    ax[1].set_yscale("log"), ax[1].set_title("Daily volume change"), ax[1].set_xlabel("log(V_t / V_t-1)")
    save(fig, "eda_volume_distributions", "eda")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].hist(df["settlement_ratio_pct"].dropna(), bins=100, color=SERIES[2], edgecolor=SURFACE, linewidth=0.3)
    ax[0].set_title("UIN settlement ratio"), ax[0].set_xlabel("% of traded volume")
    ax[1].hist(_clip(df["settlement_change_pp"]), bins=120, color=SERIES[2], edgecolor=SURFACE, linewidth=0.3)
    ax[1].set_yscale("log"), ax[1].set_title("Daily settlement-ratio change"), ax[1].set_xlabel("percentage points (central 99%)")
    med = df.groupby("symbol")["settlement_ratio_pct"].median().sort_values()
    ax[2].barh(range(len(med)), med.values, color=SERIES[2], height=0.9)
    ax[2].set_yticks([]), ax[2].set_title("Median ratio per stock (100 stocks)"), ax[2].set_xlabel("%")
    save(fig, "eda_settlement_distributions", "eda")


def eda_relationships(df: pd.DataFrame):
    style()
    pairs = [("volume_z", "abs_ret", "Volume (per-stock z)", "|close-to-close change| %", "eda_price_vs_volume"),
             ("settlement_ratio_pct", "abs_ret", "Settlement ratio %", "|close-to-close change| %",
              "eda_price_vs_settlement"),
             ("volume_z", "settlement_ratio_pct", "Volume (per-stock z)", "Settlement ratio %",
              "eda_volume_vs_settlement")]
    d = df.assign(abs_ret=df["ret_cc"].abs() * 100)
    for x, y, xl, yl, name in pairs:
        s = d[[x, y]].dropna()
        s = s[(s[x].between(*s[x].quantile([.001, .999]))) & (s[y].between(*s[y].quantile([.001, .999])))]
        fig, a = plt.subplots(figsize=(5.2, 4))
        hb = a.hexbin(s[x], s[y], gridsize=60, cmap=BLUES, bins="log", mincnt=1, linewidths=0)
        fig.colorbar(hb, ax=a, label="stock-days (log)")
        rho = s[x].corr(s[y], method="spearman")
        a.set_xlabel(xl), a.set_ylabel(yl), a.set_title(f"{yl.split(' %')[0]} vs {xl.split(' (')[0]} (Spearman {rho:.2f})")
        save(fig, name, "eda")


def eda_rolling(df: pd.DataFrame, symbols: list[str]):
    style()
    fig, ax = plt.subplots(3, len(symbols), figsize=(3.4 * len(symbols), 7), sharex="col")
    for j, sym in enumerate(symbols):
        g = df[df["symbol"] == sym].set_index("date").sort_index()
        for i, (c, lab, col) in enumerate([("ret_cc", "close change %", SERIES[0]),
                                            ("log_volume", "log volume", SERIES[1]),
                                            ("settlement_ratio_pct", "settlement %", SERIES[2])]):
            v = g[c] * (100 if c == "ret_cc" else 1)
            r = v.rolling(20, min_periods=15)
            a = ax[i, j]
            a.fill_between(v.index, r.quantile(0.05), r.quantile(0.95), color=col, alpha=0.18, linewidth=0,
                           label="rolling 20-day 5-95%")
            a.plot(v.index, r.median(), color=col, linewidth=1.4, label="rolling 20-day median")
            a.scatter(v.index, v, s=2, color=INK2, alpha=0.35, linewidths=0)
            if j == 0:
                a.set_ylabel(lab)
            if i == 0:
                a.set_title(sym)
            a.tick_params(axis="x", rotation=30)
    ax[0, 0].legend(loc="upper left", fontsize=7)
    save(fig, "eda_rolling_20day", "eda")


def eda_candidates(counts: pd.DataFrame):
    style()
    top = counts.sort_values("total", ascending=False).head(25)
    cols = [c for c in ["price", "volume", "settlement"] if c in top]
    fig, a = plt.subplots(figsize=(9, 4.5))
    left = np.zeros(len(top))
    for c in cols:
        a.barh(top["symbol"], top[c], left=left, color=CAT_COLOR[c], label=c, height=0.75,
               edgecolor=SURFACE, linewidth=1)
        left += top[c].values
    a.invert_yaxis(), a.legend(ncol=3, loc="lower right"), a.set_xlabel("candidate days (|rolling robust z| > 4)")
    a.set_title("EDA anomaly candidates by stock and dimension (top 25)")
    save(fig, "eda_stockwise_candidates", "eda")


# --------------------------------------------------------------------------------------- results figures
def break_gaps(g: pd.DataFrame, max_days: int = 7) -> pd.DataFrame:
    """Insert NaN rows where consecutive scored dates are > max_days apart, so lines break instead of
    drawing an invented straight segment across missing data."""
    g = g.sort_values("date").reset_index(drop=True)
    gap = g["date"].diff().dt.days > max_days
    if not gap.any():
        return g
    blanks = g.loc[gap, ["date"]].copy()
    blanks["date"] = blanks["date"] - pd.Timedelta(days=1)
    return pd.concat([g, blanks], ignore_index=True).sort_values("date").reset_index(drop=True)


def stock_report(pred: pd.DataFrame, sym: str, model: str, exp: str, sub: str = "stocks"):
    """Stacked panels sharing the date axis: price, volume, settlement, anomaly score (one y-axis each)."""
    style()
    g = pred[pred["symbol"] == sym].sort_values("date")
    if g.empty:
        return
    an = g[g["anomaly_flag"] == 1]
    gb = break_gaps(g)
    fig, ax = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.2, 1.2, 1.2]})
    ax[0].plot(gb["date"], gb["close"], color=SERIES[0])
    ax[0].set_ylabel("close (Rs)")
    ax[1].bar(g["date"], g["volume"], color=SERIES[1], width=1.0)
    ax[1].set_ylabel("volume")
    ax[2].plot(gb["date"], gb["settlement_ratio_pct"], color=SERIES[2])
    ax[2].set_ylabel("UIN settlement %")
    ax[3].plot(gb["date"], gb["overall_anomaly_score"], color=INK2, linewidth=1)
    ax[3].axhline(1.0, color=CRITICAL, linewidth=1, linestyle="--", label="validation threshold")
    ax[3].set_ylabel("score / threshold")
    if (g["overall_anomaly_score"] > 0).all():      # AE squared errors; the VAE's NLL can be negative -> linear
        ax[3].set_yscale("log")
    fig.text(0.01, 0.005, "Line breaks = no scored window (missing PSX dates or >3 gaps in the window).",
             fontsize=7, color=INK2)
    for a, col in zip(ax, ["close", "volume", "settlement_ratio_pct", "overall_anomaly_score"]):
        a.scatter(an["date"], an[col], marker="v", s=36, color=CRITICAL, edgecolor=SURFACE, linewidth=0.8,
                  zorder=3, label="flagged anomaly")
    ax[0].legend(loc="upper left"), ax[3].legend(loc="upper left")
    ax[0].set_title(f"{sym} - test-period anomalies ({MODEL_LABEL[model]}, {exp}: "
                    f"{config.EXPERIMENTS[exp]['name']}); {len(an)} flagged of {len(g)} days")
    save(fig, f"{sym}_{model}_{exp}", sub)


def reconstruction_error_plot(pred: pd.DataFrame, sym: str, model: str, exp: str):
    style()
    g = pred[pred["symbol"] == sym].sort_values("date")
    groups = [x for x in ["price", "volume", "settlement"] if g[f"{x}_error"].notna().any()]
    gb = break_gaps(g)
    fig, ax = plt.subplots(len(groups), 1, figsize=(11, 2.2 * len(groups)), sharex=True, squeeze=False)
    for a, grp in zip(ax[:, 0], groups):
        a.plot(gb["date"], gb[f"{grp}_anomaly_score"].clip(lower=1e-4), color=CAT_COLOR[grp], linewidth=1)
        a.axhline(1.0, color=CRITICAL, linestyle="--", linewidth=1)
        a.set_yscale("log"), a.set_ylabel(f"{grp} error / thr")
    ax[0, 0].set_title(f"{sym} - reconstruction error by feature group ({MODEL_LABEL[model]}, {exp}); dashed = validation threshold")
    save(fig, f"{sym}_{model}_{exp}_reconstruction_error", "stocks")


def anomaly_timeline(pred: pd.DataFrame, model: str, exp: str, top_n: int = 30):
    style()
    f = pred[pred["anomaly_flag"] == 1]
    syms = f["symbol"].value_counts().head(top_n).index[::-1]
    fig, a = plt.subplots(figsize=(11, 0.25 * len(syms) + 1.5))
    cats = f["anomaly_category"].unique()
    markers = {"price": "o", "volume": "s", "settlement": "D", "joint_pattern": "X"}
    for k, cat in enumerate(sorted(cats)):
        sub = f[(f["anomaly_category"] == cat) & f["symbol"].isin(syms)]
        base = cat if cat in CAT_COLOR else "multi"
        col = CAT_COLOR.get(base, SERIES[7] if cat.count("+") == 2 else SERIES[4])
        a.scatter(sub["date"], sub["symbol"].map({s: i for i, s in enumerate(syms)}), s=22, color=col,
                  marker=markers.get(cat, "^"), label=cat, edgecolor=SURFACE, linewidth=0.5)
    a.set_yticks(range(len(syms)), syms)
    a.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=7)
    a.set_title(f"Combined anomaly timeline - test periods, {MODEL_LABEL[model]} {exp} (top {top_n} stocks by flags)")
    save(fig, f"anomaly_timeline_{model}_{exp}", "results")


def score_distributions(preds: dict[str, pd.DataFrame], model: str):
    style()
    fig, a = plt.subplots(figsize=(7, 4))
    positive = all((p["overall_anomaly_score"].dropna() > 0).all() for p in preds.values())
    for exp, p in preds.items():
        s = p["overall_anomaly_score"].dropna()
        if positive:                                   # AE: squared errors -> log scale
            v = np.log10(s)
        else:                                          # VAE: NLL can be negative -> linear, central 99.5%
            v = s[s.between(s.quantile(0.0025), s.quantile(0.9975))]
        a.hist(v, bins=100, histtype="step", linewidth=1.6, color=EXP_COLOR[exp], label=f"{exp} {config.EXPERIMENTS[exp]['name']}",
               density=True)
    a.axvline(0 if positive else 1, color=CRITICAL, linestyle="--", linewidth=1, label="validation threshold")
    a.set_xlabel("log10(score / threshold)" if positive else "score / threshold (NLL-based, central 99.5%)")
    a.set_ylabel("density"), a.legend(fontsize=7)
    a.set_title(f"Anomaly-score distributions, real test data ({MODEL_LABEL[model]})")
    save(fig, f"score_distribution_{model}", "results")


def model_comparison(mean: pd.DataFrame, metric: str = "syn_pr_auc_mean", label: str = "synthetic PR-AUC"):
    style()
    exps = list(config.EXPERIMENTS)
    fig, a = plt.subplots(figsize=(8, 4))
    w = 0.2
    for k, e in enumerate(exps):
        sub = mean[mean["experiment"] == e].set_index("model").reindex(config.MODELS)
        x = np.arange(len(config.MODELS)) + (k - 1.5) * w
        err = sub.get(metric.replace("_mean", "_std"))
        a.bar(x, sub[metric], width=w - 0.02, color=EXP_COLOR[e], label=f"{e} {config.EXPERIMENTS[e]['name']}",
              yerr=err, error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2})
    a.set_xticks(range(len(config.MODELS)), [MODEL_LABEL[m] for m in config.MODELS])
    a.set_ylabel(f"{label} (mean over folds)"), a.legend(fontsize=7, ncol=2)
    a.set_title(f"Model comparison: {label} by architecture and feature set (error bar = std over folds)")
    save(fig, f"model_comparison_{metric}", "results")


def ablation_heatmap(abl: pd.DataFrame, metric: str = "pr_auc"):
    style()
    t = abl.pivot(index="experiment", columns="anomaly_type", values=metric)
    fig, a = plt.subplots(figsize=(10, 3.2))
    im = a.imshow(t.values, cmap=BLUES, aspect="auto", vmin=0, vmax=max(1e-9, np.nanmax(t.values)))
    a.set_xticks(range(t.shape[1]), [c.replace("_", "\n") for c in t.columns], fontsize=8)
    a.set_yticks(range(t.shape[0]), [f"{e} {config.EXPERIMENTS[e]['name']}" for e in t.index])
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                   color=SURFACE if v > 0.6 * np.nanmax(t.values) else INK)
    a.grid(False)
    fig.colorbar(im, ax=a, label=metric)
    a.set_title(f"Feature-group ablation: synthetic {metric.upper()} by anomaly type (mean over models and folds)")
    save(fig, f"feature_ablation_{metric}", "results")


def training_curves(ckpt_dir: Path, fold: str):
    style()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    for a, m in zip(ax, config.MODELS):
        for e in config.EXPERIMENTS:
            p = ckpt_dir / fold / f"{m}_{e}_log.csv"
            if p.exists():
                h = pd.read_csv(p)
                a.plot(h["epoch"], h["val_loss"], color=EXP_COLOR[e], label=e)
                a.plot(h["epoch"], h["train_loss"], color=EXP_COLOR[e], linestyle=":", linewidth=1)
        a.set_title(f"{MODEL_LABEL[m]} ({fold})"), a.set_xlabel("epoch")
    ax[0].set_ylabel("loss (solid = validation, dotted = train)"), ax[0].legend()
    save(fig, f"training_curves_{fold}", "results")


def make_result_figures():
    """Build every results figure from the aggregated CSVs (run after ablation_study.aggregate)."""
    R = config.RESULTS
    mean = pd.read_csv(R / "model_comparison.csv")
    model_comparison(mean, "syn_pr_auc_mean", "synthetic PR-AUC")
    model_comparison(mean, "syn_f1_mean", "synthetic F1 at validation threshold")
    model_comparison(mean, "syn_roc_auc_mean", "synthetic ROC-AUC")
    abl = pd.read_csv(R / "feature_ablation.csv")
    ablation_heatmap(abl, "pr_auc")
    ablation_heatmap(abl, "recall")
    for f in config.FOLDS:
        training_curves(config.CHECKPOINTS, f["name"])
    for m in config.MODELS:
        preds = {e: pd.read_csv(R / "predictions" / f"{m}_{e}_predictions.csv", parse_dates=["date"])
                 for e in config.EXPERIMENTS if (R / "predictions" / f"{m}_{e}_predictions.csv").exists()}
        if preds:
            score_distributions(preds, m)
    import json
    prim = json.loads((R / "primary_configuration.json").read_text())
    pm, pe = prim["model"], prim["experiment"]
    pred = pd.read_csv(R / "predictions" / f"{pm}_{pe}_predictions.csv", parse_dates=["date"])
    anomaly_timeline(pred, pm, pe)
    top = pred[pred["anomaly_flag"] == 1]["symbol"].value_counts().head(10).index.tolist()
    for sym in dict.fromkeys(top + ["OGDC", "HUBC", "LUCK"]):
        stock_report(pred, sym, pm, pe)
        reconstruction_error_plot(pred, sym, pm, pe)
