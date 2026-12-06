"""PSX Anomaly Detection: research dashboard.

Run from the project root:
    streamlit run dashboard/app.py

It only reads the pipeline outputs in results/ and data/processed/. Nothing is retrained.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="PSX Anomaly Detection · Deep Learning", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

import data as D  # noqa: E402
import diagrams  # noqa: E402
import ui  # noqa: E402
from data import cfg  # noqa: E402

PRIMARY = D.primary()
PRIMARY_LABEL = f'{D.MODEL_LABEL[PRIMARY["model"]]} · {PRIMARY["experiment"]}'

METRICS = {  # label -> (column stem, higher is better)
    "PR-AUC": ("syn_pr_auc", True),
    "ROC-AUC": ("syn_roc_auc", True),
    "F1": ("syn_f1", True),
    "Precision": ("syn_precision", True),
    "Recall": ("syn_recall", True),
    "FPR": ("syn_fpr", False),
    "Detection delay (days)": ("syn_mean_delay_days", False),
    "Real flag rate": ("real_test_flag_rate", None),
}
SEQ_SCALE = [[0, "#0b1220"], [0.25, "#123047"], [0.55, "#0e7490"], [0.8, "#10b981"], [1, "#a7f3d0"]]


def need(df: pd.DataFrame, what: str) -> bool:
    if df is None or df.empty:
        st.info(f"{what} not found. Run the pipeline (`python main.py`) first.")
        return False
    return True


def sig_row(sig: pd.DataFrame, comp: str, metric: str = "pr_auc"):
    r = sig[(sig["comparison"] == comp) & (sig["metric"] == metric)]
    return None if r.empty else r.iloc[0]


def verdict(r) -> str:
    if r is None:
        return ui.pill("n/a")
    if r["wilcoxon_p"] < 0.05:
        return ui.pill("improves", "good") if r["mean_diff"] > 0 else ui.pill("reduces", "bad")
    return ui.pill("no significant difference", "neutral")


def sig_line(sig, comp, label=None) -> str:
    r = sig_row(sig, comp)
    if r is None:
        return ""
    lab = (label or comp).replace(" vs ", "&nbsp;vs&nbsp;")
    return (f'<div style="margin-top:8px">{verdict(r)}<span class="mono" style="color:#cbd5e1">{lab}</span>'
            f'<div class="mono" style="color:#94a3b8;font-size:.8rem;margin:3px 0 0 2px;white-space:nowrap">'
            f'Δ PR-AUC {r["mean_diff"]:+.3f} · p = {r["wilcoxon_p"]:.1e}</div></div>')


# =========================================================================== 1. OVERVIEW
def page_overview():
    comp, sig, syn = D.comparison(), D.significance(), D.synthetic()
    ui.frame(diagrams.hero(PRIMARY_LABEL), height=380)

    if not comp.empty:
        best = comp.loc[comp["syn_pr_auc_mean"].idxmax()]
        best_v, best_l = float(best["syn_pr_auc_mean"]), f'{best["Model"]} · {best["experiment"]}'
    else:
        best_v, best_l = 0.0, "-"
    n_univ = len(D.read_csv("data/processed/universe.csv")) or cfg.UNIVERSE_SIZE
    n_runs = len(D.by_fold()) or 36
    ui.frame(diagrams.kpis([
        dict(label="PSX rows inspected", value=393576, hint="795 symbols · Jun 2022 → Nov 2026", color=ui.SKY),
        dict(label="NCCPL settlement rows", value=471098, hint="UIN-wise · 1,100 trading days", color=ui.GOLD),
        dict(label="Liquid equities modelled", value=n_univ, hint="top by median traded value", color=ui.ROSE),
        dict(label="Models trained", value=n_runs, hint="3 architectures × 4 sets × 3 folds", color=ui.VIOLET),
        dict(label="Best synthetic PR-AUC", value=round(best_v, 3), decimals=3, hint=best_l, color=ui.EMERALD),
        dict(label="Lift over random", value=round(best_v / D.RANDOM_PR_AUC, 1), decimals=1, suffix="×",
             hint="random PR-AUC ≈ 0.012", color=ui.EMERALD),
    ]), height=130)

    ui.section("Six research questions and what the experiments answered",
               "Paired Wilcoxon signed-rank tests on synthetic PR-AUC, matched on model, fold and anomaly type.",
               kicker="Research questions")
    if need(sig, "significance_tests.csv"):
        mean_by_model = comp.groupby("Model")["syn_pr_auc_mean"].mean().sort_values(ascending=False)
        ss = syn[syn["anomaly_type"] == "settlement_shift"].groupby("experiment")["pr_auc"].mean()
        best_type = (syn.groupby(["Model", "anomaly_type"])["pr_auc"].mean().reset_index()
                     .sort_values("pr_auc", ascending=False).groupby("Model").head(1))
        cards = [
            ui.card('<div class="q">RQ1 · VOLUME</div><h4>Does volume improve detection?</h4>'
                    + sig_line(sig, "E2 vs E1") + sig_line(sig, "E4 vs E3"), delay=.05),
            ui.card('<div class="q">RQ2 · SETTLEMENT</div><h4>Does settlement information help?</h4>'
                    + sig_line(sig, "E3 vs E1") + sig_line(sig, "E4 vs E2")
                    + sig_line(sig, "E4 vs E2 (price/volume-only types)", "E4 vs E2 · price/volume-only types"),
                    delay=.12),
            ui.card('<div class="q">RQ3 · ALL THREE</div><h4>Does combining all three dimensions help?</h4>'
                    + sig_line(sig, "E4 vs E1") + sig_line(sig, "E4 vs E2") + sig_line(sig, "E4 vs E3"), delay=.19),
            ui.card('<div class="q">RQ4 · ARCHITECTURE</div><h4>Which architecture performs best?</h4>'
                    + "".join(f'<div class="mono" style="margin-top:4px"><b style="color:{ui.MODEL_COLORS.get(m, "#fff")}">{m}</b>'
                              f' mean PR-AUC {v:.3f}</div>' for m, v in mean_by_model.items())
                    + sig_line(sig, "vae vs gru_ae", "VAE vs GRU-AE") + sig_line(sig, "gru_ae vs lstm_ae", "GRU-AE vs LSTM-AE"),
                    delay=.26),
            ui.card('<div class="q">RQ5 · HIDDEN SIGNAL</div><h4>Can settlement catch what price and volume miss?</h4>'
                    '<div class="muted">PR-AUC on injected pure <b>settlement shifts</b>:</div>'
                    + "".join(f'<div class="mono" style="margin-top:3px">{e}: <b style="color:{ui.EXP_COLORS[e]}">{v:.3f}</b></div>'
                              for e, v in ss.items())
                    + '<div class="muted" style="margin-top:6px">Only detectable once settlement features are in.</div>',
                    delay=.33),
            ui.card('<div class="q">RQ6 · ANOMALY TYPES</div><h4>Which anomaly types does each model catch?</h4>'
                    + "".join(f'<div class="mono" style="margin-top:4px"><b style="color:{ui.MODEL_COLORS.get(r.Model, "#fff")}">{r.Model}</b>'
                              f' is strongest on {D.TYPE_LABEL[r.anomaly_type]} ({r.pr_auc:.3f})</div>' for r in best_type.itertuples())
                    + '<div class="muted" style="margin-top:6px">Volume spikes are the hardest type for every model.</div>',
                    delay=.40),
        ]
        ui.grid(cards, 330)

    ui.section("End-to-end pipeline", "`python main.py` runs every stage. Training checkpoints after each epoch, "
               "so an interrupted run resumes where it stopped.", kicker="How it works")
    ui.frame(diagrams.pipeline(), height=175)

    ui.callout("⚠️ <b>Interpretation boundary.</b> An anomaly score is a statistical deviation from patterns learned on "
               "past data. It is <b>not</b> evidence of manipulation, insider trading or fraud. The system makes no price "
               "predictions and gives no buy/sell signals.")


# =========================================================================== 2. DATA
def page_data():
    ui.page_header("Data & quality", "Two public sources joined on (Date, Symbol). Most of the engineering effort went into "
                   "finding where the scraped PSX table was wrong before any model saw it.", "Stages 01–03 · inspect · clean · EDA")
    cs = D.read_json("data/processed/cleaning_summary.json")
    n_stale = cs.get("psx_unverified_dates_dropped", 65)
    n_ren = len(cs.get("symbol_renames_detected", [])) or 19
    n_bad_rows = cs.get("psx_rows_on_unverified_dates_dropped", 23199)
    n_dash = cs.get("nccpl_settlement_ratio_dash_rows", 691)
    ui.grid([
        ui.card('<div class="q">SOURCE A</div><h4>PSX daily OHLCV</h4><div class="big">393,576</div>'
                '<div class="muted">rows · 795 symbols · 2022-06-01 → 2026-11-06<br>52 placeholder rows · 7,472 no-trade rows · '
                '1,537 matured instruments · bonds/sukuk/rights mixed in</div>', delay=0),
        ui.card('<div class="q">SOURCE B</div><h4>NCCPL "Sett Info UIN Wise"</h4><div class="big">471,098</div>'
                '<div class="muted">rows · 764 symbols · 1,100 trading days<br>1,578 exact duplicates · "-" in ~690 settlement '
                'cells · internally consistent (% = settled ÷ traded)</div>', delay=.1),
        ui.card(f'<div class="q">CLEANING</div><h4>What was repaired</h4>'
                f'<div class="muted">{ui.pill(f"{n_stale} stale PSX dates dropped", "bad")}'
                f'{ui.pill(f"{n_ren} ticker renames mapped", "sky")}'
                f'{ui.pill(f"{n_bad_rows:,} rows on bad dates", "warn")}'
                f'{ui.pill(f"{n_dash} missing ratios kept as NaN", "neutral")}'
                '</div><div class="muted" style="margin-top:8px">Missing settlement is never zero-filled. It is masked '
                'out of the loss and of every score.</div>', delay=.2),
    ], 300)

    di = D.read_csv("data/processed/psx_date_integrity.csv", parse_dates=["date"])
    ui.section("PSX date-integrity check", "Each PSX date's VOLUME column is compared with NCCPL Trade Volume on the same "
               "and neighbouring days. Healthy days match 47–77% of stocks exactly. Bad days match the <i>previous</i> "
               "NCCPL day instead, which means the scraper stored yesterday's table.", kicker="Finding the stale scrapes")
    if need(di, "psx_date_integrity.csv"):
        c1, c2 = st.columns([3, 1.1])
        with c1:
            ok, bad = di[di["date_verified"]], di[~di["date_verified"]]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ok["date"], y=ok["agree_+0"] * 100, mode="markers", name="verified date",
                                     marker=dict(size=5, color=ui.EMERALD, opacity=.65)))
            fig.add_trace(go.Scatter(x=bad["date"], y=bad["agree_+0"] * 100, mode="markers", name="excluded: same-day match",
                                     marker=dict(size=10, color=ui.RED, symbol="x", line=dict(width=1))))
            fig.add_trace(go.Scatter(x=bad["date"], y=bad["agree_-1"] * 100, mode="markers",
                                     name="excluded: match with previous NCCPL day",
                                     marker=dict(size=9, color="rgba(0,0,0,0)", line=dict(color=ui.GOLD, width=1.8))))
            fig.add_hline(y=20, line_dash="dash", line_color=ui.RED, annotation_text="20% validity rule",
                          annotation_font_color=ui.RED)
            fig.update_layout(title="Share of stocks whose PSX volume equals NCCPL volume", yaxis_title="% of stocks matching")
            ui.show(fig, 420)
        with c2:
            verified = int(di["date_verified"].sum())
            excluded = int((~di["date_verified"] & di["date_in_nccpl"]).sum())
            missing = max(1100 - verified - excluded, 0)
            fig = go.Figure(go.Pie(labels=["verified", "stale → excluded", "missing in PSX"],
                                   values=[verified, excluded, missing], hole=.62, sort=False,
                                   marker=dict(colors=[ui.EMERALD, ui.RED, "#475569"], line=dict(color=ui.BG, width=3))))
            fig.update_traces(textinfo="value", textfont_size=13)
            fig.update_layout(title="1,100 NCCPL trading days", showlegend=True,
                              legend=dict(orientation="h", y=-0.15),
                              annotations=[dict(text=f"<b>{verified / 1100:.0%}</b><br>usable", showarrow=False,
                                                font=dict(size=18, color=ui.TEXT))])
            ui.show(fig, 420)

    ui.section("From raw rows to model inputs", kicker="Funnel")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        eda_n = D.read_csv("results/eda/eda_candidate_overlap.csv", index_col=0)
        sd = int(eda_n.loc["stock_days", "value"]) if not eda_n.empty and "stock_days" in eda_n.index else 85715
        raw, ph, bad = 393576, cs.get("psx_placeholder_rows_dropped", 52), cs.get("psx_rows_on_unverified_dates_dropped", 23199)
        fig = go.Figure(go.Funnel(
            y=["Raw PSX rows", "– placeholder rows", "– rows on stale dates", "Modelled universe stock-days"],
            x=[raw, raw - ph, raw - ph - bad, sd], textinfo="value+percent initial",
            marker=dict(color=[ui.SKY, "#60a5fa", ui.VIOLET, ui.EMERALD]),
            connector=dict(line=dict(color="rgba(148,163,184,.25)"))))
        fig.update_layout(title="Rows kept at each step")
        ui.show(fig, 360)
    with c2:
        uni = D.read_csv("data/processed/universe.csv")
        if need(uni, "universe.csv"):
            top = uni.nsmallest(15, "liquidity_rank").iloc[::-1]
            fig = go.Figure(go.Bar(x=top["median_traded_value"] / 1e6, y=top["symbol"], orientation="h",
                                   marker=dict(color=top["median_traded_value"], colorscale=SEQ_SCALE),
                                   hovertemplate="%{y}: Rs %{x:,.0f} M<extra></extra>"))
            fig.update_layout(title="Top 15 of the 100-stock universe (median traded value, Rs M)",
                              xaxis_title="Rs million / day")
            ui.show(fig, 360)

    ren = D.read_csv("data/processed/symbol_renames.csv")
    if not ren.empty:
        with st.expander(f"🔁 {len(ren)} ticker renames detected automatically by volume matching", expanded=False):
            st.dataframe(ren, hide_index=True, width="stretch", column_config={
                "volume_match_share": st.column_config.ProgressColumn("volume match", min_value=0, max_value=1, format="%.2f")})

    ui.section("Exploratory analysis", "Robust per-stock candidates (no model): large moves in price, volume and "
               "settlement, and how they overlap.", kicker="EDA")
    t1, t2, t3, t4 = st.tabs(["Correlations", "Candidate overlap", "Descriptive statistics", "Figure gallery"])
    with t1:
        corr = D.read_csv("results/eda/eda_spearman_correlations.csv", index_col=0)
        if need(corr, "eda_spearman_correlations.csv"):
            fig = px.imshow(corr.round(2), text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                            color_continuous_scale=[[0, "#f472b6"], [.5, "#0f1626"], [1, "#34d399"]])
            fig.update_layout(title="Spearman correlation between daily features (pooled over universe)")
            ui.show(fig, 480)
            ui.callout("Settlement ratio is <b>negatively</b> correlated with log volume (ρ ≈ −0.52): on heavy-volume days "
                       "a smaller share is settled at UIN level. It carries information that price features do not.", "info")
    with t2:
        ov = D.read_csv("results/eda/eda_candidate_overlap.csv", index_col=0)
        if need(ov, "eda_candidate_overlap.csv"):
            keys = ["price_candidates", "volume_candidates", "settlement_candidates", "price_and_volume",
                    "price_and_settlement", "volume_and_settlement", "all_three", "settlement_only"]
            v = ov.loc[[k for k in keys if k in ov.index], "value"]
            fig = go.Figure(go.Bar(x=[k.replace("_", " ") for k in v.index], y=v.values,
                                   marker_color=[ui.GROUP_COLORS["price"], ui.ROSE, ui.GOLD, "#c084fc", ui.EMERALD,
                                                 "#fb923c", ui.RED, ui.GOLD][: len(v)],
                                   text=[f"{x:,.0f}" for x in v.values], textposition="outside"))
            fig.update_layout(title=f"EDA candidate days out of {int(ov.loc['stock_days', 'value']):,} stock-days")
            ui.show(fig, 420)
    with t3:
        ds = D.read_csv("results/eda/eda_descriptive_statistics.csv", index_col=0)
        if need(ds, "eda_descriptive_statistics.csv"):
            st.dataframe(ds.style.format("{:,.4g}"), width="stretch")
    with t4:
        figs = D.figure_paths("eda")
        if figs:
            cols = st.columns(2)
            for i, p in enumerate(figs):
                cols[i % 2].image(str(p), caption=p.stem.replace("_", " "), width="stretch")
        else:
            st.info("No EDA figures yet. Run `python main.py --stages eda`.")


# =========================================================================== 3. METHOD
def page_method():
    ui.page_header("Method", "Leak-free features, chronological walk-forward folds and three recurrent architectures, "
                   "all trained from scratch on CPU.", "Stages 04–06 · features · models · detection")

    ui.section("Feature engineering", "No technical indicators. Every feature is a direct transformation of a raw field.",
               kicker="Inputs")
    rows = [
        ("OPEN, HIGH, LOW, CLOSE", "log(Pₜ / LDCP of the window's first day)", "price", "scale-free OHLC path inside the window"),
        ("CLOSE, LDCP", "ret_cc = CLOSE / LDCP − 1", "price", "close-to-close return vs official previous close"),
        ("HIGH, LOW, CLOSE", "range_rel = (HIGH − LOW) / CLOSE", "price", "intraday range"),
        ("OPEN, CLOSE", "ret_oc = CLOSE / OPEN − 1", "price", "intraday return"),
        ("VOLUME", "log(1+V) and Δlog(1+V)", "volume", "level and log % change"),
        ("UIN Percentage Volume", "settlement_ratio (/100) and its daily change", "settlement", "NaN kept, flagged, masked"),
    ]
    ui.html('<table class="nice"><tr><th>Raw field</th><th>Transformation</th><th>Group</th><th>Why</th></tr>'
            + "".join(f'<tr style="animation-delay:{i * .07:.2f}s"><td class="mono">{a}</td><td class="mono" style="color:#e2e8f0">{b}</td>'
                      f'<td><span class="pill" style="color:{ui.GROUP_COLORS[g]};border:1px solid {ui.GROUP_COLORS[g]}55;'
                      f'background:{ui.GROUP_COLORS[g]}18">{g}</span></td><td class="muted">{w}</td></tr>'
                      for i, (a, b, g, w) in enumerate(rows)) + "</table>")
    ui.html('<div class="muted" style="margin-top:10px">Windows are <b>10 observed trading days</b> (at most 3 missing calendar '
            'days inside). Robust z-score per stock and feature uses the median and IQR/1.349 of that stock\'s <b>training</b> '
            'windows, clipped at ±20. Inputs also carry <span class="mono">gap_before</span> and '
            '<span class="mono">settlement_missing</span> flags.</div>')

    ui.section("Ablation design: four feature sets", kicker="Experiments E1–E4")
    nf = {g: len(v) for g, v in cfg.GROUP_FEATURES.items()}
    body = ""
    for i, (e, spec) in enumerate(cfg.EXPERIMENTS.items()):
        ticks = "".join(f'<td style="text-align:center"><span class="tick {"on" if g in spec["groups"] else "off"}" '
                        f'style="animation-delay:{.15 + i * .12 + j * .06:.2f}s">{"✓" if g in spec["groups"] else "·"}</span></td>'
                        for j, g in enumerate(D.GROUPS))
        n = sum(nf[g] for g in spec["groups"])
        body += (f'<tr style="animation-delay:{i * .1:.2f}s"><td><b style="color:{ui.EXP_COLORS[e]}">{e}</b></td>'
                 f'<td>{spec["name"]}</td>{ticks}<td class="mono" style="text-align:center">{n}</td></tr>')
    ui.html('<table class="nice"><tr><th>ID</th><th>Feature set</th><th style="text-align:center">Price (7)</th>'
            '<th style="text-align:center">Volume (2)</th><th style="text-align:center">Settlement (2)</th>'
            f'<th style="text-align:center">Output features</th></tr>{body}</table>')

    ui.section("Expanding-window walk-forward", "Scalers are fitted on train data, thresholds on validation data, and the "
               "test period is used for neither. Each test day belongs to exactly one fold.", kicker="Splits")
    rows = []
    for f in cfg.FOLDS:
        rows += [dict(fold=f["name"], split="Train", start=cfg.DATA_START, end=f["train_end"]),
                 dict(fold=f["name"], split="Validation (thresholds)", start=f["train_end"], end=f["val_end"]),
                 dict(fold=f["name"], split="Test (never seen)", start=f["val_end"], end=f["test_end"])]
    tl = pd.DataFrame(rows)
    fig = px.timeline(tl, x_start="start", x_end="end", y="fold", color="split",
                      color_discrete_map={"Train": "#1e3a5f", "Validation (thresholds)": ui.GOLD, "Test (never seen)": ui.EMERALD})
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_traces(marker_line_width=0, opacity=.92)
    fig.update_layout(title="Training data grows with every fold", bargap=.35)
    ui.show(fig, 300)

    ui.section("Architectures", "Three recurrent sequence autoencoders, each trained on mostly normal windows: training "
               "windows above the 99th percentile of max |z| are dropped.", kicker="Models")
    tabs = st.tabs(["LSTM autoencoder", "GRU autoencoder", "Recurrent VAE"])
    for tab, m in zip(tabs, D.MODELS):
        with tab:
            meta = D.read_json(f"results/checkpoints/fold1/{m}_E4.json")
            ui.frame(diagrams.architecture(m, meta.get("in_dim", 13), meta.get("out_dim", 11), meta.get("n_params")),
                            height=330)
            p = cfg.MODEL_PARAMS[m]
            c = st.columns(5)
            c[0].metric("Hidden units", p["hidden"])
            c[1].metric("Latent dim", p["latent"])
            c[2].metric("Window", f"{cfg.WINDOW} days")
            c[3].metric("Params (E4)", f'{meta.get("n_params", 0):,}' if meta else "–")
            c[4].metric("β · MC samples" if m == "vae" else "Layers",
                        f'{p["beta"]} · {p["mc_samples"]}' if m == "vae" else p["layers"])

    ui.section("Training objective and anomaly score", kicker="Maths")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Autoencoders**: masked reconstruction loss")
        st.latex(r"\mathcal{L}_{AE}=\frac{\sum_{t,f} m_{tf}\,(x_{tf}-\hat x_{tf})^2}{\sum_{t,f} m_{tf}}")
        st.markdown("**VAE**: masked Gaussian NLL + β·KL, with KL warm-up w(e)")
        st.latex(r"\mathcal{L}_{VAE}=\frac{1}{|m|}\sum_{t,f} m_{tf}\,\tfrac12\Big[\log 2\pi+\log\hat\sigma^2_{tf}+"
                 r"\tfrac{(x_{tf}-\hat\mu_{tf})^2}{\hat\sigma^2_{tf}}\Big]+\beta\,w(e)\,\frac{\mathrm{KL}\big(q(z|x)\,\|\,\mathcal N(0,I)\big)}{W\cdot F}")
    with c2:
        st.markdown("**Online scoring**: day *T* is scored from the window that ends on *T* (past data only)")
        st.latex(r"s_T=\text{err}(x_T,\hat x_T),\qquad \tau=Q_{0.99}\big(\{s\}_{\text{validation}}\big)")
        st.markdown("**Per-group scores** make each flag explainable")
        st.latex(r"a_g=\frac{e_g}{\tau_g},\;g\in\{\text{price},\text{volume},\text{settlement}\}\qquad \text{flag}\iff s_T\ge\tau")
        ui.html(f'<div class="muted">Category = every group with a<sub>g</sub> ≥ 1 '
                f'({ui.pill("price")}{ui.pill("volume")}{ui.pill("settlement")}{ui.pill("price+settlement")}…), '
                f'or {ui.pill("joint_pattern", "sky")} when the overall score is high but no single group is.</div>')

    ui.section("Synthetic anomaly injection (evaluation only)", "Injected into the raw test-period data, then passed "
               "through the same pipeline and the scalers fitted on training data. Each type is injected into 1% of "
               "stock-days, spaced at least one window apart, with sizes relative to each stock's <b>training</b> "
               "variability.", kicker="Ground truth for a stress test")
    desc = {
        "price_shock": "close moves 4–8σ of training daily return, high/low widened to contain it",
        "volume_spike": "volume × U(5, 15), prices unchanged",
        "settlement_shift": "settlement ratio moves max(4–8σ, 15 pp)",
        "price_volume_divergence": "volume × U(5, 15) while price stays flat",
        "price_settlement_divergence": "price shock with settlement moving sharply the opposite way",
        "combined": "price shock + volume spike + settlement shift on the same day",
    }
    ui.grid([ui.card(f'<div class="muted">{desc[t]}</div>',
                     f'<span style="color:{ui.TYPE_COLORS[t]}">●</span> {D.TYPE_LABEL[t]}', delay=i * .07)
             for i, t in enumerate(D.ANOMALY_TYPES)], 300)


# =========================================================================== 4. TRAINING
def page_training():
    ui.page_header("Training dynamics", "Adam (lr 1e-3, wd 1e-5), batch 256, up to 30 epochs, early stopping after 5 "
                   "epochs without improvement, gradient clipping at 1.0, seed 42, one CPU thread per run.",
                   "Stage 05 · 36 training runs")
    logs, bf = D.training_logs(), D.by_fold()
    if not need(logs, "Training logs (results/checkpoints/*/*_log.csv)"):
        return
    c1, c2, c3 = st.columns(3)
    fold = c1.selectbox("Fold", sorted(logs["fold"].unique()), index=0)
    model = c2.selectbox("Model", D.MODELS, format_func=D.MODEL_LABEL.get, index=D.MODELS.index(PRIMARY["model"]))
    exp = c3.selectbox("Feature set", D.EXPS, format_func=D.EXP_LABEL.get, index=D.EXPS.index(PRIMARY["experiment"]))
    d = logs[(logs["fold"] == fold) & (logs["model"] == model) & (logs["experiment"] == exp)].sort_values("epoch")
    if d.empty:
        st.warning("No log for this combination.")
        return
    row = bf[(bf["fold"] == fold) & (bf["model"] == model) & (bf["experiment"] == exp)]
    best_i = int(d["val_loss"].idxmin())
    best_ep, best_val = int(d.loc[best_i, "epoch"]), float(d.loc[best_i, "val_loss"])
    m = st.columns(4)
    m[0].metric("Epochs run", len(d))
    m[1].metric("Best val loss", f"{best_val:.4f}", f"epoch {best_ep}", delta_color="off")
    if not row.empty:
        m[2].metric("Training time", f'{row.iloc[0]["train_seconds"] / 60:.1f} min')
        m[3].metric("Parameters", f'{int(row.iloc[0]["n_params"]):,}')

    ep, tr, va = d["epoch"].to_numpy(), d["train_loss"].to_numpy(), d["val_loss"].to_numpy()
    lo, hi = float(min(tr.min(), va.min())), float(max(tr.max(), va.max()))
    pad = (hi - lo) * .08

    def traces(k):
        return [go.Scatter(x=ep[:k], y=tr[:k], mode="lines+markers", name="train loss",
                           line=dict(color=ui.SKY, width=3, shape="spline"), marker=dict(size=6)),
                go.Scatter(x=ep[:k], y=va[:k], mode="lines+markers", name="validation loss",
                           line=dict(color=ui.EMERALD, width=3, shape="spline"), marker=dict(size=6)),
                go.Scatter(x=[best_ep] if ep[k - 1] >= best_ep else [], y=[best_val] if ep[k - 1] >= best_ep else [],
                           mode="markers", name="best checkpoint",
                           marker=dict(size=18, symbol="star", color=ui.GOLD, line=dict(color=ui.BG, width=1)))]

    fig = go.Figure(data=traces(1), frames=[go.Frame(data=traces(k), name=f"epoch {int(ep[k - 1])}") for k in range(1, len(d) + 1)])
    fig.update_layout(title=f"{D.MODEL_LABEL[model]} · {exp} · {fold}: press ▶ to replay training",
                      xaxis=dict(range=[-0.5, ep.max() + .5], title="epoch"),
                      yaxis=dict(range=[lo - pad, hi + pad], title="loss (NLL + β·KL)" if model == "vae" else "masked MSE"))
    ui.add_player(fig, duration=180, transition=150, prefix="")
    ui.show(fig, 470)

    if model == "vae" and "train_kl" in d:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=ep, y=d["val_nll"], name="val NLL", line=dict(color=ui.EMERALD, width=2.5)), secondary_y=False)
        fig.add_trace(go.Scatter(x=ep, y=d["val_kl"], name="val KL", line=dict(color=ui.GOLD, width=2.5, dash="dot")), secondary_y=True)
        fig.add_vrect(x0=-.5, x1=cfg.MODEL_PARAMS["vae"]["kl_warmup_epochs"] - .5, fillcolor=ui.GOLD, opacity=.07, line_width=0,
                      annotation_text="KL warm-up", annotation_position="top left")
        fig.update_layout(title="VAE: reconstruction likelihood vs. latent KL")
        fig.update_yaxes(title_text="NLL", secondary_y=False)
        fig.update_yaxes(title_text="KL", secondary_y=True, showgrid=False)
        ui.show(fig, 340)

    ui.section("All twelve configurations in this fold", "Validation <b>reconstruction MSE</b> is logged by every model, "
               "so it is the one curve that can be compared across AEs and the VAE.", kicker="Compare")
    a = logs[logs["fold"] == fold].copy()
    fig = px.line(a, x="epoch", y="val_recon", color="Model", line_dash="experiment", color_discrete_map=ui.MODEL_COLORS,
                  hover_data=["experiment"])
    fig.update_traces(line=dict(width=2))
    fig.update_layout(title=f"Validation reconstruction error, {fold}", yaxis_title="val MSE")
    ui.show(fig, 430)

    if not bf.empty:
        c1, c2 = st.columns(2)
        with c1:
            t = bf.groupby(["Model", "experiment"], as_index=False)["train_seconds"].mean()
            fig = px.bar(t, x="experiment", y=t["train_seconds"] / 60, color="Model", barmode="group",
                         color_discrete_map=ui.MODEL_COLORS, labels={"y": "minutes"})
            fig.update_layout(title="Mean training time per run (single CPU thread)")
            ui.show(fig, 360)
        with c2:
            t = bf.groupby(["Model", "experiment"], as_index=False)["n_params"].first()
            fig = px.bar(t, x="experiment", y="n_params", color="Model", barmode="group", color_discrete_map=ui.MODEL_COLORS)
            fig.update_layout(title="Trainable parameters", yaxis_title="parameters")
            ui.show(fig, 360)

    rs = D.run_summaries()
    if not rs.empty:
        with st.expander("🎯 Thresholds learned on validation data (99th percentile)"):
            cols = [c for c in ["fold", "Model", "experiment", "thr_overall", "thr_price", "thr_volume", "thr_settlement",
                                "real_test_flag_rate"] if c in rs]
            st.dataframe(rs[cols].sort_values(["fold", "Model", "experiment"]), hide_index=True, width="stretch",
                         column_config={"real_test_flag_rate": st.column_config.NumberColumn("real flag rate", format="percent")})


# =========================================================================== 5. RESULTS
def page_results():
    ui.page_header("Results: model × feature-set grid", "Synthetic-injection metrics (known labels) averaged over three "
                   "folds and six anomaly types. These measure sensitivity to the injected patterns, not real-world accuracy.",
                   "Stage 07 · evaluation")
    comp, bf, syn, sig = D.comparison(), D.by_fold(), D.synthetic(), D.significance()
    if not need(comp, "model_comparison.csv"):
        return

    label = st.segmented_control("Metric", list(METRICS), default="PR-AUC") or "PR-AUC"
    stem, higher = METRICS[label]
    mcol, scol = f"{stem}_mean", f"{stem}_std"

    c1, c2 = st.columns([1.35, 1])
    with c1:
        fig = go.Figure()
        for mdl in ["LSTM-AE", "GRU-AE", "VAE"]:
            s = comp[comp["Model"] == mdl].sort_values("experiment")
            fig.add_trace(go.Bar(x=s["experiment"], y=s[mcol], name=mdl, marker_color=ui.MODEL_COLORS[mdl],
                                 error_y=dict(type="data", array=s[scol], color="rgba(226,232,240,.5)", thickness=1.2, width=4),
                                 text=[f"{v:.3f}" for v in s[mcol]], textposition="outside", textfont=dict(size=11)))
        if label == "PR-AUC":
            fig.add_hline(y=D.RANDOM_PR_AUC, line_dash="dot", line_color=ui.RED, annotation_text="random scorer",
                          annotation_font_color=ui.RED)
        fig.update_layout(barmode="group", title=f"{label}: mean ± std over folds", bargap=.25, yaxis_title=label)
        ui.show(fig, 440)
    with c2:
        hm = comp.pivot(index="Model", columns="experiment", values=mcol).reindex(["LSTM-AE", "GRU-AE", "VAE"])
        scale = SEQ_SCALE if higher is not False else [[1 - p, c] for p, c in SEQ_SCALE][::-1]
        fig = px.imshow(hm, text_auto=".3f", aspect="auto", color_continuous_scale=scale)
        fig.update_layout(title=f"{label} heat map", coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
        fig.update_traces(textfont=dict(size=15))
        ui.show(fig, 440)

    best = comp.loc[comp[mcol].idxmax() if higher is not False else comp[mcol].idxmin()]
    ui.callout(f"🏆 Best on <b>{label}</b>: <b>{best['Model']} · {best['experiment']}</b> "
               f"({best[mcol]:.3f} ± {best[scol]:.3f}). The primary configuration used for per-stock reports is "
               f"<b>{PRIMARY_LABEL}</b> ({PRIMARY['rule']}).", "ok")

    ui.section("Watch detection improve as feature groups are added", "Press ▶: bars morph from E1 (price only) to E4 "
               "(price + volume + settlement). Each bar is one injected anomaly type.", kicker="Animated ablation")
    if need(syn, "synthetic_results.csv"):
        c1, c2 = st.columns([1, 3])
        msel = c1.radio("Architecture", ["All models", "LSTM-AE", "GRU-AE", "VAE"], index=3)
        met = c1.radio("Metric ", ["pr_auc", "recall", "roc_auc"], format_func=lambda x: x.replace("_", "-").upper())
        s = syn if msel == "All models" else syn[syn["Model"] == msel]
        g = s.groupby(["experiment", "anomaly_type"])[met].mean()
        ymax = float(g.max()) * 1.18

        def bars(e):
            v = [float(g.get((e, t), np.nan)) for t in D.ANOMALY_TYPES]
            return go.Bar(x=[D.TYPE_LABEL[t] for t in D.ANOMALY_TYPES], y=v,
                          marker=dict(color=[ui.TYPE_COLORS[t] for t in D.ANOMALY_TYPES], line=dict(width=0)),
                          text=[f"{x:.3f}" for x in v], textposition="outside", textfont=dict(color=ui.TEXT))

        fig = go.Figure(data=[bars("E1")], frames=[go.Frame(data=[bars(e)], name=D.EXP_LABEL[e]) for e in D.EXPS])
        if met == "pr_auc":
            fig.add_hline(y=D.RANDOM_PR_AUC, line_dash="dot", line_color=ui.RED)
        fig.update_layout(title=f"{msel}: {met.replace('_', '-').upper()} per anomaly type",
                          yaxis=dict(range=[0, ymax]), showlegend=False)
        ui.add_player(fig, duration=1300, transition=900, prefix="Feature set: ")
        with c2:
            ui.show(fig, 470)

    ui.section("Stability across walk-forward folds", "Press ▶ to step through fold 1 → 3. Later folds have more "
               "training history.", kicker="Animated folds")
    if not bf.empty:
        fcol = stem
        b = bf.sort_values(["fold", "experiment", "Model"])
        fig = px.bar(b, x="experiment", y=fcol, color="Model", barmode="group", animation_frame="fold",
                     color_discrete_map=ui.MODEL_COLORS, range_y=[0, float(b[fcol].max()) * 1.15],
                     category_orders={"Model": ["LSTM-AE", "GRU-AE", "VAE"], "experiment": D.EXPS})
        fig.layout.updatemenus, fig.layout.sliders = [], []
        fig.update_layout(title=f"{label} per fold", yaxis_title=label)
        ui.add_player(fig, duration=1400, transition=900, prefix="")
        ui.show(fig, 450)

    c1, c2 = st.columns(2)
    with c1:
        ui.section("Architecture profile", kicker="Radar")
        e = st.select_slider("Feature set for the radar", D.EXPS, value="E4")
        axes = ["PR-AUC", "ROC-AUC", "F1", "Precision", "Recall", "Early detection"]
        fig = go.Figure()
        for mdl in ["LSTM-AE", "GRU-AE", "VAE"]:
            r = comp[(comp["Model"] == mdl) & (comp["experiment"] == e)]
            if r.empty:
                continue
            r = r.iloc[0]
            vals = [r.syn_pr_auc_mean, r.syn_roc_auc_mean, r.syn_f1_mean, r.syn_precision_mean, r.syn_recall_mean,
                    1 / (1 + r.syn_mean_delay_days_mean)]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=axes + axes[:1], name=mdl, fill="toself",
                                          line=dict(color=ui.MODEL_COLORS[mdl], width=2.5), opacity=.85))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], gridcolor="rgba(148,163,184,.15)"),
                                     angularaxis=dict(gridcolor="rgba(148,163,184,.15)")),
                          title=f"{e}: early detection = 1 / (1 + mean delay days)")
        ui.show(fig, 440)
    with c2:
        ui.section("Statistical significance", kicker="Wilcoxon signed-rank")
        if not sig.empty:
            s = sig[sig["metric"] == "pr_auc"].copy().iloc[::-1]
            s["label"] = s["comparison"].str.replace("gru_ae", "GRU-AE").str.replace("lstm_ae", "LSTM-AE").str.replace("vae", "VAE")
            col = np.where(s["wilcoxon_p"] >= .05, "#64748b", np.where(s["mean_diff"] > 0, ui.EMERALD, ui.RED))
            fig = go.Figure()
            fig.add_trace(go.Bar(x=s["mean_diff"], y=s["label"], orientation="h", marker=dict(color=col, opacity=.85),
                                 text=[f"p={p:.1e}" for p in s["wilcoxon_p"]], textposition="outside",
                                 textfont=dict(size=10, color=ui.MUTED),
                                 customdata=np.stack([s["share_b_better"], s["n_pairs"]], axis=1),
                                 hovertemplate="%{y}<br>Δ PR-AUC %{x:+.3f}<br>B better in %{customdata[0]:.0%} "
                                               "of %{customdata[1]} pairs<extra></extra>"))
            fig.add_vline(x=0, line_color="rgba(226,232,240,.4)")
            fig.update_layout(title="Mean Δ PR-AUC (B − A); grey = not significant at 5%", showlegend=False,
                              xaxis=dict(range=[min(-.05, s["mean_diff"].min() * 1.3), s["mean_diff"].max() * 1.45]),
                              margin=dict(l=10, r=10, t=56, b=10))
            ui.show(fig, 520)

    ui.section("What each configuration detects", kicker="Per anomaly type")
    if not syn.empty:
        met = st.radio("Value", ["pr_auc", "recall", "f1"], horizontal=True,
                       format_func=lambda x: {"pr_auc": "PR-AUC", "recall": "Recall @ threshold", "f1": "F1"}[x])
        pv = syn.groupby(["Model", "experiment", "anomaly_type"])[met].mean().reset_index()
        pv["config"] = pv["Model"] + " · " + pv["experiment"]
        hm = pv.pivot(index="config", columns="anomaly_type", values=met)[D.ANOMALY_TYPES]
        hm.columns = [D.TYPE_LABEL[c] for c in hm.columns]
        fig = px.imshow(hm, text_auto=".2f", aspect="auto", color_continuous_scale=SEQ_SCALE)
        fig.update_layout(title="Mean over folds", coloraxis_colorbar=dict(title=""), xaxis_title=None, yaxis_title=None)
        ui.show(fig, 560)
        ui.callout("Volume spikes are barely detected (×5–15 adds only 1.6–2.7 to log volume, about 1.5–2.5 robust σ "
                   "for these liquid stocks). Pure settlement shifts peak at PR-AUC ≈ 0.19 because the UIN ratio is very "
                   "noisy day to day (std of the daily change ≈ 16 pp).", "info")


# =========================================================================== 6. SETTLEMENT
def page_settlement():
    ui.page_header("Settlement deep-dive", "The thesis question: does the NCCPL UIN-wise settlement ratio show something "
                   "that price and volume cannot?", "RQ2 · RQ5")
    syn, sig, bf = D.synthetic(), D.significance(), D.by_fold()
    if not sig.empty:
        cards = []
        for i, (c, lab) in enumerate([("E3 vs E1 (settlement-related types)", "Settlement-type anomalies, E3 vs E1"),
                                      ("E4 vs E2 (settlement-related types)", "Settlement-type anomalies, E4 vs E2"),
                                      ("E3 vs E1 (price/volume-only types)", "Price/volume-only anomalies, E3 vs E1"),
                                      ("E4 vs E2 (price/volume-only types)", "Price/volume-only anomalies, E4 vs E2")]):
            r = sig_row(sig, c)
            if r is None:
                continue
            color = ui.EMERALD if r["wilcoxon_p"] < .05 and r["mean_diff"] > 0 else (ui.RED if r["wilcoxon_p"] < .05 else ui.MUTED)
            cards.append(ui.card(f'<div class="big" style="color:{color}">{r["mean_diff"]:+.3f}</div>'
                                 f'<div class="muted">Δ PR-AUC · p = {r["wilcoxon_p"]:.1e} · B better in '
                                 f'{r["share_b_better"]:.0%} of {int(r["n_pairs"])} pairs</div>{verdict(r)}',
                                 lab, delay=i * .08))
        ui.grid(cards, 250)
        ui.callout("📌 The overall settlement gain comes from <b>settlement-type</b> injections. On pure price/volume "
                   "anomalies, settlement features do not help and may slightly dilute detection. The headline result is "
                   "partly circular by construction of the synthetic set, and the thesis reports it that way.")

    c1, c2 = st.columns(2)
    with c1:
        ui.section("Pure settlement shifts", kicker="Synthetic")
        if not syn.empty:
            s = syn[syn["anomaly_type"] == "settlement_shift"].groupby(["Model", "experiment"], as_index=False)["pr_auc"].mean()
            fig = px.bar(s, x="experiment", y="pr_auc", color="Model", barmode="group", color_discrete_map=ui.MODEL_COLORS,
                         text=s["pr_auc"].map("{:.3f}".format))
            fig.add_hline(y=D.RANDOM_PR_AUC, line_dash="dot", line_color=ui.RED, annotation_text="random")
            fig.update_traces(textposition="outside")
            fig.update_layout(title="PR-AUC on injected settlement shifts", yaxis_title="PR-AUC")
            ui.show(fig, 400)
    with c2:
        ui.section("Real data: which days change?", kicker="Overlap")
        ov = D.read_csv("results/settlement_overlap_real.csv")
        if need(ov, "settlement_overlap_real.csv"):
            ov["pair"] = ov["model"].map(D.MODEL_LABEL) + "  " + ov["with_settlement"] + " vs " + ov["without"]
            fig = go.Figure()
            fig.add_trace(go.Bar(y=ov["pair"], x=-ov["only_without_settlement"], orientation="h",
                                 name="flagged only WITHOUT settlement", marker_color=ui.ROSE,
                                 text=ov["only_without_settlement"], textposition="inside",
                                 hovertemplate="%{y}: %{text} days<extra></extra>"))
            fig.add_trace(go.Bar(y=ov["pair"], x=ov["only_with_settlement"], orientation="h",
                                 name="flagged only WITH settlement", marker_color=ui.GOLD,
                                 text=ov["only_with_settlement"], textposition="inside",
                                 hovertemplate="%{y}: %{text} days<extra></extra>"))
            fig.update_layout(barmode="relative", title="Days that flip when settlement is added (real test data)",
                              xaxis=dict(title="← lost       stock-days       gained →", tickvals=[]))
            ui.show(fig, 400)
    ui.callout("The overlap goes both ways: adding settlement flags some new days and un-flags others in similar "
               "numbers (ratio 0.94–1.85). Settlement changes <i>which</i> days look unusual. Whether the new ones "
               "matter economically needs expert review.", "info")

    ui.section("Category mix of real flags", "Each flagged real test day is labelled by the feature group(s) whose "
               "error exceeded their own threshold.", kicker="Explainability")
    if not bf.empty:
        cc = [c for c in bf.columns if c.startswith("real_cat_share_")]
        cm = bf.groupby(["Model", "experiment"])[cc].mean().fillna(0).reset_index()
        cm = cm.melt(id_vars=["Model", "experiment"], var_name="category", value_name="share")
        cm["category"] = cm["category"].str.replace("real_cat_share_", "")
        cm["config"] = cm["Model"] + " · " + cm["experiment"]
        order = [c for c in ui.CAT_COLORS if c != "normal"]
        fig = px.bar(cm, x="share", y="config", color="category", orientation="h", color_discrete_map=ui.CAT_COLORS,
                     category_orders={"category": order})
        fig.update_layout(barmode="stack", title="Share of flags per category (mean over folds)",
                          xaxis=dict(tickformat=".0%", title=None), yaxis_title=None, legend_title=None)
        ui.show(fig, 520)

    ev = D.read_csv("results/event_study_direction.csv")
    if not ev.empty:
        ui.section("What happened next? (descriptive)", f"Next-day direction after {PRIMARY_LABEL} flags vs normal days. "
                   "This is an association, not a trading signal.", kicker="Event study")
        e = ev.copy()
        e["sig"] = np.where(e["p_vs_50pct"] < .05, "p < 0.05 vs 50%", "not significant")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=e["group"], y=e["next_day_up_pct"], marker_color=np.where(e["p_vs_50pct"] < .05, ui.EMERALD, "#475569"),
                             text=[f"{v:.0f}%<br>n={n}" for v, n in zip(e["next_day_up_pct"], e["n"])], textposition="outside",
                             name="next day up %"))
        fig.add_hline(y=50, line_dash="dot", line_color=ui.MUTED, annotation_text="coin flip")
        fig.update_layout(title="% of cases where the next day closed up (green = significant vs 50%)",
                          yaxis=dict(range=[0, 100], title="% up next day"), xaxis_tickangle=-25)
        ui.show(fig, 440)

    ua = D.read_csv("results/settlement_unique_anomalies.csv")
    if not ua.empty:
        ui.section("Flagged only when settlement is included", "Candidates for expert review "
                   "(results/settlement_unique_anomalies.csv).", kicker="Review queue")
        c1, c2 = st.columns(2)
        ms = c1.selectbox("Model ", sorted(ua["model"].unique()), format_func=D.MODEL_LABEL.get)
        es = c2.selectbox("Feature set ", sorted(ua[ua["model"] == ms]["experiment"].unique()))
        t = ua[(ua["model"] == ms) & (ua["experiment"] == es)].sort_values("overall_anomaly_score", ascending=False)
        st.dataframe(t[["date", "symbol", "close", "volume", "settlement_ratio_pct", "settlement_change_pp", "ret_cc",
                        "overall_anomaly_score", "settlement_anomaly_score", "anomaly_category"]].head(200),
                     hide_index=True, width="stretch", column_config={
                         "overall_anomaly_score": st.column_config.ProgressColumn("overall score", min_value=0,
                                                                                  max_value=float(t["overall_anomaly_score"].max() or 1), format="%.2f"),
                         "ret_cc": st.column_config.NumberColumn("return", format="percent"),
                         "settlement_change_pp": st.column_config.NumberColumn("Δ settlement (pp)", format="%.1f")})


# =========================================================================== 7. EXPLORER
def categorize(d: pd.DataFrame, k: float):
    groups = [g for g in D.GROUPS if d[f"{g}_anomaly_score"].notna().any()]
    flagged = d["overall_anomaly_score"] >= k
    cat = pd.Series("", index=d.index, dtype=object)
    for g in groups:
        hit = d[f"{g}_anomaly_score"].fillna(0) >= k
        cat = cat.mask(hit, cat + np.where(cat.eq(""), "", "+") + g)
    cat = cat.mask(cat.eq(""), "joint_pattern").where(flagged, "normal")
    return flagged, cat, groups


def page_explorer():
    ui.page_header("Anomaly explorer", "Pick a stock and a configuration and see every test day scored online, so day "
                   "T only uses data up to T.", f'<span class="live-dot"></span>Live view of the test periods')
    c1, c2, c3, c4 = st.columns([1, 1.3, 1, 1.4])
    model = c1.selectbox("Model", D.MODELS, format_func=D.MODEL_LABEL.get, index=D.MODELS.index(PRIMARY["model"]))
    exp = c2.selectbox("Feature set", D.EXPS, format_func=D.EXP_LABEL.get, index=D.EXPS.index(PRIMARY["experiment"]))
    preds = D.predictions(model, exp)
    if not need(preds, f"results/predictions/{model}_{exp}_predictions.csv"):
        return
    syms = sorted(preds["symbol"].unique())
    counts = preds.groupby("symbol")["anomaly_flag"].sum()
    default_sym = counts.idxmax() if counts.max() > 0 else syms[0]   # open on the stock with the most flags
    sym = c3.selectbox("Stock", syms, index=syms.index(default_sym),
                       format_func=lambda s: f"{s}  ({int(counts.get(s, 0))} flags)")
    k = c4.slider("Threshold multiplier (1.0 = validation 99th pct)", .5, 3.0, 1.0, .1)

    d = preds[preds["symbol"] == sym].sort_values("date").reset_index(drop=True)
    flagged, cat, groups = categorize(d, k)
    d["flag"], d["cat"] = flagged, cat
    f = d[d["flag"]]
    m = st.columns(5)
    m[0].metric("Test days scored", f"{len(d):,}")
    m[1].metric("Flagged days", int(d["flag"].sum()))
    m[2].metric("Flag rate", f'{d["flag"].mean():.2%}', f'{d["flag"].mean() - 0.01:+.2%} vs 1% target', delta_color="off")
    m[3].metric("Max overall score", f'{d["overall_anomaly_score"].max():.2f}×')
    m[4].metric("Top category", f["cat"].mode().iat[0] if not f.empty else "–")

    tab1, tab2 = st.tabs(["📈 Full view", "▶ Replay the test period"])
    with tab1:
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.035, row_heights=[.36, .14, .18, .32],
                            subplot_titles=("Close price and flagged days", "Volume", "Settlement ratio (%)",
                                            "Anomaly scores (÷ threshold)"))
        fig.add_trace(go.Scatter(x=d["date"], y=d["close"], name="close", line=dict(color="#cbd5e1", width=1.6),
                                 fill="tozeroy", fillcolor="rgba(56,189,248,.05)", showlegend=False), 1, 1)
        for c, g in f.groupby("cat"):
            fig.add_trace(go.Scatter(x=g["date"], y=g["close"], mode="markers", name=c, legendgroup=c,
                                     marker=dict(size=12, color=ui.CAT_COLORS.get(c, ui.RED), line=dict(width=2, color=ui.BG)),
                                     customdata=np.stack([g["overall_anomaly_score"], g["ret_cc"] * 100,
                                                          g["settlement_ratio_pct"]], axis=1),
                                     hovertemplate="%{x|%d %b %Y}<br>close %{y:.2f}<br>score %{customdata[0]:.2f}×"
                                                   "<br>return %{customdata[1]:+.2f}%<br>settlement %{customdata[2]:.1f}%"
                                                   f"<extra>{c}</extra>"), 1, 1)
        fig.add_trace(go.Bar(x=d["date"], y=d["volume"], showlegend=False, name="volume",
                             marker_color=np.where(d["flag"], ui.ROSE, "rgba(244,114,182,.32)")), 2, 1)
        fig.add_trace(go.Scatter(x=d["date"], y=d["settlement_ratio_pct"], showlegend=False, name="settlement %",
                                 line=dict(color=ui.GOLD, width=1.5), connectgaps=False), 3, 1)
        fig.add_trace(go.Scatter(x=d["date"], y=d["overall_anomaly_score"], name="overall", fill="tozeroy",
                                 line=dict(color=ui.EMERALD, width=1.8), fillcolor="rgba(52,211,153,.13)"), 4, 1)
        for g in groups:
            fig.add_trace(go.Scatter(x=d["date"], y=d[f"{g}_anomaly_score"], name=f"{g} score",
                                     line=dict(color=ui.GROUP_COLORS[g], width=1, dash="dot"), opacity=.85), 4, 1)
        fig.add_hline(y=k, row=4, col=1, line_dash="dash", line_color=ui.RED,
                      annotation_text=f"threshold × {k:.1f}", annotation_font_color=ui.RED)
        for i, fo in enumerate(cfg.FOLDS):
            fig.add_vrect(x0=fo["val_end"], x1=fo["test_end"], row="all", col=1, line_width=0, layer="below",
                          fillcolor=[ui.SKY, ui.VIOLET, ui.EMERALD][i], opacity=.045)
            fig.add_annotation(x=pd.Timestamp(fo["val_end"]) + (pd.Timestamp(fo["test_end"]) - pd.Timestamp(fo["val_end"])) / 2,
                               y=1.0, yref="paper", text=f"{fo['name']} test", showarrow=False,
                               font=dict(size=11, color=ui.MUTED), yshift=18)
        fig.update_yaxes(type="log", row=2, col=1)
        fig.update_layout(legend=dict(y=1.06), margin=dict(t=80))
        fig.update_annotations(font_size=12)
        ui.show(fig, 860)

    with tab2:
        n = len(d)
        step = max(1, n // 80)
        cuts = list(range(step, n, step)) + [n]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.05, row_heights=[.62, .38])

        def tr(i):
            s = d.iloc[:i]
            ff = s[s["flag"]]
            return [go.Scatter(x=s["date"], y=s["close"], line=dict(color=ui.SKY, width=2), name="close"),
                    go.Scatter(x=ff["date"], y=ff["close"], mode="markers", name="flagged",
                               marker=dict(size=13, color=[ui.CAT_COLORS.get(c, ui.RED) for c in ff["cat"]],
                                           line=dict(width=2, color=ui.BG))),
                    go.Scatter(x=s["date"], y=s["overall_anomaly_score"], fill="tozeroy", name="overall score",
                               line=dict(color=ui.EMERALD, width=1.6), fillcolor="rgba(52,211,153,.15)")]

        init = tr(cuts[0])
        fig.add_trace(init[0], 1, 1)
        fig.add_trace(init[1], 1, 1)
        fig.add_trace(init[2], 2, 1)
        fig.frames = [go.Frame(data=tr(i), traces=[0, 1, 2], name=d["date"].iloc[i - 1].strftime("%d %b %Y")) for i in cuts]
        fig.add_hline(y=k, row=2, col=1, line_dash="dash", line_color=ui.RED)
        xr = [d["date"].min(), d["date"].max()]
        pr = [d["close"].min() * .95, d["close"].max() * 1.05]
        fig.update_layout(xaxis=dict(range=xr), xaxis2=dict(range=xr), yaxis=dict(range=pr, title="close"),
                          yaxis2=dict(range=[0, max(float(d["overall_anomaly_score"].max()) * 1.1, k * 1.2)], title="score"),
                          title=f"{sym}: replaying {D.MODEL_LABEL[model]} · {exp}, one frame ≈ {step} trading days",
                          showlegend=False)
        ui.add_player(fig, duration=110, transition=60, prefix="up to ")
        ui.show(fig, 560)

    ui.section(f"Flagged days for {sym}", kicker="Detail")
    if f.empty:
        st.info("No days above this threshold. Lower the multiplier to see near-misses.")
    else:
        t = f.sort_values("overall_anomaly_score", ascending=False)[
            ["date", "fold", "close", "ret_cc", "volume", "volume_pct_change", "settlement_ratio_pct", "settlement_change_pp",
             "overall_anomaly_score", "price_anomaly_score", "volume_anomaly_score", "settlement_anomaly_score", "cat"]]
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "date": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "ret_cc": st.column_config.NumberColumn("return", format="percent"),
            "volume_pct_change": st.column_config.NumberColumn("Δ volume", format="percent"),
            "overall_anomaly_score": st.column_config.ProgressColumn("overall", min_value=0,
                                                                     max_value=float(t["overall_anomaly_score"].max()), format="%.2f×"),
            "cat": "category"})

    ui.section("Market pulse: the whole universe, month by month", "Each bubble is one stock-month: its worst price "
               "score against its worst settlement (or volume) score. Bubble size = number of flags. The dashed lines "
               "are the group thresholds, so the top-right quadrant means both groups were unusual.", kicker="Animated")
    ycol = "settlement_anomaly_score" if preds["settlement_anomaly_score"].notna().any() else (
        "volume_anomaly_score" if preds["volume_anomaly_score"].notna().any() else None)
    if ycol is None:
        st.info("E1 has only the price group. Choose E2–E4 to see the pulse chart.")
    else:
        p = preds.assign(month=preds["date"].dt.strftime("%Y-%m"))
        a = p.groupby(["month", "symbol"], as_index=False).agg(price=("price_anomaly_score", "max"), other=(ycol, "max"),
                                                               flags=("anomaly_flag", "sum"))
        a["price"], a["other"] = a["price"].clip(lower=.05), a["other"].fillna(.05).clip(lower=.05)
        a["size"] = a["flags"] * 6 + 4
        a = a.sort_values("month")
        fig = px.scatter(a, x="price", y="other", size="size", color="flags", hover_name="symbol", animation_frame="month",
                         animation_group="symbol", size_max=34, color_continuous_scale=[[0, "#334155"], [.3, ui.SKY], [1, ui.RED]],
                         range_color=[0, max(3, int(a["flags"].max()))], hover_data={"size": False, "flags": True})
        fig.layout.updatemenus, fig.layout.sliders = [], []
        hi_x, hi_y = float(a["price"].quantile(.999)) * 1.3, float(a["other"].quantile(.999)) * 1.3
        fig.update_xaxes(type="log", range=[np.log10(.05), np.log10(max(hi_x, 3))], title="max price score (÷ threshold)")
        fig.update_yaxes(type="log", range=[np.log10(.05), np.log10(max(hi_y, 3))],
                         title=f"max {ycol.split('_')[0]} score (÷ threshold)")
        fig.add_vline(x=1, line_dash="dash", line_color="rgba(248,113,113,.6)")
        fig.add_hline(y=1, line_dash="dash", line_color="rgba(248,113,113,.6)")
        fig.update_traces(marker=dict(line=dict(width=1, color=ui.BG), opacity=.85))
        fig.update_layout(title=f"{D.MODEL_LABEL[model]} · {exp}", coloraxis_colorbar=dict(title="flags"))
        ui.add_player(fig, duration=900, transition=700, prefix="Month: ")
        ui.show(fig, 600)


# =========================================================================== 8. FINDINGS
def page_findings():
    ui.page_header("Findings & limitations", "What the experiments show, what they don't, and what an examiner should "
                   "keep in mind.", "Stage 08 · conclusions")
    comp, sig = D.comparison(), D.significance()
    best = comp.loc[comp["syn_pr_auc_mean"].idxmax()] if not comp.empty else None
    r_s, r_pv = sig_row(sig, "E4 vs E2 (settlement-related types)"), sig_row(sig, "E4 vs E2 (price/volume-only types)")
    r_vae = sig_row(sig, "vae vs gru_ae")
    takeaways = [
        ("🏆", "VAE + all three feature groups wins",
         f"{best['Model']} · {best['experiment']} reaches PR-AUC {best['syn_pr_auc_mean']:.3f} "
         f"(~{best['syn_pr_auc_mean'] / D.RANDOM_PR_AUC:.0f}× random) and the shortest detection delay "
         f"({best['syn_mean_delay_days_mean']:.2f} days)." if best is not None else ""),
        ("🧠", "The probabilistic model beats deterministic AEs",
         f"VAE vs GRU-AE: Δ PR-AUC {r_vae['mean_diff']:+.3f}, p = {r_vae['wilcoxon_p']:.1e}. LSTM and GRU are "
         "statistically indistinguishable." if r_vae is not None else ""),
        ("🏦", "Settlement adds a new dimension",
         f"On settlement-type anomalies E4 vs E2 gains {r_s['mean_diff']:+.3f} PR-AUC (p = {r_s['wilcoxon_p']:.1e}). "
         "Pure settlement shifts are invisible without these features." if r_s is not None else ""),
        ("⚖️", "…but it is not free",
         f"On price/volume-only anomalies E4 vs E2 changes PR-AUC by {r_pv['mean_diff']:+.3f} (p = {r_pv['wilcoxon_p']:.2f}). "
         "Extra inputs slightly dilute the pure price/volume signal." if r_pv is not None else ""),
        ("📈", "Volume helps everywhere", "Adding volume improves both price-only (E2 vs E1) and price+settlement "
         "(E4 vs E3) models significantly."),
        ("🌦️", "Thresholds drift across regimes", "Validation targets ~1% flags, but realised rates were 0.3–3.4% per "
         "fold. A calmer H2-2025 and a more turbulent 2026 show that flag rates must be read relative to the period."),
    ]
    ui.grid([ui.card(f'<div class="muted">{body}</div>', f"{ic} {t}", "accent-l", delay=i * .07)
             for i, (ic, t, body) in enumerate(takeaways)], 330)

    ui.section("Limitations", kicker="Honest reporting")
    lims = [
        ("No verified labels", "Real-data results are descriptive. Synthetic results measure sensitivity to "
         "hand-designed perturbations whose sizes are assumptions."),
        ("Unlabelled real anomalies", "Counted as negatives in the synthetic evaluation, which biases precision down "
         "for every configuration equally."),
        ("PSX data gaps", "229 of 1,100 trading days lack verified PSX data. Gaps are masked, not imputed. "
         "psx_date_repair.py can fix this."),
        ("Noisy settlement ratio", "Its daily change has a std of ~16 pp, which limits how distinctive a settlement anomaly can be."),
        ("Single seed", "One seed per configuration (CPU budget). Variability is reported across folds instead."),
        ("Universe scope", "100 liquid equities. Results may not transfer to thinly traded stocks."),
    ]
    ui.grid([ui.card(f'<div class="muted">{b}</div>', t, delay=i * .06) for i, (t, b) in enumerate(lims)], 300)

    ui.section("Deliverables", kicker="Reproducibility")
    deliver = [("Modular code", "preprocessing/ · models/ · experiments/ · visualization/"),
               ("Checkpoints", "results/checkpoints/<fold>/<model>_<exp>.pt (+ json, training log)"),
               ("Predictions", "results/predictions/*.csv and by_stock/<SYMBOL>.csv"),
               ("Comparison", "model_comparison.csv, feature_ablation.csv, significance_tests.csv"),
               ("Reports", "data_inspection_report.md, research_findings.md"),
               ("Expert template", "expert_validation_template.csv: top flags, ready for labelling")]
    ui.grid([ui.card(f'<div class="mono" style="color:#94a3b8">{b}</div>', t, delay=i * .05) for i, (t, b) in enumerate(deliver)], 300)

    c1, c2 = st.columns(2)
    rf = D.read_text("results/research_findings.md")
    ev = D.read_text("results/expert_validation_template.csv")
    if rf:
        c1.download_button("⬇ research_findings.md", rf, "research_findings.md", "text/markdown", width="stretch")
    if ev:
        c2.download_button("⬇ expert_validation_template.csv", ev, "expert_validation_template.csv", "text/csv", width="stretch")
    if rf:
        with st.expander("📄 Full auto-generated research findings report"):
            st.markdown(rf)
    ir = D.read_text("results/data_inspection_report.md")
    if ir:
        with st.expander("🔍 Full data inspection report"):
            st.markdown(ir)

    ui.callout("⚠️ An anomaly score is a statistical deviation from patterns learned on past data. It is <b>not</b> "
               "evidence of manipulation, insider trading or fraud.")


# =========================================================================== navigation
ui.inject_css()
pages = [
    st.Page(page_overview, title="Overview", icon=":material/home:", url_path="overview", default=True),
    st.Page(page_data, title="Data & quality", icon=":material/database:", url_path="data"),
    st.Page(page_method, title="Method", icon=":material/schema:", url_path="method"),
    st.Page(page_training, title="Training", icon=":material/model_training:", url_path="training"),
    st.Page(page_results, title="Results", icon=":material/leaderboard:", url_path="results"),
    st.Page(page_settlement, title="Settlement deep-dive", icon=":material/account_balance:", url_path="settlement"),
    st.Page(page_explorer, title="Anomaly explorer", icon=":material/troubleshoot:", url_path="explorer"),
    st.Page(page_findings, title="Findings", icon=":material/lightbulb:", url_path="findings"),
]
nav = st.navigation(pages)
with st.sidebar:
    ui.html(f"""
    <div style="margin-top:8px;padding:14px 14px;border:1px solid rgba(52,211,153,.25);border-radius:14px;background:rgba(15,22,38,.7)">
    <div class="side-brand">PSX · Anomaly Lab</div>
    <div class="muted" style="font-size:.8rem;margin-top:4px">Deep learning anomaly detection with NCCPL settlement data</div>
    <div style="margin-top:10px">{ui.pill("Primary: " + PRIMARY_LABEL, "good")}</div>
    <div style="margin-top:2px">{ui.pill("Thresholds: val Q99", "sky")}{ui.pill("Seed 42", "neutral")}</div>
    </div>
    <div class="muted" style="font-size:.72rem;margin-top:12px;line-height:1.45">
    Scores are statistical deviations, not evidence of wrongdoing.</div>""")
nav.run()
