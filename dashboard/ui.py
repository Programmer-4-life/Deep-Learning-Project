"""Visual system: colour tokens, global CSS (with the entrance / hover / glow animations), a Plotly template and
small HTML helpers shared by every page."""
from __future__ import annotations

import textwrap

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --------------------------------------------------------------------------- colour tokens
BG, PANEL, LINE = "#070b14", "#0f1626", "rgba(148,163,184,.14)"
TEXT, MUTED = "#e2e8f0", "#94a3b8"
EMERALD, SKY, VIOLET, GOLD, ROSE, RED = "#34d399", "#38bdf8", "#a78bfa", "#fbbf24", "#f472b6", "#f87171"

MODEL_COLORS = {"LSTM-AE": SKY, "GRU-AE": VIOLET, "VAE": EMERALD}
EXP_COLORS = {"E1": "#64748b", "E2": SKY, "E3": GOLD, "E4": EMERALD}
GROUP_COLORS = {"price": "#60a5fa", "volume": ROSE, "settlement": GOLD}
CAT_COLORS = {
    "price": "#60a5fa", "volume": ROSE, "settlement": GOLD,
    "price+volume": "#c084fc", "price+settlement": EMERALD, "volume+settlement": "#fb923c",
    "price+volume+settlement": RED, "joint_pattern": "#e2e8f0", "normal": "#475569",
}
TYPE_COLORS = {
    "price_shock": "#60a5fa", "volume_spike": ROSE, "settlement_shift": GOLD,
    "price_volume_divergence": "#c084fc", "price_settlement_divergence": EMERALD, "combined": RED,
}

# --------------------------------------------------------------------------- plotly template
pio.templates["psx"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#cbd5e1", size=13),
    colorway=[EMERALD, SKY, VIOLET, GOLD, ROSE, "#60a5fa", RED],
    xaxis=dict(gridcolor="rgba(148,163,184,.08)", zerolinecolor="rgba(148,163,184,.25)",
               linecolor="rgba(148,163,184,.25)", tickcolor="rgba(148,163,184,.25)"),
    yaxis=dict(gridcolor="rgba(148,163,184,.08)", zerolinecolor="rgba(148,163,184,.25)",
               linecolor="rgba(148,163,184,.25)", tickcolor="rgba(148,163,184,.25)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0),
    hoverlabel=dict(bgcolor=PANEL, bordercolor=EMERALD, font=dict(color=TEXT, family="Inter, sans-serif")),
    margin=dict(l=10, r=10, t=56, b=10),
    title=dict(font=dict(size=16, color=TEXT), x=0, xanchor="left"),
    transition=dict(duration=700, easing="cubic-in-out"),
))
pio.templates.default = "plotly_dark+psx"

# --------------------------------------------------------------------------- global CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
:root{--accent:#34d399;--accent2:#38bdf8;--violet:#a78bfa;--gold:#fbbf24;--rose:#f472b6;
      --panel:rgba(15,22,38,.72);--line:rgba(148,163,184,.14);--muted:#94a3b8;--text:#e2e8f0;}
html, body, .stApp, .stMarkdown, button, input, textarea {font-family:'Inter','Segoe UI',sans-serif !important;}
.stApp{background:
  radial-gradient(1100px 600px at 0% -10%, rgba(52,211,153,.10), transparent 60%),
  radial-gradient(900px 600px at 110% 0%, rgba(56,189,248,.09), transparent 60%),
  radial-gradient(900px 700px at 50% 120%, rgba(167,139,250,.07), transparent 60%), #070b14;}
.block-container{padding-top:1.6rem; max-width:1380px;}
header[data-testid="stHeader"]{background:transparent;}

/* ---------- keyframes ---------- */
@keyframes fadeUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes gradientShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(52,211,153,.6)}70%{box-shadow:0 0 0 12px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
@keyframes borderGlow{0%,100%{border-color:rgba(52,211,153,.25)}50%{border-color:rgba(56,189,248,.55)}}
@keyframes pop{0%{transform:scale(.4);opacity:0}70%{transform:scale(1.15);opacity:1}100%{transform:scale(1)}}
@keyframes sheen{0%{transform:translateX(-120%)}100%{transform:translateX(220%)}}

/* every Streamlit element eases in */
[data-testid="stElementContainer"]{animation:fadeUp .7s cubic-bezier(.2,.7,.2,1) both;}

/* ---------- section titles ---------- */
.section{margin:2.1rem 0 .9rem;}
.section-kicker{font-size:.72rem;letter-spacing:.18em;text-transform:uppercase;color:var(--accent);font-weight:700;}
.section-title{font-size:1.65rem;font-weight:800;color:var(--text);display:inline-block;position:relative;padding-bottom:6px;}
.section-title:after{content:"";position:absolute;left:0;bottom:0;height:3px;width:100%;border-radius:3px;
  background:linear-gradient(90deg,var(--accent),var(--accent2),var(--violet));transform-origin:left;animation:grow 1.1s .15s cubic-bezier(.2,.7,.2,1) both;}
.section-sub{color:var(--muted);margin-top:.45rem;max-width:900px;line-height:1.55;}

/* ---------- page header ---------- */
.page-head{padding:6px 0 4px;}
.page-head h1{font-size:2.3rem;font-weight:800;margin:0;line-height:1.15;
  background:linear-gradient(90deg,#34d399,#38bdf8,#a78bfa,#34d399);background-size:300% 100%;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:gradientShift 9s ease infinite;}
.page-head p{color:var(--muted);font-size:1.02rem;margin:.4rem 0 0;max-width:950px;line-height:1.55;}

/* ---------- cards ---------- */
.grid{display:grid;gap:14px;}
.card{position:relative;overflow:hidden;background:var(--panel);border:1px solid var(--line);border-radius:16px;
  padding:18px 20px;backdrop-filter:blur(8px);transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;
  animation:fadeUp .7s cubic-bezier(.2,.7,.2,1) both;}
.card:before{content:"";position:absolute;top:0;left:0;width:40%;height:100%;
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.05),transparent);transform:translateX(-120%);}
.card:hover{transform:translateY(-4px);border-color:rgba(52,211,153,.45);box-shadow:0 14px 34px -14px rgba(52,211,153,.4);}
.card:hover:before{animation:sheen 1s ease;}
.card h4{margin:0 0 .35rem;font-size:1.02rem;font-weight:700;color:var(--text);}
.card .muted, .muted{color:var(--muted);font-size:.9rem;line-height:1.5;}
.card .big{font-size:1.9rem;font-weight:800;color:var(--text);line-height:1.1;}
.card .q{font-family:'JetBrains Mono',monospace;color:var(--accent);font-size:.78rem;font-weight:600;letter-spacing:.06em;}
.card.accent-l{border-left:3px solid var(--accent);}
.mono{font-family:'JetBrains Mono',monospace;font-size:.85rem;}

/* ---------- pills ---------- */
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.74rem;font-weight:700;margin:2px 4px 2px 0;
  animation:pop .5s cubic-bezier(.2,.7,.2,1) both;}
.pill.good{background:rgba(52,211,153,.13);color:#34d399;border:1px solid rgba(52,211,153,.35);}
.pill.warn{background:rgba(251,191,36,.12);color:#fbbf24;border:1px solid rgba(251,191,36,.35);}
.pill.bad{background:rgba(248,113,113,.12);color:#f87171;border:1px solid rgba(248,113,113,.35);}
.pill.neutral{background:rgba(148,163,184,.12);color:#cbd5e1;border:1px solid rgba(148,163,184,.3);}
.pill.sky{background:rgba(56,189,248,.12);color:#38bdf8;border:1px solid rgba(56,189,248,.35);}

.live-dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#34d399;animation:pulse 2s infinite;margin-right:8px;vertical-align:middle;}

/* ---------- callouts ---------- */
.callout{border-left:3px solid var(--gold);background:rgba(251,191,36,.07);padding:13px 18px;border-radius:0 12px 12px 0;
  color:#e5e7eb;line-height:1.55;animation:fadeUp .7s both;}
.callout.info{border-left-color:var(--accent2);background:rgba(56,189,248,.07);}
.callout.ok{border-left-color:var(--accent);background:rgba(52,211,153,.07);}

/* ---------- tables ---------- */
table.nice{width:100%;border-collapse:separate;border-spacing:0;font-size:.9rem;overflow:hidden;border-radius:14px;
  border:1px solid var(--line);background:var(--panel);}
table.nice th{text-align:left;color:var(--muted);font-weight:600;font-size:.75rem;letter-spacing:.08em;text-transform:uppercase;
  padding:10px 14px;border-bottom:1px solid var(--line);background:rgba(15,23,42,.6);}
table.nice td{padding:10px 14px;border-bottom:1px solid var(--line);color:#e5e7eb;vertical-align:top;}
table.nice tr:last-child td{border-bottom:none;}
table.nice tr{animation:fadeUp .6s both;}
table.nice tr:hover td{background:rgba(52,211,153,.05);}
.tick{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:8px;font-weight:800;
  animation:pop .5s cubic-bezier(.2,.7,.2,1) both;}
.tick.on{background:rgba(52,211,153,.16);color:#34d399;border:1px solid rgba(52,211,153,.4);}
.tick.off{background:rgba(148,163,184,.06);color:#475569;border:1px solid rgba(148,163,184,.15);}

/* ---------- streamlit widgets ---------- */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1220 0%,#070b14 100%);border-right:1px solid var(--line);}
[data-testid="stMetric"]{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:12px 16px;
  transition:transform .25s, border-color .25s;}
[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:rgba(52,211,153,.45);}
[data-testid="stMetricValue"]{font-weight:800;}
.stTabs [data-baseweb="tab-list"]{gap:6px;}
.stTabs [data-baseweb="tab"]{background:rgba(15,22,38,.6);border:1px solid var(--line);border-radius:10px;padding:6px 14px;}
.stTabs [aria-selected="true"]{border-color:rgba(52,211,153,.55)!important;background:rgba(52,211,153,.08)!important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{display:none;}
[data-testid="stPlotlyChart"]{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:6px 8px;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:var(--panel);}
.side-brand{font-weight:800;font-size:1.1rem;background:linear-gradient(90deg,#34d399,#38bdf8);-webkit-background-clip:text;
  background-clip:text;color:transparent;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def html(s: str) -> None:
    """Render raw HTML through markdown. Lines are stripped so indentation is never read as a code block."""
    st.markdown("\n".join(ln.strip() for ln in textwrap.dedent(s).splitlines() if ln.strip()),
                unsafe_allow_html=True)


def page_header(title: str, sub: str = "", kicker: str = "") -> None:
    k = f'<div class="section-kicker">{kicker}</div>' if kicker else ""
    html(f'<div class="page-head">{k}<h1>{title}</h1><p>{sub}</p></div>')


def section(title: str, sub: str = "", kicker: str = "") -> None:
    k = f'<div class="section-kicker">{kicker}</div>' if kicker else ""
    s = f'<div class="section-sub">{sub}</div>' if sub else ""
    html(f'<div class="section">{k}<div class="section-title">{title}</div>{s}</div>')


def pill(text: str, kind: str = "neutral") -> str:
    return f'<span class="pill {kind}">{text}</span>'


def card(body: str, title: str = "", cls: str = "", delay: float = 0.0) -> str:
    t = f"<h4>{title}</h4>" if title else ""
    return f'<div class="card {cls}" style="animation-delay:{delay:.2f}s">{t}{body}</div>'


def grid(cards: list[str], min_w: int = 240) -> None:
    html(f'<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax({min_w}px,1fr))">{"".join(cards)}</div>')


def callout(text: str, kind: str = "") -> None:
    html(f'<div class="callout {kind}">{text}</div>')


def frame(doc: str, height: int) -> None:
    """Render a self-contained animated HTML document (st.iframe on new Streamlit, components.html on old)."""
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(doc, height=height)


def show(fig: go.Figure, height: int | None = None, key: str | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def add_player(fig: go.Figure, duration: int = 700, transition: int = 500, redraw: bool = False,
               prefix: str = "", y: float = -0.08) -> go.Figure:
    """Play / pause buttons and a scrubber for a figure that already has frames."""
    play = dict(frame=dict(duration=duration, redraw=redraw), transition=dict(duration=transition, easing="cubic-in-out"),
                fromcurrent=True, mode="immediate")
    btn = dict(type="buttons", direction="left", showactive=False, x=0, xanchor="left", y=y, yanchor="top",
               pad=dict(t=0, r=10), bgcolor="rgba(52,211,153,.12)", bordercolor="rgba(52,211,153,.5)",
               font=dict(color=EMERALD, size=12),
               buttons=[dict(label="▶  Play", method="animate", args=[None, play]),
                        dict(label="❚❚  Pause", method="animate",
                             args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                transition=dict(duration=0))])])
    steps = [dict(method="animate", label=f.name,
                  args=[[f.name], dict(mode="immediate", frame=dict(duration=duration, redraw=redraw),
                                       transition=dict(duration=transition))]) for f in fig.frames]
    slider = dict(active=0, steps=steps, x=0.16, len=0.84, y=y + 0.02, yanchor="top", pad=dict(t=0, b=0),
                  bgcolor="rgba(148,163,184,.15)", activebgcolor=EMERALD, bordercolor="rgba(0,0,0,0)",
                  tickcolor="rgba(148,163,184,.3)", font=dict(color=MUTED, size=11),
                  currentvalue=dict(prefix=prefix, font=dict(color=EMERALD, size=13), xanchor="left"),
                  transition=dict(duration=transition))
    fig.update_layout(updatemenus=[btn], sliders=[slider])
    fig.update_layout(margin=dict(b=90))
    return fig
