"""Self-contained animated HTML/SVG blocks, rendered through streamlit.components (an iframe), so they can use
JavaScript count-ups and SMIL/CSS animations independently of Streamlit's markdown sanitiser."""
from __future__ import annotations

import random

BASE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet" media="print" onload="this.media='all'">
<style>
*{box-sizing:border-box} html,body{margin:0;padding:0;background:transparent;color:#e2e8f0;
font-family:Inter,'Segoe UI',sans-serif;overflow:hidden}
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes gradientShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(52,211,153,.6)}70%{box-shadow:0 0 0 12px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
%CSS%
</style></head><body>%BODY%</body></html>"""


def _doc(css: str, body: str) -> str:
    return BASE.replace("%CSS%", css).replace("%BODY%", body)


# --------------------------------------------------------------------------- hero
def hero(primary_label: str) -> str:
    rnd = random.Random(11)
    n, y, pts, spike = 120, 120.0, [], 86
    for i in range(n):
        y += rnd.gauss(0, 4.2) - (y - 120) * 0.06
        if i == spike:
            y -= 58
        if i == spike + 1:
            y += 40
        pts.append((8 + i * (584 / (n - 1)), max(18, min(182, y))))
    poly = " ".join(f"{x:.1f},{v:.1f}" for x, v in pts)
    sx, sy = pts[spike]
    css = """
html,body{height:100%}
.hero{position:relative;border-radius:22px;padding:28px 34px;height:calc(100vh - 6px);overflow:hidden;
  background:linear-gradient(135deg,rgba(15,22,38,.92),rgba(10,16,30,.85));border:1px solid rgba(52,211,153,.25);
  display:flex;gap:24px;align-items:center;animation:fadeUp .8s both, glow 6s ease-in-out infinite}
@keyframes glow{0%,100%{border-color:rgba(52,211,153,.25);box-shadow:0 0 0 rgba(0,0,0,0)}
  50%{border-color:rgba(56,189,248,.5);box-shadow:0 0 60px -20px rgba(56,189,248,.45)}}
.hero:before{content:"";position:absolute;inset:-40%;background:conic-gradient(from 0deg,transparent,rgba(52,211,153,.07),transparent 30%);
  animation:spin 14s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.left{position:relative;flex:1.6;z-index:2}
.right{position:relative;flex:1;z-index:2;min-width:260px}
.eyebrow{font-size:.75rem;letter-spacing:.2em;text-transform:uppercase;color:#34d399;font-weight:700;display:flex;align-items:center}
.dot{width:9px;height:9px;border-radius:50%;background:#34d399;margin-right:10px;animation:pulse 2s infinite}
h1{font-size:2.3rem;line-height:1.12;margin:.5rem 0 .6rem;font-weight:800;
  background:linear-gradient(90deg,#e2e8f0,#34d399,#38bdf8,#a78bfa,#e2e8f0);background-size:300% 100%;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:gradientShift 10s ease infinite}
p{color:#94a3b8;font-size:1.02rem;line-height:1.55;margin:0 0 1rem;max-width:640px}
.badges span{display:inline-block;font-size:.75rem;font-weight:600;padding:4px 11px;border-radius:999px;margin:0 6px 6px 0;
  background:rgba(148,163,184,.08);border:1px solid rgba(148,163,184,.22);color:#cbd5e1;opacity:0;animation:fadeUp .6s forwards}
.badges span.hl{background:rgba(52,211,153,.12);border-color:rgba(52,211,153,.45);color:#34d399}
svg{width:100%;height:auto}
.line{fill:none;stroke:url(#lg);stroke-width:2.6;stroke-linejoin:round;stroke-dasharray:1600;stroke-dashoffset:1600;
  animation:draw 3.2s .3s cubic-bezier(.4,.1,.2,1) forwards}
.area{fill:url(#ag);opacity:0;animation:fadeIn 1.2s 2.6s forwards}
@keyframes draw{to{stroke-dashoffset:0}}
@keyframes fadeIn{to{opacity:1}}
.thr{stroke:#f87171;stroke-width:1.4;stroke-dasharray:6 6;opacity:0;animation:fadeIn .8s 1.2s forwards, dash 1.2s linear infinite}
@keyframes dash{to{stroke-dashoffset:-24}}
.ring{fill:none;stroke:#f87171;stroke-width:2;opacity:0;transform-origin:%SX%px %SY%px;transform-box:view-box;
  animation:ring 1.8s 2.9s ease-out infinite}
@keyframes ring{0%{opacity:.9;transform:scale(.3)}100%{opacity:0;transform:scale(2.6)}}
.spot{fill:#f87171;opacity:0;animation:fadeIn .4s 2.7s forwards}
.tag{opacity:0;animation:fadeIn .6s 3.1s forwards}
.lab{fill:#94a3b8;font-size:11px;font-family:'JetBrains Mono',monospace}
"""
    css = css.replace("%SX%", f"{sx:.1f}").replace("%SY%", f"{sy:.1f}")
    badges = ["PyTorch · from scratch · CPU", "LSTM-AE · GRU-AE · VAE", "4 feature sets (E1–E4)",
              "3-fold walk-forward", "100 liquid PSX equities", f"Primary: {primary_label}"]
    b = "".join(f'<span class="{"hl" if i == len(badges) - 1 else ""}" style="animation-delay:{.5 + i * .12:.2f}s">{t}</span>'
                for i, t in enumerate(badges))
    body = f"""
<div class="hero">
 <div class="left">
  <div class="eyebrow"><span class="dot"></span>MS Artificial Intelligence · Deep Learning project</div>
  <h1>Multivariate Anomaly Detection<br>on the Pakistan Stock Exchange</h1>
  <p>Do NCCPL <b style="color:#fbbf24">UIN-wise settlement ratios</b> help recurrent autoencoders spot unusual market
  behaviour that <b style="color:#60a5fa">price</b> and <b style="color:#f472b6">volume</b> alone would miss?</p>
  <div class="badges">{b}</div>
 </div>
 <div class="right">
  <svg viewBox="0 0 600 200" preserveAspectRatio="xMidYMid meet">
   <defs>
    <linearGradient id="lg" x1="0" x2="1"><stop offset="0" stop-color="#38bdf8"/><stop offset=".6" stop-color="#34d399"/><stop offset="1" stop-color="#a78bfa"/></linearGradient>
    <linearGradient id="ag" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="rgba(52,211,153,.25)"/><stop offset="1" stop-color="rgba(52,211,153,0)"/></linearGradient>
   </defs>
   <polygon class="area" points="8,200 {poly} 592,200"/>
   <polyline class="line" points="{poly}"/>
   <line class="thr" x1="8" x2="592" y1="{sy + 18:.1f}" y2="{sy + 18:.1f}"/>
   <circle class="ring" cx="{sx:.1f}" cy="{sy:.1f}" r="10"/>
   <circle class="spot" cx="{sx:.1f}" cy="{sy:.1f}" r="5"/>
   <g class="tag"><rect x="{sx - 150:.1f}" y="{sy - 34:.1f}" width="138" height="24" rx="7" fill="rgba(248,113,113,.14)" stroke="rgba(248,113,113,.6)"/>
   <text x="{sx - 141:.1f}" y="{sy - 18:.1f}" fill="#fca5a5" font-size="12" font-weight="700" font-family="Inter">score ≥ threshold</text></g>
   <text class="lab" x="10" y="196">reconstruction error, test period</text>
  </svg>
 </div>
</div>"""
    return _doc(css, body)


# --------------------------------------------------------------------------- KPI count-ups
def kpis(items: list[dict]) -> str:
    """items: dict(label, value, decimals=0, prefix='', suffix='', hint='', color='#34d399')"""
    css = """
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;padding:2px}
.k{position:relative;overflow:hidden;background:rgba(15,22,38,.78);border:1px solid rgba(148,163,184,.14);border-radius:16px;
  padding:15px 16px 13px;opacity:0;animation:fadeUp .7s cubic-bezier(.2,.7,.2,1) forwards;transition:transform .25s,border-color .25s}
.k:hover{transform:translateY(-4px);border-color:rgba(52,211,153,.5)}
.k:after{content:"";position:absolute;left:0;top:0;height:3px;width:100%;background:var(--c);transform-origin:left;
  animation:grow 1.4s .3s cubic-bezier(.2,.7,.2,1) both}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.v{font-size:1.85rem;font-weight:800;letter-spacing:-.02em;color:#f1f5f9;font-variant-numeric:tabular-nums}
.l{font-size:.8rem;color:#cbd5e1;font-weight:600;margin-top:2px}
.h{font-size:.72rem;color:#94a3b8;margin-top:3px}
"""
    cards = []
    for i, it in enumerate(items):
        cards.append(
            f'<div class="k" style="--c:{it.get("color", "#34d399")};animation-delay:{i * .09:.2f}s">'
            f'<div class="v" data-t="{it["value"]}" data-d="{it.get("decimals", 0)}" data-p="{it.get("prefix", "")}" '
            f'data-s="{it.get("suffix", "")}">0</div><div class="l">{it["label"]}</div>'
            f'<div class="h">{it.get("hint", "")}</div></div>')
    js = """<script>
document.querySelectorAll('.v').forEach((el,i)=>{const t=+el.dataset.t,d=+el.dataset.d,dur=1700,t0=performance.now()+i*90;
const f=n=>el.dataset.p+n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})+el.dataset.s;
function step(now){const p=Math.max(0,Math.min((now-t0)/dur,1)),e=1-Math.pow(1-p,4);el.textContent=f(t*e);if(p<1)requestAnimationFrame(step);}
requestAnimationFrame(step);});</script>"""
    return _doc(css, f'<div class="row">{"".join(cards)}</div>{js}')


# --------------------------------------------------------------------------- pipeline
STAGES = [
    ("🔍", "Inspect", "quality report, date integrity"),
    ("🧹", "Clean", "renames, stale dates, merge"),
    ("📊", "EDA", "distributions, correlations"),
    ("🧱", "Features", "10-day windows, robust z"),
    ("🧠", "Train", "36 models, early stopping"),
    ("🎯", "Detect", "99th-pct val thresholds"),
    ("🧪", "Evaluate", "synthetic injection, Wilcoxon"),
    ("📝", "Findings", "answers RQ1–RQ6"),
]


def pipeline() -> str:
    css = """
.wrap{position:relative;padding:18px 6px 6px}
.track{position:absolute;left:5%;right:5%;top:46px;height:3px;border-radius:3px;background:rgba(148,163,184,.12);overflow:hidden}
.track:after{content:"";position:absolute;top:0;left:-30%;width:30%;height:100%;
  background:linear-gradient(90deg,transparent,#34d399,#38bdf8,transparent);animation:run 2.6s linear infinite}
@keyframes run{to{left:100%}}
.fill{position:absolute;left:5%;top:46px;height:3px;width:90%;border-radius:3px;background:linear-gradient(90deg,#34d399,#38bdf8,#a78bfa);
  transform-origin:left;transform:scaleX(0);animation:fill 2.4s .2s cubic-bezier(.4,.1,.2,1) forwards;opacity:.45}
@keyframes fill{to{transform:scaleX(1)}}
.steps{position:relative;display:grid;grid-template-columns:repeat(8,1fr);gap:6px}
.s{text-align:center;opacity:0;animation:fadeUp .6s cubic-bezier(.2,.7,.2,1) forwards}
.ic{width:56px;height:56px;margin:0 auto;border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:1.45rem;
  background:#0f1626;border:1px solid rgba(52,211,153,.35);box-shadow:0 0 0 4px #070b14;transition:transform .25s}
.s:hover .ic{transform:translateY(-4px) scale(1.06);border-color:#38bdf8}
.s .ic{animation:beat 8s infinite}
@keyframes beat{0%,8%,100%{box-shadow:0 0 0 4px #070b14}4%{box-shadow:0 0 0 4px #070b14,0 0 22px 2px rgba(52,211,153,.6)}}
.n{font-weight:700;margin-top:9px;font-size:.92rem}
.d{color:#94a3b8;font-size:.72rem;margin-top:2px;line-height:1.3}
.num{font-family:'JetBrains Mono',monospace;color:#34d399;font-size:.66rem;letter-spacing:.1em}
"""
    steps = "".join(
        f'<div class="s" style="animation-delay:{.15 + i * .2:.2f}s"><div class="ic" style="animation-delay:{i:.0f}s">{ic}</div>'
        f'<div class="num">STAGE {i + 1:02d}</div><div class="n">{n}</div><div class="d">{d}</div></div>'
        for i, (ic, n, d) in enumerate(STAGES))
    return _doc(css, f'<div class="wrap"><div class="track"></div><div class="fill"></div><div class="steps">{steps}</div></div>')


# --------------------------------------------------------------------------- architectures
def architecture(kind: str, n_in: int, n_out: int, n_params: int | None) -> str:
    vae = kind == "vae"
    rnn = "LSTM" if kind == "lstm_ae" else "GRU"
    rnd = random.Random(5)
    rows = ["#60a5fa"] * 4 + ["#f472b6"] * 2 + ["#fbbf24"] * 2

    def grid(x0: int, cls: str) -> str:
        return "".join(
            f'<rect class="{cls}" x="{x0 + c * 12}" y="{100 + r * 12}" width="9.5" height="9.5" rx="2" fill="{col}" '
            f'style="animation-delay:{rnd.random() * 2.6:.2f}s"/>'
            for c in range(10) for r, col in enumerate(rows))

    def cells(x0: int, cls: str, label: str) -> str:
        out = []
        for i in range(4):
            x = x0 + i * 56
            out.append(f'<rect class="{cls}" x="{x}" y="113" width="44" height="70" rx="11" style="animation-delay:{i * .28:.2f}s"/>'
                       f'<text x="{x + 22}" y="152" text-anchor="middle" class="cl">{label}</text>')
            if i < 3:
                out.append(f'<path d="M{x + 44} 148 L{x + 56} 148" class="arr"/>')
        return "".join(out)

    if vae:
        bottleneck = """
<rect class="lat" x="452" y="98" width="74" height="38" rx="9"/><text x="489" y="122" text-anchor="middle" class="cl">μ ∈ ℝ¹⁶</text>
<rect class="lat" x="452" y="160" width="74" height="38" rx="9" style="animation-delay:.6s"/><text x="489" y="184" text-anchor="middle" class="cl">log σ²</text>
<path d="M526 117 C 545 117, 545 140, 556 146" class="arr"/><path d="M526 179 C 545 179, 545 156, 556 150" class="arr"/>
<g class="orbit"><circle cx="580" cy="148" r="30" class="ring"/></g>
<circle cx="580" cy="148" r="20" class="z"/><text x="580" y="153" text-anchor="middle" class="zt">z</text>
<text x="580" y="98" text-anchor="middle" class="lbl">z = μ + σ·ε,  ε ~ 𝒩(0, I)</text>
<text x="489" y="222" text-anchor="middle" class="lbl">KL(q(z|x) ‖ 𝒩(0,I))</text>"""
        recon_lbl, score = "μ̂ and σ̂² per feature", ["−log p", "MC × 10"]
        loss = "Loss = masked Gaussian NLL + β·KL  (β = 1, 5-epoch KL warm-up)  ·  Score = Monte-Carlo NLL on the last day"
    else:
        bottleneck = """
<path d="M448 104 L 530 128 L 530 168 L 448 192 Z" class="lat"/>
<text x="489" y="153" text-anchor="middle" class="cl">z ∈ ℝ¹⁶</text>
<text x="489" y="222" text-anchor="middle" class="lbl">linear bottleneck</text>
<path d="M530 148 L 600 148" class="arr"/>
<text x="566" y="138" text-anchor="middle" class="lbl">repeat ×10</text>"""
        recon_lbl, score = "reconstruction x̂", ["‖x−x̂‖²", "last day"]
        loss = "Loss = masked MSE (missing settlement masked out)  ·  Score = squared error on the window's last day"

    css = """
svg{width:100%;height:auto;display:block}
text{fill:#cbd5e1;font-family:Inter,sans-serif;font-size:13px}
.cl{fill:#e2e8f0;font-weight:700;font-size:12.5px}
.lbl{fill:#94a3b8;font-size:12px}
.ttl{fill:#e2e8f0;font-weight:800;font-size:13.5px;letter-spacing:.02em}
.mono{font-family:'JetBrains Mono',monospace;fill:#94a3b8;font-size:12px}
.tw{animation:tw 2.8s ease-in-out infinite}
@keyframes tw{0%,100%{opacity:.35}50%{opacity:1}}
.tw2{animation:tw 2.8s ease-in-out infinite;opacity:.6}
.enc{fill:rgba(56,189,248,.08);stroke:#38bdf8;stroke-width:1.6;animation:ge 2.2s ease-in-out infinite}
.dec{fill:rgba(167,139,250,.08);stroke:#a78bfa;stroke-width:1.6;animation:gd 2.2s ease-in-out infinite}
@keyframes ge{0%,100%{fill:rgba(56,189,248,.06)}35%{fill:rgba(56,189,248,.42)}}
@keyframes gd{0%,100%{fill:rgba(167,139,250,.06)}35%{fill:rgba(167,139,250,.42)}}
.lat{fill:rgba(52,211,153,.12);stroke:#34d399;stroke-width:1.8;transform-box:fill-box;transform-origin:center;animation:br 2.4s ease-in-out infinite}
@keyframes br{0%,100%{transform:scale(1);fill:rgba(52,211,153,.10)}50%{transform:scale(1.07);fill:rgba(52,211,153,.32)}}
.arr{stroke:#475569;stroke-width:1.6;fill:none}
.flow{stroke:rgba(148,163,184,.25);stroke-width:2;stroke-dasharray:5 9;fill:none;animation:dash 1s linear infinite}
.loop{stroke:rgba(248,113,113,.55);stroke-width:1.6;stroke-dasharray:6 8;fill:none;animation:dash 1.4s linear infinite}
@keyframes dash{to{stroke-dashoffset:-28}}
.z{fill:#0f1626;stroke:#34d399;stroke-width:2}
.zt{fill:#34d399;font-weight:800;font-size:16px;font-style:italic}
.ring{fill:none;stroke:#fbbf24;stroke-width:1.6;stroke-dasharray:4 7}
.orbit{transform-box:view-box;transform-origin:580px 148px;animation:spin 5s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.gauge{fill:none;stroke:#f87171;stroke-width:5;stroke-linecap:round;stroke-dasharray:180;stroke-dashoffset:180;
  animation:gauge 3s ease-in-out infinite}
@keyframes gauge{0%{stroke-dashoffset:180}55%,75%{stroke-dashoffset:40}100%{stroke-dashoffset:180}}
.chip{fill:rgba(15,22,38,.9);stroke:rgba(148,163,184,.2)}
"""
    dots = "".join(
        f'<circle r="4.5" fill="{c}"><animateMotion dur="3.6s" repeatCount="indefinite" begin="-{i * .9:.1f}s">'
        f'<mpath href="#fp"/></animateMotion></circle>'
        for i, c in enumerate(["#34d399", "#38bdf8", "#fbbf24", "#f472b6"]))
    p = f"{n_params:,} parameters" if n_params else ""
    body = f"""
<svg viewBox="0 0 1120 300" xmlns="http://www.w3.org/2000/svg">
 <path id="fp" d="M150 148 L 1040 148" class="flow"/>
 <path d="M960 92 C 960 22, 90 22, 90 92" class="loop"/>
 <rect x="420" y="10" width="280" height="24" rx="12" class="chip"/>
 <text x="560" y="27" text-anchor="middle" class="mono">compare x and x̂ → anomaly score</text>
 {dots}
 <text x="90" y="86" text-anchor="middle" class="ttl">Input window</text>
 {grid(30, "tw")}
 <text x="90" y="216" text-anchor="middle" class="lbl">10 days × {n_in} inputs</text>
 <text x="90" y="232" text-anchor="middle" class="lbl">(features + missing flags)</text>
 <text x="311" y="98" text-anchor="middle" class="ttl">Encoder · {rnn}(64)</text>
 {cells(200, "enc", rnn)}
 <text x="311" y="206" text-anchor="middle" class="lbl">reads the window day by day</text>
 <text x="489" y="80" text-anchor="middle" class="ttl">{"Probabilistic latent" if vae else "Bottleneck"}</text>
 {bottleneck}
 <text x="751" y="98" text-anchor="middle" class="ttl">Decoder · {rnn if not vae else "GRU"}(64)</text>
 {cells(640, "dec", rnn if not vae else "GRU")}
 <text x="751" y="206" text-anchor="middle" class="lbl">rebuilds all 10 days</text>
 <text x="960" y="86" text-anchor="middle" class="ttl">Output</text>
 {grid(900, "tw2")}
 <text x="960" y="216" text-anchor="middle" class="lbl">{recon_lbl}</text>
 <text x="960" y="232" text-anchor="middle" class="lbl">{n_out} features</text>
 <circle cx="1075" cy="148" r="30" fill="#0f1626" stroke="rgba(248,113,113,.25)" stroke-width="5"/>
 <circle cx="1075" cy="148" r="30" class="gauge" transform="rotate(-90 1075 148)"/>
 <text x="1075" y="146" text-anchor="middle" style="fill:#fca5a5;font-weight:800;font-size:11px">{score[0]}</text>
 <text x="1075" y="160" text-anchor="middle" class="lbl" style="font-size:10px">{score[1]}</text>
 <rect x="20" y="254" width="1080" height="34" rx="10" class="chip"/>
 <text x="560" y="276" text-anchor="middle" class="mono">{loss}</text>
 <text x="1100" y="246" text-anchor="end" class="lbl">{p}</text>
</svg>"""
    return _doc(css, body)
