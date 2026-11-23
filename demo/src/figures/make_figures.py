"""D3: demo figures. Reads labels/placebo stats, recomputes ZCAR for the
three case-study events via the label pipeline's own functions.
Outputs: figures/fig_case_study.png, fig_placebo.png, fig_types.png,
fig_intervals.png"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# reuse pipeline machinery without rerunning it
head = open(os.path.join(ROOT, "src", "labels", "label_pipeline.py"), encoding="utf-8").read()
exec(head.split("# ---------- placebo")[0])
stats = pd.read_csv(os.path.join(OUT, "placebo_stats.csv"))
labels = pd.read_parquet(os.path.join(OUT, "labels.parquet"))
theta_map = dict(zip(stats["ticker"], stats["theta"]))
pos = {d: i for i, d in enumerate(CAL)}

# ---------- fig 1: case studies ----------
CASES = [
    ("NVDA", "2018-11-14", "C3 Earnings — Q3 FY19 miss, stock crashed after results"),
    ("BA",   "2020-03-23", "F1 Financing — Boeing halts dividend & buyback (COVID)"),
    ("AMZN", "2020-03-12", "R2 Macro/Reg — White House meets tech firms on COVID"),
]
fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
for ax, (tk, day, note) in zip(axes, CASES):
    s = TICKERS.index(tk)
    t0 = pos[pd.Timestamp(day)]
    zcar, sar, ar = zcar_window(s, t0)
    th = theta_map[tk]
    row = labels[(labels.ticker == tk) & (labels.anchor_date == day)].iloc[0]
    days = np.arange(1, H + 1)
    color = "#2b8a3e" if row.R > 0 else "#c92a2a"
    ax.axhspan(-th, th, color="0.9", alpha=0.6, label=r"no-anomaly band ($\pm\theta$)")
    ax.axhline(th, ls="--", c="0.4", lw=0.8); ax.axhline(-th, ls="--", c="0.4", lw=0.8)
    ax.axhline(0, c="0.6", lw=0.5)
    ax.plot(days, zcar, "o-", color="black", lw=1.5, ms=4, label="ZCAR")
    ax.axvspan(row.T_on, row.T_off, color=color, alpha=0.25,
               label=f"detected interval [{int(row.T_on)},{int(row.T_off)}]")
    ax.annotate(f"v_peak={row.v_peak:.1f},  R={'+' if row.R>0 else '-'},  "
                f"ICAR={row.ICAR:+.1%}", xy=(row.T_off, np.sign(row.R)*th),
                xytext=(5.6, np.sign(row.R)*th*1.6), fontsize=9, color=color,
                arrowprops=dict(arrowstyle="->", color=color, lw=0.8))
    ax.set_title(f"{tk} anchored {day} · code {row.event_code} · {note}\n"
                 f"news: {str(row.title)[:90]}", fontsize=9, loc="left")
    ax.set_ylabel("ZCAR"); ax.legend(fontsize=8, loc="lower left")
    m = max(np.abs(zcar).max(), th) * 1.35
    ax.set_ylim(-m, m)
axes[-1].set_xlabel("trading days after anchor")
fig.suptitle("Placebo-calibrated anomaly intervals — case studies", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "fig_case_study.png"), dpi=150)
plt.close(fig)

# ---------- fig 2: placebo calibration ----------
RNG2 = np.random.default_rng(7)
Qs, names = [], []
for s, tk in enumerate(TICKERS):
    days = {pos[d] for t2, d in events[events.ticker == tk][["ticker", "anchor_date"]].drop_duplicates().itertuples(index=False)}
    blocked = set()
    for d in days:
        blocked.update(range(d - GAP, d + GAP + 1))
    valid = [i for i in range(EST + GAP + 1, T - H - 1) if i not in blocked]
    if len(valid) < 200:
        valid = list(range(EST + GAP + 1, T - H - 1))
    take = RNG2.choice(valid, size=min(1000, len(valid)), replace=False)
    Qs.append([np.max(np.abs(zcar_window(s, t0)[0])) for t0 in take])
    names.append(tk)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
bp = a1.boxplot(Qs, labels=names, showfliers=False, whis=(5, 95))
for i, tk in enumerate(names):
    a1.plot(i + 1, theta_map[tk], marker="D", color="#c92a2a", ms=5)
a1.plot([], [], marker="D", color="#c92a2a", ls="", label=r"$\theta(\alpha=0.05)$ per stock")
a1.set_title("Placebo sup|ZCAR| distribution (whiskers 5–95%)")
a1.set_ylabel("sup |ZCAR| over 10 days"); a1.legend(fontsize=9)
a2.bar(names, stats["placebo_fpr"], color="#1864ab")
a2.axhline(0.05, ls="--", c="#c92a2a", label=r"target $\alpha=0.05$")
a2.set_title("Empirical placebo false-positive rate"); a2.legend(fontsize=9)
for i, v in enumerate(stats["placebo_fpr"]):
    a2.text(i, v + 0.001, f"{v:.1%}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_placebo.png"), dpi=150)
plt.close(fig)

# ---------- fig 3: event-type profiles ----------
g = labels.groupby("event_code").agg(n=("delta", "size"), P_detect=("delta", "mean")).reset_index()
det = labels[labels.delta == 1].groupby("event_code").agg(
    n_det=("delta", "size"), P_pos=("R", lambda r: (r > 0).mean())).reset_index()
g = g.merge(det, on="event_code", how="left").sort_values("P_detect", ascending=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
a1.bar(g["event_code"], g["P_detect"], color="#1864ab")
a1.set_title("P(significant interval) by event code")
a1.set_ylabel("detection rate")
for i, (c, v, n) in enumerate(zip(g["event_code"], g["P_detect"], g["n_det"])):
    if not np.isnan(n):
        a1.text(i, v + 0.001, f"n={int(n)}", ha="center", fontsize=7, rotation=90)
gg = g[g["n_det"] >= 8].copy()
colors = ["#2b8a3e" if p >= 0.5 else "#c92a2a" for p in gg["P_pos"]]
a2.bar(gg["event_code"], gg["P_pos"], color=colors)
a2.axhline(0.5, c="0.4", ls="--", lw=0.8)
a2.set_title("P(positive interval) for codes with ≥8 detections")
a2.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_types.png"), dpi=150)
plt.close(fig)

# ---------- fig 4: detected interval distribution ----------
d = labels[labels.delta == 1].copy()
d["length"] = d.T_off - d.T_on + 1
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
a1.hist(d["T_on"], bins=np.arange(0.5, 11.5), color="#1864ab", rwidth=0.85)
a1.set_title(f"Interval start T_on (n={len(d)})"); a1.set_xlabel("trading days after anchor")
a2.hist([d[d.R > 0]["length"], d[d.R < 0]["length"]], bins=np.arange(0.5, 11.5),
        label=["positive", "negative"], color=["#2b8a3e", "#c92a2a"], rwidth=0.85, stacked=True)
a2.set_title("Interval length"); a2.set_xlabel("days"); a2.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_intervals.png"), dpi=150)
plt.close(fig)

print("figures written:", sorted(os.listdir(FIG)))
