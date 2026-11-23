"""Event taxonomy table: family -> meaning, and code -> detail."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

ev = pd.read_parquet(os.path.join(ROOT, "data", "events.parquet"))
n_code = ev.groupby("event_code").size().to_dict()
n_fam = ev.groupby("event_type").size().to_dict()

# family -> (what it captures, [(code, detail), ...])
TAXONOMY = [
    ("Earnings", "Quarterly results against consensus",
     [("C1", "beat / tops estimates"), ("C2", "miss / falls short"),
      ("C3", "results, EPS, revenue")]),
    ("Guidance", "Forward outlook is revised up or down",
     [("C4", "raises outlook"), ("C5", "cuts outlook / profit warning"),
      ("C6", "outlook mentioned")]),
    ("M&A", "Ownership and control of businesses changes",
     [("M1", "acquire / takeover bid"), ("M2", "stake, spin-off, IPO"),
      ("M3", "merger, deal, buyout")]),
    ("Macro/Reg", "Policy, rates and the regulatory environment",
     [("R1", "Fed, rates, CPI, payrolls"), ("R2", "SEC, antitrust, tariff")]),
    ("Litigation", "Legal exposure and court outcomes",
     [("R3", "lawsuit, settlement, ruling")]),
    ("Analyst", "Sell-side opinion on the stock",
     [("K1", "upgrade"), ("K2", "downgrade"), ("K3", "price target")]),
    ("Financing", "Capital returned to or raised from shareholders",
     [("F1", "dividend, buyback"), ("F2", "offering, split")]),
    ("Management", "Who runs the company",
     [("G1", "CEO/CFO change, board")]),
    ("Operational", "The business running, or failing to",
     [("O1", "layoffs, plants, supply chain"), ("O2", "recall, outage, breach")]),
    ("Product", "What the company sells",
     [("P1", "launch, unveil, FDA approval")]),
]
PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
           "#a6761d", "#8c564b", "#4a6fa5", "#9c3d2e", "#5c8a2e"]
COL = {f: PALETTE[i % len(PALETTE)] for i, (f, _, _) in enumerate(TAXONOMY)}

X = dict(chip=0.012, fam=0.045, meaning=0.190, codes=0.440, n=0.988)
ROW, TOP = 0.0885, 0.955

fig = plt.figure(figsize=(13.2, 6.4), facecolor="#fcfcfe")
ax = fig.add_axes([0, 0, 1, 1], facecolor="#fcfcfe")
ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)

for x, lab in [(X["fam"], "family"), (X["meaning"], "what it captures"),
               (X["codes"], "codes and what each one matches"),
               (X["n"], "events")]:
    ax.text(x, TOP + 0.045, lab, fontsize=8.6, color="0.45", fontweight="bold",
            ha="left" if x != X["n"] else "right")
ax.plot([0.008, 0.992], [TOP + 0.028] * 2, color="0.82", lw=0.9)

for r, (fam, meaning, codes) in enumerate(TAXONOMY):
    y = TOP - r * ROW
    if r % 2 == 0:
        ax.add_patch(plt.Rectangle((0.008, y - ROW + 0.012), 0.984, ROW,
                                   fc="0.955", ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((X["chip"], y - 0.021), 0.019, 0.032,
                                boxstyle="round,pad=0.004,rounding_size=0.008",
                                fc=COL[fam], ec="none", zorder=2))
    ax.text(X["fam"], y, fam, fontsize=10.4, fontweight="bold", color="#1b1e24",
            va="center", ha="left")
    ax.text(X["meaning"], y, meaning, fontsize=9.2, color="#2e323a", va="center")
    parts = []
    for code, detail in codes:
        parts.append(code + "  ")
    # codes with per-code detail, one line, code in bold-ish
    xoff = X["codes"]
    for i, (code, detail) in enumerate(codes):
        ax.text(xoff, y, code, fontsize=9.6, fontweight="bold", color=COL[fam],
                va="center", ha="left")
        ax.text(xoff + 0.032, y, detail, fontsize=9.2, color="#2e323a", va="center")
        xoff += 0.030 + 0.0052 * len(detail) + 0.024
    tot = sum(n_code.get(c, 0) for c, _ in codes)
    ax.text(X["n"], y, f"{tot:,}", fontsize=9.4, color="0.25", va="center", ha="right")

y_bot = TOP - len(TAXONOMY) * ROW
ax.plot([0.008, 0.992], [y_bot + 0.030] * 2, color="0.82", lw=0.9)
ax.text(X["chip"], y_bot - 0.004,
        f"Z0  other / untyped  \u2014  {n_code.get('Z0', 0):,} events "
        f"({100 * n_code.get('Z0', 0) / len(ev):.0f}% of headlines), excluded from the graph",
        fontsize=8.8, color="0.45", va="center")
ax.text(0.992, y_bot - 0.004, f"{sum(n_fam.values()):,} events total",
        fontsize=8.8, color="0.45", va="center", ha="right")

fig.savefig(os.path.join(FIG, "fig_event_taxonomy.png"), dpi=170,
            facecolor=fig.get_facecolor(), bbox_inches="tight")
print("wrote fig_event_taxonomy.png")
