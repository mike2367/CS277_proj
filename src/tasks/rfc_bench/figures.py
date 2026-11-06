"""Generate member-3 presentation figures from published RFC-BENCH tables.

Stdlib only: the local matplotlib install is broken. Numbers are copied from
ACL 2026 camera-ready body tables (Jiang et al., arXiv:2601.04160v3 / ACL
Anthology 2026.acl-long.492). Surface LR bars are reconstructed from the
published Figure 6 SVG geometry, not estimated.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths  # noqa: E402

OUT = paths.RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito / Wong palette (no black as a main series color)
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#666666"
BAND = "#F2F2F2"
INK = "#222222"


def svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_svg(name: str, width: int, height: int, body: str) -> Path:
    path = OUT / name
    path.write_text(
        f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
{body}
</svg>
''',
        encoding="utf-8",
    )
    return path


def slope_chart() -> Path:
    # Table 5 representative models. Left = Task 1 Acc, right = Task 2 Acc.
    series = [
        ("DeepSeek-reasoner", 0.536, 0.936, PURPLE),
        ("Qwen2.5-72B", 0.528, 0.921, GREEN),
        ("GPT-4.1", 0.527, 0.969, ORANGE),
        ("LLaMA 3.1-70B", 0.485, 0.879, BLUE),
        ("GPT-5 Mini", 0.452, 0.977, VERM),
    ]
    w, h = 1100, 540
    left_x, right_x = 320, 760
    top, bottom = 86, 455
    ymin, ymax = 0.40, 1.00
    label_gap = 20

    def y_of(v: float) -> float:
        return bottom - (v - ymin) / (ymax - ymin) * (bottom - top)

    def stacked_ys(values: list[float], descending: bool) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i], reverse=descending)
        placed = [0.0] * len(values)
        last = None
        for i in order:
            y = y_of(values[i])
            if last is None:
                placed[i] = y
            elif descending:
                placed[i] = max(y, last + label_gap)
            else:
                placed[i] = min(y, last - label_gap)
            last = placed[i]
        return placed

    left_lab_y = stacked_ys([s[1] for s in series], descending=True)
    right_lab_y = stacked_ys([s[2] for s in series], descending=False)

    parts = [
        f'<text x="{w/2}" y="28" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="18" font-weight="700" fill="{INK}">Task 1 → Task 2 Accuracy (representative models)</text>',
        f'<text x="{w/2}" y="50" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{GRAY}">Task 1: single paragraph, binary decision. Task 2: original plus perturbed paragraph, four-way decision. Source: Table 5.</text>',
        f'<rect x="{left_x}" y="{y_of(0.55)}" width="{right_x-left_x}" height="{y_of(0.45)-y_of(0.55)}" fill="{BAND}" opacity="0.85"/>',
        f'<text x="{(left_x+right_x)/2}" y="{y_of(0.50)+4}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">~50% chance band (Task 1)</text>',
        f'<line x1="{left_x}" y1="{top}" x2="{left_x}" y2="{bottom}" stroke="{INK}" stroke-width="1"/>',
        f'<line x1="{right_x}" y1="{top}" x2="{right_x}" y2="{bottom}" stroke="{INK}" stroke-width="1"/>',
        f'<line x1="{left_x}" y1="{bottom}" x2="{right_x}" y2="{bottom}" stroke="{INK}" stroke-width="1"/>',
        f'<text x="{left_x}" y="{bottom+28}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="{BLUE}">Task 1  Reference-free Detection</text>',
        f'<text x="{right_x}" y="{bottom+28}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="{ORANGE}">Task 2  Comparative Diagnosis</text>',
        f'<text x="18" y="{(top+bottom)/2}" text-anchor="middle" transform="rotate(-90,18,{(top+bottom)/2})" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="{INK}">Accuracy (valid predictions only)</text>',
    ]
    for tick in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        y = y_of(tick)
        parts.append(
            f'<line x1="{left_x-6}" y1="{y}" x2="{left_x}" y2="{y}" stroke="{INK}" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{right_x}" y1="{y}" x2="{right_x+6}" y2="{y}" stroke="{INK}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left_x-10}" y="{y+4}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{INK}">{tick:.2f}</text>'
        )
        parts.append(
            f'<line x1="{left_x}" y1="{y}" x2="{right_x}" y2="{y}" stroke="#DDDDDD" stroke-width="1"/>'
        )

    parts.append(
        f'<text x="{left_x}" y="{top-16}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{BLUE}">best zero-shot 53.6%</text>'
    )
    parts.append(
        f'<text x="1000" y="{top-16}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{ORANGE}">strongest 97.7%</text>'
    )

    for i, (name, t1, t2, color) in enumerate(series):
        y1, y2 = y_of(t1), y_of(t2)
        ly, ry = left_lab_y[i], right_lab_y[i]
        parts.append(
            f'<line x1="{left_x}" y1="{y1}" x2="{right_x}" y2="{y2}" stroke="{color}" stroke-width="2.4"/>'
        )
        parts.append(f'<circle cx="{left_x}" cy="{y1}" r="5.5" fill="{color}"/>')
        parts.append(f'<circle cx="{right_x}" cy="{y2}" r="5.5" fill="{color}"/>')
        parts.append(
            f'<line x1="292" y1="{ly}" x2="{left_x-6}" y2="{y1}" stroke="{color}" stroke-width="1" opacity="0.45"/>'
        )
        parts.append(
            f'<line x1="{right_x+6}" y1="{y2}" x2="{right_x+18}" y2="{ry}" stroke="{color}" stroke-width="1" opacity="0.45"/>'
        )
        parts.append(
            f'<text x="276" y="{ly+4}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{color}">{svg_escape(name)}  {t1:.3f}</text>'
        )
        parts.append(
            f'<text x="{right_x+22}" y="{ry+4}" text-anchor="start" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{color}">{t2:.3f}  {svg_escape(name)}</text>'
        )

    parts.append(
        f'<text x="{w/2}" y="{h-16}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">Metrics computed on valid outputs only. Invalid counts are reported separately in Table 5.</text>'
    )
    return write_svg("fig_page8_slope.svg", w, h, "\n".join(parts))


def flowchart() -> Path:
    w, h = 980, 650
    steps = [
        ("Yahoo Finance news", "1,404 articles · 223 stocks · 2025-04-25 to 2025-12-15", BLUE),
        ("Rule prefilter + GPT-4.1 category label", "Find candidates suited to one manipulation type", SKY),
        ("Category-specific rewrite", "Constrain the edit; reduce cross-category drift", GREEN),
        ("Automatic constraint checks", "Length ratio, numeric / polarity filters, regenerate failures", ORANGE),
        ("Expert A full review", "Fix factual drift, logic breaks, invalid rewrites", VERM),
        ("Expert B stratified audit", "Independent 10%/15% spot-check; ≥80% pass gate", PURPLE),
        ("Dual annotation + adjudication", "Boundary cases and subjective disagreement", BLUE),
        ("Final dataset", "1,826 pairs: 532 / 703 / 253 / 338", GREEN),
    ]
    box_w, box_h, x = 700, 48, 140
    y0 = 70
    gap = 18
    parts = [
        f'<text x="{w/2}" y="28" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="18" font-weight="700" fill="{INK}">Data generation and quality gates</text>',
        f'<text x="{w/2}" y="50" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{GRAY}">Each gate exists to block a specific failure mode. Source: §2.2, Table 2–4.</text>',
    ]
    for i, (title, note, color) in enumerate(steps):
        y = y0 + i * (box_h + gap)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="8" fill="white" stroke="{color}" stroke-width="2.2"/>'
        )
        parts.append(
            f'<circle cx="{x-28}" cy="{y+box_h/2}" r="14" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x-28}" y="{y+box_h/2+4}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" font-weight="700" fill="white">{i+1}</text>'
        )
        parts.append(
            f'<text x="{x+16}" y="{y+20}" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="{INK}">{svg_escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x+16}" y="{y+38}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{GRAY}">{svg_escape(note)}</text>'
        )
        if i < len(steps) - 1:
            y2 = y + box_h
            parts.append(
                f'<line x1="{x+box_w/2}" y1="{y2}" x2="{x+box_w/2}" y2="{y2+gap}" stroke="{INK}" stroke-width="1.4" marker-end="url(#arr)"/>'
            )
    parts.insert(
        0,
        '<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#222222"/></marker></defs>',
    )
    parts.append(
        f'<text x="40" y="{h-28}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{INK}">Quality cards: category correctness 98.8% · rewrite validity 93.7% · Sentiment audit pass 80.9% (hardest gate).</text>'
    )
    parts.append(
        f'<text x="40" y="{h-10}" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">Body Table 4 retained N = 1,826. Appendix K 1,845 is not used on the slides.</text>'
    )
    return write_svg("fig_page7_pipeline.svg", w, h, "\n".join(parts))


def fewshot_and_surface() -> Path:
    w, h = 1100, 470
    parts = [
        f'<text x="{w/2}" y="26" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="17" font-weight="700" fill="{INK}">Supplementary controls: few-shot, domain/human, Surface LR</text>',
        f'<text x="185" y="54" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="{INK}">A. Few-shot (Table 5 / 8)</text>',
        f'<text x="545" y="54" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="{INK}">B. Domain / human Task 1</text>',
        f'<text x="905" y="54" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="{INK}">C. Surface LR vs median LLM</text>',
    ]

    # Panel A
    few = [("0-shot", 0.527), ("2-shot", 0.584), ("8-shot", 0.582)]
    ax, ay, aw, ah = 40, 80, 290, 280
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="white" stroke="#CCCCCC"/>')
    parts.append(
        f'<line x1="{ax}" y1="{ay+ah-28}" x2="{ax+aw}" y2="{ay+ah-28}" stroke="{INK}" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{ax+28}" y1="{ay+10}" x2="{ax+28}" y2="{ay+ah-28}" stroke="{INK}" stroke-width="1"/>'
    )
    chance_y = ay + ah - 28 - (0.50 / 0.70) * (ah - 48)
    parts.append(
        f'<line x1="{ax+28}" y1="{chance_y}" x2="{ax+aw-10}" y2="{chance_y}" stroke="{GRAY}" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="{ax+aw-12}" y="{chance_y+11}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="10" fill="{GRAY}">0.50</text>'
    )
    bw = 48
    for i, (lab, v) in enumerate(few):
        x = ax + 52 + i * 72
        bh = (v / 0.70) * (ah - 48)
        y = ay + ah - 28 - bh
        color = SKY if i == 0 else BLUE
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="{color}"/>')
        parts.append(
            f'<text x="{x+bw/2}" y="{y-8}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{INK}">{v:.3f}</text>'
        )
        parts.append(
            f'<text x="{x+bw/2}" y="{ay+ah-10}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{INK}">{lab}</text>'
        )
    parts.append(
        f'<text x="185" y="{h-28}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">GPT-4.1. Gain exists, still near chance.</text>'
    )

    # Panel B: published paper has no Task-1 human / FMDLlama table
    bx, by, bw_p, bh_p = 370, 80, 350, 280
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw_p}" height="{bh_p}" fill="white" stroke="#CCCCCC"/>')
    cards = [
        ("FMDLlama Task 1 Acc", "N/A"),
        ("Finance professionals Task 1", "N/A"),
        ("Finance-engineering students", "N/A"),
        ("Expert Numerical Acc", "N/A"),
    ]
    for i, (lab, val) in enumerate(cards):
        y = by + 22 + i * 52
        parts.append(
            f'<rect x="{bx+16}" y="{y}" width="{bw_p-32}" height="44" rx="6" fill="#F7F7F7" stroke="#DDDDDD"/>'
        )
        parts.append(
            f'<text x="{bx+28}" y="{y+18}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{INK}">{svg_escape(lab)}</text>'
        )
        parts.append(
            f'<text x="{bx+28}" y="{y+36}" font-family="Arial, Helvetica, sans-serif" font-size="12" font-weight="700" fill="{VERM}">{val} — no body-table cell</text>'
        )
    parts.append(
        f'<text x="545" y="{h-28}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">ACL 2026 body: Table 7 is the model list, not a human eval.</text>'
    )

    # Panel C reconstructed from Figure 6 SVG
    surface = [
        ("Surf. Acc", 0.557, SKY),
        ("Surf. F1", 0.538, VERM),
        ("LLM Acc", 0.881, BLUE),
        ("LLM F1", 0.859, ORANGE),
    ]
    cx, cy, cw, ch = 760, 80, 300, 280
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="white" stroke="#CCCCCC"/>')
    parts.append(
        f'<line x1="{cx}" y1="{cy+ch-28}" x2="{cx+cw}" y2="{cy+ch-28}" stroke="{INK}" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{cx+24}" y1="{cy+10}" x2="{cx+24}" y2="{cy+ch-28}" stroke="{INK}" stroke-width="1"/>'
    )
    for i, (lab, v, color) in enumerate(surface):
        x = cx + 36 + i * 64
        bh = (v / 1.00) * (ch - 48)
        y = cy + ch - 28 - bh
        parts.append(f'<rect x="{x}" y="{y}" width="44" height="{bh}" fill="{color}"/>')
        parts.append(
            f'<text x="{x+22}" y="{y-8}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{INK}">{v:.3f}</text>'
        )
        parts.append(
            f'<text x="{x+22}" y="{cy+ch-10}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="10" fill="{INK}">{svg_escape(lab)}</text>'
        )
    parts.append(
        f'<text x="905" y="{h-12}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">Figure 6 SVG reconstruction, not a typed table cell. Task 2.</text>'
    )
    return write_svg("fig_page9_controls.svg", w, h, "\n".join(parts))


def invalid_backup() -> Path:
    rows = [
        ("LLaMA 3.1-8B", 1099, 886),
        ("LLaMA 3.1-70B", 827, 844),
        ("Qwen3-8B NT", 441, 53),
        ("Qwen3-8B T", 296, 45),
        ("Qwen3-14B NT", 422, 0),
        ("Qwen3-14B T", 1016, 13),
        ("Qwen3-32B NT", 653, 4),
        ("Qwen3-32B T", 489, 7),
        ("Qwen2.5-72B", 975, 14),
        ("GPT-4.1", 0, 2),
        ("GPT-5 Mini", 208, 0),
        ("GPT-5.2", 0, 0),
        ("DeepSeek-chat", 0, 0),
        ("DeepSeek-reasoner", 3, 0),
    ]
    w, h = 980, 560
    left, top, bottom = 210, 60, 510
    bar_h = 24
    gap = 8
    max_inv = 1100
    parts = [
        f'<text x="{w/2}" y="28" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="16" font-weight="700" fill="{INK}">Invalid output counts (Table 5). Accuracy is computed only on valid predictions.</text>',
        f'<text x="{left+20}" y="48" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{BLUE}">Task 1 Inv.</text>',
        f'<text x="{left+140}" y="48" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="{ORANGE}">Task 2 Inv.</text>',
    ]
    for i, (name, t1, t2) in enumerate(rows):
        y = top + 10 + i * (bar_h + gap)
        parts.append(
            f'<text x="{left-8}" y="{y+16}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{INK}">{svg_escape(name)}</text>'
        )
        w1 = t1 / max_inv * 320
        w2 = t2 / max_inv * 320
        parts.append(f'<rect x="{left}" y="{y}" width="{w1}" height="11" fill="{BLUE}"/>')
        parts.append(f'<rect x="{left}" y="{y+13}" width="{w2}" height="11" fill="{ORANGE}"/>')
        parts.append(
            f'<text x="{left+w1+6}" y="{y+10}" font-family="Arial, Helvetica, sans-serif" font-size="10" fill="{BLUE}">{t1}</text>'
        )
        parts.append(
            f'<text x="{left+w2+6}" y="{y+23}" font-family="Arial, Helvetica, sans-serif" font-size="10" fill="{ORANGE}">{t2}</text>'
        )
    parts.append(
        f'<text x="40" y="{h-16}" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="{GRAY}">High invalid counts mean a model is less usable even if its valid-only Accuracy looks comparable.</text>'
    )
    return write_svg("fig_backup_invalid.svg", w, h, "\n".join(parts))


def main() -> None:
    paths = [slope_chart(), flowchart(), fewshot_and_surface(), invalid_backup()]
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
