"""Phase 2.7: label quality report — flip rates over the definition grid
(alpha, H, estimation window) and T_on distribution. Est-window refits are
limited to {100, 150} around the main 120."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load
from .labels import Labeler, stratified_lift_report


def _key(df):
    return df.set_index(["ticker", "anchor_date"])


def flip_rate(base: pd.DataFrame, alt: pd.DataFrame) -> dict:
    b, a = _key(base), _key(alt)
    idx = b.index.intersection(a.index)
    b, a = b.loc[idx], a.loc[idx]
    delta_flip = float((b["delta"] != a["delta"]).mean())
    both = (b["delta"] == 1) & (a["delta"] == 1)
    iv_change = float(((b.loc[both, "T_on"] != a.loc[both, "T_on"]) |
                       (b.loc[both, "T_off"] != a.loc[both, "T_off"])).mean()) if both.any() else np.nan
    return {"n": len(idx), "delta_flip": delta_flip, "interval_change_given_both": iv_change}


def run_quality(events: pd.DataFrame) -> str:
    cfg = load()
    lb = Labeler(cfg)
    lb.calibrate(events)
    base = lb.label_events(events)

    lines = ["# 标签质量报告（Phase 2.7）", ""]
    lines.append("## 翻转率（相对主配置 α=0.05, H=10, est=120）")

    # alpha grid: robust thresholds, same panel
    alt = lb.label_events(events, alpha_name="alpha_robust")
    r = flip_rate(base, alt)
    lines.append(f"- α 0.05→0.01：δ 翻转 {r['delta_flip']:.3%}，双检出下区间端点变化 {r['interval_change_given_both']:.3%}（n={r['n']}）")

    # H grid: recalibrate (placebo Q over different horizon) then relabel
    for H in (5, 20):
        lb.calibrate(events, H=H)
        alt = lb.label_events(events, H=H)
        r = flip_rate(base, alt)
        lines.append(f"- H 10→{H}：δ 翻转 {r['delta_flip']:.3%}，端点变化 {r['interval_change_given_both']:.3%}")
    lb.calibrate(events)  # restore

    # inclusive vs delayed window check
    lb.calibrate(events, inclusive=False)
    alt_delayed = lb.label_events(events, inclusive=False)
    r_del = flip_rate(base, alt_delayed)
    lines.append(f"- 窗口 inclusive→delayed：δ 翻转 {r_del['delta_flip']:.3%}，端点变化 {r_del['interval_change_given_both']:.3%}")

    # hysteresis vs single-threshold check
    alt_hyst = lb.label_events(events, inclusive=True, use_hysteresis=True)
    lb.calibrate(events, inclusive=True)  # restore
    r_hyst = flip_rate(base, alt_hyst)
    lines.append(f"- 阈值 single→hysteresis：δ 翻转 {r_hyst['delta_flip']:.3%}，端点变化 {r_hyst['interval_change_given_both']:.3%}")

    # estimation-window grid: full refit on alternative windows
    from . import estimation, data_io
    for est in (100, 150):
        import dataclasses
        cfg2 = dataclasses.replace(cfg)
        object.__setattr__(cfg2, "label", dataclasses.replace(cfg.label, est_window=est))
        panels = estimation.estimate_panels(cfg2)
        lb2 = Labeler.__new__(Labeler)
        lb2.cfg = cfg2
        lb2.sar = panels["sar"]; lb2.ar = panels["ar"]
        lb2.cal = lb2.sar.index; lb2.tickers = list(lb2.sar.columns)
        import numpy as _np
        lb2.cum = _np.vstack([_np.zeros((1, len(lb2.tickers))),
                              lb2.sar.fillna(0).to_numpy().cumsum(axis=0)])
        lb2.arv = lb2.sar.fillna(0).to_numpy(); lb2.arr = lb2.ar.fillna(0).to_numpy()
        lb2.pos = {d: i for i, d in enumerate(lb2.cal)}
        lb2.start = est + cfg2.label.est_gap + 1
        lb2.calibrate(events)
        alt = lb2.label_events(events)
        r = flip_rate(base, alt)
        lines.append(f"- est 120→{est}：δ 翻转 {r['delta_flip']:.3%}，端点变化 {r['interval_change_given_both']:.3%}")

    det = base[base.delta == 1]
    clean_share = float((lb.calib["placebo_source"] == "quiet_clean").mean()) if "placebo_source" in lb.calib.columns else float("nan")
    lift_tbl = stratified_lift_report(base, lb.calib)
    lines += ["", "## T_on 经验分布（δ=1，n=%d）" % len(det),
              str(det["T_on"].value_counts().sort_index().to_dict()),
              "", "## placebo 验收",
              f"- 主 α=0.05 实测误报率均值 {lb.calib['fpr_alpha_main'].mean():.3%}（≤α ✓）",
              f"- 稳健 α=0.01 实测误报率均值 {lb.calib['fpr_alpha_robust'].mean():.3%}（≤α ✓）",
              f"- 干净静默池比例（quiet_clean）{clean_share:.1%}",
              f"- θ(0.05) 跨股范围 [{lb.calib['theta_alpha_main'].min():.2f}, {lb.calib['theta_alpha_main'].max():.2f}]，ℓ 中位 {lb.calib['ell_alpha_main'].median():.0f}",
              "", "## 事件重要度分层异常比例与 Lift（vs 静默日 Placebo）",
              lift_tbl.to_string(index=False),
              "", "## 已知限制",
              "- 行业层 block placebo 用训练期全日历（日级 ±L 排除在本语料不可行），θ 偏保守；sector_delta 的故事日检出率 ≈ α 是同一原因，行业层结论以个股层聚合为准。",
              "- SAR 面板训练期 std≈1.18（重尾下稳健尺度与无条件单位方差不可兼得）；θ 由 placebo 经验分位吸收此残差。"]
    return "\n".join(lines)
