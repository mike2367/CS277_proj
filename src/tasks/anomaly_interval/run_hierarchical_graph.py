"""Stage 3 Extension: Hierarchical Dependency Graph (Market Virtual Node + Residual Lag-Aligned Peer Graph).

Decomposes cross-stock propagation into two orthogonal channels:
  1. Systematic market breadth (Global virtual node): `G_global`
  2. Idiosyncratic peer-specific lag-aligned spillover: `G_peer_excess = G_ours - G_global`

Compares `Hierarchical (Market + Lag-Aligned Peer)` against exact matched controls:
  - `Local (Price + 8K)`
  - `Sparse Lag-Aligned Peer Only`
  - `Global Pooling Only (Market Node)`
  - `Hierarchical Control: Market + Static Peer (no T)`
  - `Hierarchical Control: Market + Rewired Peer`
across HGB, RF, and PyTorch Residual Hurdle MLP on Full OOS, Material 8-K,
No-Own-Event Spillover, Affected Set, Cold-Stock Transfer, plus Counterfactual Edge-Masking Case Studies.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cs277")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.paths import REPO
from src.tasks.anomaly_interval.labels.evaluation import (
    affected_set_metrics,
    block_bootstrap_diff,
)
from src.tasks.anomaly_interval.run_stage1_validation import (
    DATA_DIR,
    build_huber_panels,
    load_sec_8k_events,
)
from src.tasks.anomaly_interval.run_stage23_benchmark import (
    FIG_DIR,
    build_daily_panel,
    evaluate_arm,
    fit_predict_4head,
    flatten_split,
    to_md,
)

REPORT_MD = REPO / "docs" / "stage3_hierarchical_graph_report.md"
OUT_FIG = FIG_DIR / "fig_stage3_hierarchical_graph.png"


def plot_hierarchical_summary(
    cohort_table: dict[str, dict[str, float]],
    case_studies: list[dict],
    out_png: Path,
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=220, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Grouped AP across 4 cohorts
    cohorts = list(cohort_table.keys())
    arms = [
        ("Local (Price+8K)", "#6c757d"),
        ("Sparse Lag-Peer", "#4c78a8"),
        ("Global Market Node", "#72b7b2"),
        ("Hier: Mkt+Rewired", "#b279a2"),
        ("Ours: Hier Mkt+LagPeer", "#e45756"),
    ]
    x = np.arange(len(cohorts))
    w = 0.155
    for i, (arm_label, color) in enumerate(arms):
        vals = [cohort_table[c][arm_label] for c in cohorts]
        offset = (i - (len(arms) - 1) / 2) * w
        bars = axes[0].bar(x + offset, vals, width=w, label=arm_label, color=color, alpha=0.92)
        if arm_label in ("Global Market Node", "Ours: Hier Mkt+LagPeer"):
            for b in bars:
                h = b.get_height()
                axes[0].text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cohorts, fontsize=8.5)
    axes[0].set_ylabel("Average Precision (AP ↑, OOS 2022–2023)")
    axes[0].set_ylim(0, max(max(v.values()) for v in cohort_table.values()) * 1.18)
    axes[0].set_title("A. Hierarchical Graph vs Matched Controls Across 4 OOS Cohorts")
    axes[0].legend(fontsize=7.6, loc="upper right", ncol=1)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Counterfactual Edge-Masking Case Studies (Spillover positive anomalies)
    ax = axes[1]
    if case_studies:
        labels = [
            f"{c['ticker']} ({c['date']})\n← {c['top_peer']} (τ={c['lag']}d)\nobs [{c['T_on']},{c['T_off']}]"
            for c in case_studies
        ]
        p_full = [100 * c["p_full"] for c in case_studies]
        p_mask = [100 * c["p_masked"] for c in case_studies]
        y = np.arange(len(labels))
        h_bar = 0.34
        ax.barh(y - h_bar / 2, p_full, height=h_bar, label="With Lag-Aligned Peer Edges", color="#e45756", alpha=0.92)
        ax.barh(y + h_bar / 2, p_mask, height=h_bar, label="Counterfactual (Peer Edges Masked)", color="#8da0cb", alpha=0.92)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlabel("Predicted Anomaly Probability (%)")
        ax.set_xlim(0, max(p_full + p_mask) * 1.28)
        ax.set_title("B. Counterfactual Edge Masking on OOS Spillover Anomalies")
        ax.legend(fontsize=7.6, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
        for i, (pf, pm) in enumerate(zip(p_full, p_mask)):
            delta = pf - pm
            ax.text(pf + max(p_full) * 0.02, i - h_bar / 2, f"{pf:.1f}% ({delta:+.1f}pp)", va="center", fontsize=7.3, color="#b2182b", fontweight="bold")
            ax.text(pm + max(p_full) * 0.02, i + h_bar / 2, f"{pm:.1f}%", va="center", fontsize=7.3, color="#333")
    else:
        ax.text(0.5, 0.5, "No qualifying spillover cases", ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    sar, ar, ret = build_huber_panels(DATA_DIR / "sp500_prices_2015_2023.csv")
    sec_ev = load_sec_8k_events(DATA_DIR / "sec_8k_filings.csv", sar.index, list(sar.columns), train_end="2020-12-31")
    panel = build_daily_panel(
        sar, ar, ret,
        DATA_DIR / "sp500_prices_2015_2023.csv",
        sec_ev,
        DATA_DIR / "sp500_news_290k_articles.csv",
        train_end="2020-12-31",
    )

    # Orthogonalize peer-specific lag-aligned signals relative to global market breadth
    panel["G_excess_ours"] = (panel["G_ours"] - panel["G_global"]).astype(np.float32)
    panel["G_excess_static"] = (panel["G_static"] - panel["G_global"]).astype(np.float32)
    panel["G_excess_rewired"] = (panel["G_rewired"] - panel["G_global"]).astype(np.float32)

    df_tr, tt_tr, ss_tr = flatten_split(panel, "2016-01-01", "2020-12-31")
    df_va, tt_va, ss_va = flatten_split(panel, "2021-01-01", "2021-12-31")
    df_te, tt_te, ss_te = flatten_split(panel, "2022-01-01", "2023-12-31")

    def get_X(tt, ss, blocks: list[str]):
        return np.concatenate([panel[b][tt, ss] for b in blocks], axis=1).astype(np.float32)

    arms = [
        ("Local (Price+8K) [HGB]", ["X_price", "X_8k"], "hgb"),
        ("Sparse Lag-Peer [HGB]", ["X_price", "X_8k", "G_ours"], "hgb"),
        ("Global Market Node [HGB]", ["X_price", "X_8k", "G_global"], "hgb"),
        ("Hier: Mkt+StaticPeer [HGB]", ["X_price", "X_8k", "G_global", "G_excess_static"], "hgb"),
        ("Hier: Mkt+RewiredPeer [HGB]", ["X_price", "X_8k", "G_global", "G_excess_rewired"], "hgb"),
        ("Ours: Hier Mkt+LagPeer [HGB]", ["X_price", "X_8k", "G_global", "G_excess_ours"], "hgb"),
        ("Global Market Node [RF]", ["X_price", "X_8k", "G_global"], "rf"),
        ("Hier: Mkt+RewiredPeer [RF]", ["X_price", "X_8k", "G_global", "G_excess_rewired"], "rf"),
        ("Ours: Hier Mkt+LagPeer [RF]", ["X_price", "X_8k", "G_global", "G_excess_ours"], "rf"),
        ("Global Market Node [MLP]", ["X_price", "X_8k", "G_global"], "torch_mlp"),
        ("Ours: Hier Mkt+LagPeer [MLP]", ["X_price", "X_8k", "G_global", "G_excess_ours"], "torch_mlp"),
    ]

    full_res = []
    cache = {}
    for name, blocks, mtype in arms:
        Xtr = get_X(tt_tr, ss_tr, blocks)
        Xva = get_X(tt_va, ss_va, blocks)
        Xte = get_X(tt_te, ss_te, blocks)
        (pva, predva), (pte, predte) = fit_predict_4head(Xtr, df_tr, Xva, df_va, Xte, df_te, model_type=mtype)
        m = evaluate_arm(df_va, pva, predva, df_te, pte, predte)
        m["arm"] = name
        full_res.append(m)
        cache[name] = (pva, predva, pte, predte, blocks)
        print(f"  [{name:32s}] AP={m['ap']:.4f} AUROC={m['auroc']:.4f} Brier={m['brier']:.5f} "
              f"RangeF1={m['range_f1']:.4f} DirF1={m['dir_macro_f1']:.4f} DirAUC={m['dir_cond_auroc']:.4f}")

    # Slice breakdowns for HGB family
    hgb_names = [a[0] for a in arms if a[2] == "hgb"]
    mat_va = df_va["has_own_8k_mat"].to_numpy()
    mat_te = df_te["has_own_8k_mat"].to_numpy()
    sp_va = (~df_va["has_own_8k_3d"].to_numpy()) & df_va["nbr_8k_active"].to_numpy()
    sp_te = (~df_te["has_own_8k_3d"].to_numpy()) & df_te["nbr_8k_active"].to_numpy()

    mat_res, spill_res = [], []
    for name in hgb_names:
        pva, predva, pte, predte, _ = cache[name]
        mm = evaluate_arm(
            df_va.loc[mat_va], pva[mat_va], {k: (v[mat_va] if k != "support" else v) for k, v in predva.items()},
            df_te.loc[mat_te], pte[mat_te], {k: (v[mat_te] if k != "support" else v) for k, v in predte.items()},
        )
        mm["arm"] = name
        mat_res.append(mm)
        ms = evaluate_arm(
            df_va.loc[sp_va], pva[sp_va], {k: (v[sp_va] if k != "support" else v) for k, v in predva.items()},
            df_te.loc[sp_te], pte[sp_te], {k: (v[sp_te] if k != "support" else v) for k, v in predte.items()},
        )
        ms["arm"] = name
        spill_res.append(ms)

    # Cold-stock 15-ticker transfer
    N = len(panel["tickers"])
    rng_cold = np.random.default_rng(277)
    cold_idx = np.zeros(N, dtype=bool)
    cold_idx[rng_cold.choice(N, size=15, replace=False)] = True
    seen_idx = ~cold_idx
    df_tr_c, tt_tr_c, ss_tr_c = flatten_split(panel, "2016-01-01", "2020-12-31", ticker_mask=seen_idx)
    df_va_c, tt_va_c, ss_va_c = flatten_split(panel, "2021-01-01", "2021-12-31", ticker_mask=seen_idx)
    df_te_c, tt_te_c, ss_te_c = flatten_split(panel, "2022-01-01", "2023-12-31", ticker_mask=cold_idx)
    cold_res = []
    for name, blocks, mtype in arms[:6]:
        (pva_c, predva_c), (pte_c, predte_c) = fit_predict_4head(
            get_X(tt_tr_c, ss_tr_c, blocks), df_tr_c,
            get_X(tt_va_c, ss_va_c, blocks), df_va_c,
            get_X(tt_te_c, ss_te_c, blocks), df_te_c,
            model_type=mtype,
        )
        mc = evaluate_arm(df_va_c, pva_c, predva_c, df_te_c, pte_c, predte_c)
        mc["arm"] = name
        cold_res.append(mc)

    # Affected-set evaluation
    set_res = []
    for name in hgb_names:
        pva, _, pte, _, _ = cache[name]
        df_va_tmp = df_va[["date", "ticker", "delta"]].copy(); df_va_tmp["p"] = pva
        best_th, best_mf1 = 0.15, -1.0
        for q in np.linspace(0.88, 0.98, 21):
            th = float(np.quantile(pva, q))
            tr_s, pr_s = [], []
            for _, g in df_va_tmp.groupby("date"):
                ts = set(g.loc[g["delta"] == 1, "ticker"])
                if len(ts) < 2:
                    continue
                tr_s.append(ts); pr_s.append(set(g.loc[g["p"] >= th, "ticker"]))
            mf1 = affected_set_metrics(tr_s, pr_s)["set_micro_f1"]
            if mf1 > best_mf1:
                best_mf1, best_th = mf1, th
        df_te_tmp = df_te[["date", "ticker", "delta"]].copy(); df_te_tmp["p"] = pte
        tr_sets, pr_sets = [], []
        for _, g in df_te_tmp.groupby("date"):
            ts = set(g.loc[g["delta"] == 1, "ticker"])
            if len(ts) < 2:
                continue
            tr_sets.append(ts); pr_sets.append(set(g.loc[g["p"] >= best_th, "ticker"]))
        sm = affected_set_metrics(tr_sets, pr_sets); sm["arm"] = name
        set_res.append(sm)

    # 20-day Block Bootstrap (Hierarchical Ours vs Local / Sparse / Global / Hier-Rewired)
    boot_rows = []
    dates_te = df_te["date"].to_numpy()
    y_te = df_te["delta"].to_numpy(int)
    p_hier = cache["Ours: Hier Mkt+LagPeer [HGB]"][2]
    for scope, mask in [("Full OOS", np.ones(len(df_te), dtype=bool)), ("No-Own-Event Spillover", sp_te)]:
        for base in ("Local (Price+8K) [HGB]", "Sparse Lag-Peer [HGB]", "Global Market Node [HGB]", "Hier: Mkt+RewiredPeer [HGB]"):
            p_b = cache[base][2]
            for met in ("ap", "auroc", "brier"):
                b = block_bootstrap_diff(dates_te[mask], y_te[mask], p_hier[mask], p_b[mask], metric=met, block_days=20, n_boot=300)
                boot_rows.append({"cohort": scope, "comparison": f"Hier-Ours vs {base}", "metric": met, **b})

    # Counterfactual Edge-Masking Case Studies on OOS Spillover true positives
    # Fit dedicated HGB occurrence classifier on Hier features so we can evaluate X_te vs X_te_masked (zero out G_excess_ours)
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xtr_h = get_X(tt_tr, ss_tr, ["X_price", "X_8k", "G_global", "G_excess_ours"])
    Xte_h = get_X(tt_te, ss_te, ["X_price", "X_8k", "G_global", "G_excess_ours"])
    Xte_masked = Xte_h.copy()
    Xte_masked[:, -10:] = 0.0  # mask idiosyncratic lag-aligned peer channel (keep price, 8-K, and global market node intact!)
    clf_h = HistGradientBoostingClassifier(max_iter=150, max_depth=4, min_samples_leaf=80, learning_rate=0.05, l2_regularization=2.0, random_state=277)
    clf_h.fit(Xtr_h, df_tr["delta"].to_numpy(int))
    p_full_cf = clf_h.predict_proba(Xte_h)[:, 1]
    p_mask_cf = clf_h.predict_proba(Xte_masked)[:, 1]

    # Pick top 5 distinct-ticker OOS spillover true positives where peer edges gave largest positive lift
    A_g, T_g = panel["A_graph"], panel["T_graph"]
    tickers = panel["tickers"]
    ev8k_m = panel["ev_8k_mat"]
    cand_idx = np.flatnonzero(sp_te & (df_te["delta"].to_numpy() == 1))
    deltas_cf = p_full_cf[cand_idx] - p_mask_cf[cand_idx]
    order_cf = cand_idx[np.argsort(-deltas_cf)]
    cases = []
    seen_tk = set()
    for idx in order_cf:
        row = df_te.iloc[idx]
        tk = row["ticker"]
        if tk in seen_tk:
            continue
        t_i, s_i = int(row["t_idx"]), int(row["s_idx"])
        # Find active source peer u with highest A[s_i, u] that had a material 8-K in [t_i-3, t_i]
        nbrs = np.flatnonzero(A_g[s_i] > 0)
        best_u, best_w = None, -1.0
        for u in nbrs:
            if ev8k_m[max(0, t_i - 3):t_i + 1, u].sum() > 0 and A_g[s_i, u] > best_w:
                best_u, best_w = int(u), float(A_g[s_i, u])
        if best_u is None:
            continue
        cases.append({
            "ticker": tk,
            "date": str(row["date"].date()),
            "top_peer": tickers[best_u],
            "edge_w": best_w,
            "lag": int(T_g[s_i, best_u]),
            "T_on": int(row["T_on"]),
            "T_off": int(row["T_off"]),
            "R": int(row["R"]),
            "p_full": float(p_full_cf[idx]),
            "p_masked": float(p_mask_cf[idx]),
            "delta_pp": float(100 * (p_full_cf[idx] - p_mask_cf[idx])),
        })
        seen_tk.add(tk)
        if len(cases) >= 5:
            break

    # Build figure table
    short_map = {
        "Local (Price+8K) [HGB]": "Local (Price+8K)",
        "Sparse Lag-Peer [HGB]": "Sparse Lag-Peer",
        "Global Market Node [HGB]": "Global Market Node",
        "Hier: Mkt+RewiredPeer [HGB]": "Hier: Mkt+Rewired",
        "Ours: Hier Mkt+LagPeer [HGB]": "Ours: Hier Mkt+LagPeer",
    }
    def _extract_ap(rows_list):
        return {short_map[r["arm"]]: r["ap"] for r in rows_list if r["arm"] in short_map}

    cohort_plot = {
        "Full OOS\n(n=46.6k)": _extract_ap(full_res),
        "Material 8-K\n(n=1.9k)": _extract_ap(mat_res),
        "Spillover\n(n=18.4k)": _extract_ap(spill_res),
        "Cold-Stock\n(15 Unseen)": _extract_ap(cold_res),
    }
    plot_hierarchical_summary(cohort_plot, cases, OUT_FIG)

    keep_cols = ["arm", "ap", "auroc", "brier", "range_f1", "dir_macro_f1", "dir_cond_auroc",
                 "conditional_joint_nll", "censored_duration_nll", "intensity_crps"]
    df_full = pd.DataFrame(full_res)[keep_cols]
    df_mat = pd.DataFrame(mat_res)[keep_cols]
    df_spill = pd.DataFrame(spill_res)[keep_cols]
    df_cold = pd.DataFrame(cold_res)[keep_cols]
    df_set = pd.DataFrame(set_res)[["arm", "n_events", "set_micro_precision", "set_micro_recall", "set_micro_f1", "set_macro_f1"]]
    df_boot = pd.DataFrame(boot_rows)
    df_cases = pd.DataFrame(cases)

    md = [
        "# Stage 3 补充实验：分层依赖图（Market Virtual Node + 残差滞后邻域图）",
        "",
        "## 1. 设计动机",
        "此前实验发现全市场截面池化（Global Market Node，捕捉财报季与宏观系统性风险广度）与局部稀疏滞后图（捕捉特定行业/同行滞后传播）承载的是**正交的两层信号**。本实验将两者解耦为分层图输入：`[X_price, X_8k, G_global, G_ours - G_global]`，并设立严格同等维度的 `Market + Static Peer` 与 `Market + Rewired Peer` 对照。",
        "",
        "## 2. 全量 OOS 面板（2022–2023，n=46,645）",
        to_md(df_full),
        "",
        "## 3. 实质 SEC 8-K 事件日（OOS n=1,911）",
        to_md(df_mat),
        "",
        "## 4. 纯跨股溢出子集（No-Own-Event Spillover，OOS n=18,377）",
        to_md(df_spill),
        "",
        "## 5. 冷启动零样本迁移（15 只未见股票，OOS n=7,365）",
        to_md(df_cold),
        "",
        "## 6. 事件级波及集合预测（Affected Set $\\mathcal{E}_i$，472 个多股异动日）",
        to_md(df_set),
        "",
        "## 7. 20 日块状 Bootstrap 显著性检验（Hier-Ours vs 对照组）",
        to_md(df_boot),
        "",
        "## 8. 反事实删边案例分析（OOS 真实跨股溢出异常，仅遮蔽残差滞后邻域边 `G_ours - G_global`）",
        to_md(df_cases),
        "",
        "## 9. 新增主图",
        "- `docs/figures/fig_stage3_hierarchical_graph.png`：四大切片分层图消融对比 + 真实 OOS 反事实删边案例",
        "",
    ]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[done] Hierarchical graph benchmark finished in {time.time() - t0:.1f}s -> {REPORT_MD}")
    print("\n=== HGB Full OOS ===")
    print(df_full[df_full["arm"].str.contains("HGB")][["arm", "ap", "auroc", "brier", "range_f1", "dir_cond_auroc"]].to_string(index=False))
    print("\n=== RF & MLP Full OOS ===")
    print(df_full[~df_full["arm"].str.contains("HGB")][["arm", "ap", "auroc", "brier", "range_f1", "dir_cond_auroc"]].to_string(index=False))
    print("\n=== Counterfactual Edge Masking Cases ===")
    print(df_cases.to_string(index=False))


if __name__ == "__main__":
    main()
