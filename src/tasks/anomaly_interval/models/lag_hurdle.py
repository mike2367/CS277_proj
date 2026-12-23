"""LagHurdleNet: Multi-Scale Context-Gated Competing-Risks Survival & Anomaly-Interval Network,
plus classical econometrics / TSAD / survival baselines (EWMA-GARCH, Lee-Mykland Jump, CUSUM,
Discrete-Time Competing-Risks Cox, DeepHit).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..labels.intervals import peak_bins


# ---------- 1. Post-Hoc Validation Temperature Scaling ----------

def temperature_calibrate(val_probs: np.ndarray, val_y: np.ndarray, test_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit single scalar temperature T > 0 on validation log-loss to calibrate probabilities (zero test leakage)."""
    vp = np.clip(np.asarray(val_probs, dtype=float), 1e-7, 1.0 - 1e-7)
    tp = np.clip(np.asarray(test_probs, dtype=float), 1e-7, 1.0 - 1e-7)
    yv = np.asarray(val_y, dtype=float)
    v_logit = np.log(vp / (1.0 - vp))
    t_logit = np.log(tp / (1.0 - tp))

    def _nll(params):
        inv_t = params
        z = np.clip(v_logit * inv_t, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(yv * np.log(np.clip(p, 1e-9, 1)) + (1.0 - yv) * np.log(np.clip(1.0 - p, 1e-9, 1))))

    res = minimize_scalar(_nll, bounds=(0.2, 5.0), method="bounded")
    inv_t = float(res.x)
    cal_val = 1.0 / (1.0 + np.exp(-np.clip(v_logit * inv_t, -30, 30)))
    cal_test = 1.0 / (1.0 + np.exp(-np.clip(t_logit * inv_t, -30, 30)))
    return cal_val, cal_test, 1.0 / inv_t


# ---------- 2. Classical Econometrics & TSAD Baselines (strictly <= t-1) ----------

def classical_econometric_scores(ret: np.ndarray, sar: np.ndarray) -> dict[str, np.ndarray]:
    """Compute classical strictly causal (<= t-1) risk/jump/changepoint scores of shape (T, N).

    1. `ewma_garch`: RiskMetrics EWMA/GARCH(1,1)-style conditional volatility sigma_{t|t-1}
    2. `lee_mykland`: Lee & Mykland (RFS 2008) bipower-variation jump statistic at t-1
    3. `cusum`: two-sided Page CUSUM sequential changepoint statistic over prior SAR up to t-1
    """
    T, N = ret.shape
    R = np.nan_to_num(ret, nan=0.0)
    S = np.nan_to_num(sar, nan=0.0)

    ewma_var = np.full((T, N), 1e-4, dtype=np.float32)
    lam = 0.94
    for t in range(1, T):
        ewma_var[t] = lam * ewma_var[t - 1] + (1.0 - lam) * (R[t - 1] ** 2)
    ewma_vol = np.sqrt(ewma_var)

    # Lee-Mykland (2008) realized bipower variation jump score at t-1 (window K=20)
    lm_jump = np.zeros((T, N), dtype=np.float32)
    abs_R = np.abs(R)
    c_bv = np.pi / 2.0
    for t in range(22, T):
        bv = c_bv * np.mean(abs_R[t - 21:t - 1] * abs_R[t - 22:t - 2], axis=0)
        lm_jump[t] = abs_R[t - 1] / (np.sqrt(np.maximum(bv, 1e-10)))

    # Two-sided CUSUM on prior SAR (slack k=0.5)
    cusum_pos = np.zeros((T, N), dtype=np.float32)
    cusum_neg = np.zeros((T, N), dtype=np.float32)
    for t in range(1, T):
        cusum_pos[t] = np.maximum(0.0, cusum_pos[t - 1] + S[t - 1] - 0.5)
        cusum_neg[t] = np.maximum(0.0, cusum_neg[t - 1] - S[t - 1] - 0.5)
    cusum = np.maximum(cusum_pos, cusum_neg)

    return {"ewma_garch": ewma_vol, "lee_mykland": lm_jump, "cusum": cusum}


# ---------- 3. Discrete-Time Competing-Risks Cox (Linear Multinomial Hazard) ----------

def fit_predict_competing_risks_cox(
    X_tr: np.ndarray,
    df_tr: pd.DataFrame,
    X_va: np.ndarray,
    df_va: pd.DataFrame,
    X_te: np.ndarray,
    df_te: pd.DataFrame,
):
    """Discrete-time competing-risks proportional-odds linear survival baseline (21 outcomes)."""
    y_tr = df_tr["delta"].to_numpy(int)
    t_tr = df_tr["T_on"].to_numpy(int)
    r_tr = df_tr["R"].to_numpy(int)
    # 0 = right-censored, 1..20 = (T_on-1)*2 + (R>0) + 1
    cls_tr = np.where(y_tr == 1, (t_tr - 1) * 2 + (r_tr > 0).astype(int) + 1, 0)

    hit_tr = y_tr == 1
    dur_tr = np.clip(df_tr.loc[hit_tr, "duration"].to_numpy(int), 1, 10)
    vp_all = np.concatenate([df_tr["v_peak"].to_numpy(), df_va["v_peak"].to_numpy(), df_te["v_peak"].to_numpy()])
    tr_m = np.zeros(len(vp_all), dtype=bool); tr_m[:len(df_tr)] = hit_tr
    bins_all, support = peak_bins(np.nan_to_num(vp_all, nan=0.0), tr_m)
    int_tr = bins_all[:len(df_tr)][hit_tr]

    d_prior = np.bincount(dur_tr - 1, minlength=11).astype(float) + 1.0; d_prior /= d_prior.sum()
    i_prior = np.bincount(int_tr, minlength=len(support)).astype(float) + 1.0; i_prior /= i_prior.sum()

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
    clf.fit(X_tr, cls_tr)

    def _decode(X):
        raw = clf.predict_proba(X)
        full = np.full((len(X), 21), 1e-7, dtype=float)
        for ci, c in enumerate(clf.classes_):
            full[:, int(c)] = raw[:, ci]
        full /= full.sum(axis=1, keepdims=True)
        p_occ = 1.0 - full[:, 0]
        joint_unnorm = full[:, 1:]
        joint = joint_unnorm / np.maximum(joint_unnorm.sum(axis=1, keepdims=True), 1e-9)
        # CIF(k) = sum_{j=1..k} [P(T_on=j, -) + P(T_on=j, +)]
        daily_inc = joint_unnorm[:, 0::2] + joint_unnorm[:, 1::2]
        cif = np.cumsum(daily_inc, axis=1)
        return p_occ, {
            "joint": joint,
            "cif": cif,
            "duration": np.tile(d_prior, (len(X), 1)),
            "intensity": np.tile(i_prior, (len(X), 1)),
            "support": support,
        }

    return _decode(X_va), _decode(X_te)


# ---------- 4. LagHurdleNet: Gated Multi-Scale Competing-Risks Survival Network ----------

class LagHurdleNet(nn.Module):
    """Multi-scale context-gated competing-risks survival & anomaly-interval network.

    Accepts a list of scale feature blocks `[x_self, g_mkt, g_ind, g_peer]` (or `[x_self]` for DeepHit-Local).
    Produces:
      - `logits_cr`: (B, 21) competing-risks distribution (0=censored, 1..20=(T_on, R))
      - `logits_dur`: (B, 11) conditional right-censored duration distribution (1..10, 11+)
      - `logits_int`: (B, K) conditional intensity quantile-bin distribution
      - `gates`: (B, S) interpretable softmax attention weights over input scales
    """

    def __init__(self, scale_dims: list[int], n_int_bins: int, hidden: int = 40, dropout: float = 0.15):
        super().__init__()
        self.scale_dims = list(scale_dims)
        self.n_scales = len(scale_dims)
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
            )
            for d in scale_dims
        ])
        self.self_skip = nn.Linear(scale_dims[0], hidden)
        if self.n_scales > 1:
            self.gate_net = nn.Sequential(
                nn.Linear(hidden * self.n_scales, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.n_scales),
            )
        else:
            self.gate_net = None

        self.trunk = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_cr = nn.Linear(hidden, 21)          # competing-risks (0=censored, 1..20=(T_on, R))
        self.head_dur = nn.Linear(hidden + 1, 11)     # conditioned on expected onset
        self.head_int = nn.Linear(hidden + 1, n_int_bins)

    def forward(self, x: torch.Tensor):
        parts = torch.split(x, self.scale_dims, dim=-1)
        hs = [enc(p) for enc, p in zip(self.encoders, parts)]
        if self.gate_net is not None:
            gates = F.softmax(self.gate_net(torch.cat(hs, dim=-1)), dim=-1)  # (B, S)
            stacked = torch.stack(hs, dim=1)                                  # (B, S, H)
            z = (gates.unsqueeze(-1) * stacked).sum(dim=1) + self.self_skip(parts[0])
        else:
            gates = torch.ones((x.shape[0], 1), device=x.device)
            z = hs[0] + self.self_skip(parts[0])

        h = self.trunk(z) + z
        logits_cr = self.head_cr(h)
        # Expected onset from competing-risks probabilities (differentiable coupling!)
        p_cr = F.softmax(logits_cr, dim=-1)
        p_ev = p_cr[:, 1:]
        p_ev_norm = p_ev / (p_ev.sum(dim=-1, keepdim=True) + 1e-7)
        day_p = p_ev_norm[:, 0::2] + p_ev_norm[:, 1::2]
        days = torch.arange(1, 11, device=x.device, dtype=x.dtype).unsqueeze(0)
        exp_onset = ((day_p * days).sum(dim=-1, keepdim=True) - 5.5) / 3.0

        h_cond = torch.cat([h, exp_onset], dim=-1)
        logits_dur = self.head_dur(h_cond)
        logits_int = self.head_int(h_cond)
        return logits_cr, logits_dur, logits_int, gates


def fit_predict_lag_hurdle(
    X_tr: np.ndarray,
    df_tr: pd.DataFrame,
    X_va: np.ndarray,
    df_va: pd.DataFrame,
    X_te: np.ndarray,
    df_te: pd.DataFrame,
    *,
    scale_dims: list[int],
    seed: int = 277,
    epochs: int = 22,
    hidden: int = 40,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    calibrate: bool = True,
):
    """Train LagHurdleNet (or DeepHit-Local when len(scale_dims)==1) with exact competing-risks
    survival NLL, right-censored duration survival NLL, differentiable discrete CRPS intensity loss,
    and post-hoc validation temperature calibration."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xn_tr = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xn_va = np.clip((X_va - mu) / sd, -8.0, 8.0).astype(np.float32)
    Xn_te = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)

    y_tr = df_tr["delta"].to_numpy(int)
    hit_tr = y_tr == 1
    t_tr = df_tr["T_on"].to_numpy(int)
    r_tr = df_tr["R"].to_numpy(int)
    cr_tr = np.where(hit_tr, (t_tr - 1) * 2 + (r_tr > 0).astype(int) + 1, 0).astype(np.int64)
    dur_tr = np.clip(df_tr["duration"].to_numpy(int), 1, 10).astype(np.int64)
    cens_tr = df_tr["right_censored"].to_numpy(bool)

    vp_all = np.concatenate([df_tr["v_peak"].to_numpy(), df_va["v_peak"].to_numpy(), df_te["v_peak"].to_numpy()])
    tr_m = np.zeros(len(vp_all), dtype=bool); tr_m[:len(df_tr)] = hit_tr
    bins_all, support = peak_bins(np.nan_to_num(vp_all, nan=0.0), tr_m)
    int_tr = bins_all[:len(df_tr)].astype(np.int64)
    vp_tr = np.nan_to_num(df_tr["v_peak"].to_numpy(np.float32), nan=0.0)
    n_int_bins = len(support)

    # Prior initialization for fast, well-calibrated convergence
    cr_prior = np.bincount(cr_tr, minlength=21).astype(float) + 1.0; cr_prior /= cr_prior.sum()
    d_prior = np.bincount(dur_tr[hit_tr] - 1, minlength=11).astype(float) + 1.0; d_prior /= d_prior.sum()
    i_prior = np.bincount(int_tr[hit_tr], minlength=n_int_bins).astype(float) + 1.0; i_prior /= i_prior.sum()

    model = LagHurdleNet(scale_dims=scale_dims, n_int_bins=n_int_bins, hidden=hidden)
    with torch.no_grad():
        model.head_cr.bias.copy_(torch.tensor(np.log(cr_prior), dtype=torch.float32))
        model.head_dur.bias.copy_(torch.tensor(np.log(d_prior), dtype=torch.float32))
        model.head_int.bias.copy_(torch.tensor(np.log(i_prior), dtype=torch.float32))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    sup_t = torch.tensor(support, dtype=torch.float32)
    dist_mat = torch.abs(sup_t.unsqueeze(0) - sup_t.unsqueeze(1))  # (K, K)
    dur_grid = torch.arange(1, 12, dtype=torch.long).unsqueeze(0)  # (1, 11)

    xt = torch.from_numpy(Xn_tr)
    crt = torch.from_numpy(cr_tr)
    dt = torch.from_numpy(dur_tr)
    ct = torch.from_numpy(cens_tr)
    it = torch.from_numpy(int_tr)
    vpt = torch.from_numpy(vp_tr)

    xv = torch.from_numpy(Xn_va)
    yv = df_va["delta"].to_numpy(int)

    best_score = 1e9
    best_state = None
    bs = 1024
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for k in range(0, len(xt), bs):
            idx = perm[k:k + bs]
            l_cr, l_dur, l_int, _ = model(xt[idx])

            # 1) Exact Competing-Risks NLL (jointly learns occurrence + onset + direction!)
            loss_cr = F.cross_entropy(l_cr, crt[idx])

            # 2) Right-Censored Duration Survival NLL + Differentiable CRPS Intensity Loss on delta=1
            m = crt[idx] > 0
            loss = loss_cr
            if m.any():
                p_dur = F.softmax(l_dur[m], dim=-1)
                d_obs = dt[idx][m]
                c_obs = ct[idx][m]
                # Survival P(D >= d_obs) when right-censored at H, else point P(D = d_obs)
                surv_mask = (dur_grid >= d_obs.unsqueeze(1)).float()
                p_surv = (p_dur * surv_mask).sum(dim=-1)
                p_point = p_dur[torch.arange(m.sum()), d_obs - 1]
                lik = torch.where(c_obs, p_surv, p_point)
                loss_dur = -torch.log(lik.clamp(min=1e-7)).mean()

                # Intensity CE + exact discrete CRPS
                loss_int_ce = F.cross_entropy(l_int[m], it[idx][m])
                p_int = F.softmax(l_int[m], dim=-1)
                term1 = (p_int * torch.abs(sup_t.unsqueeze(0) - vpt[idx][m].unsqueeze(1))).sum(dim=-1)
                term2 = 0.5 * torch.einsum("ni,ij,nj->n", p_int, dist_mat, p_int)
                loss_crps = (term1 - term2).mean()
                loss = loss + 0.15 * (loss_dur + 0.5 * loss_int_ce + 0.5 * loss_crps)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Early-stop on validation competing-risks occurrence log-loss + Brier
        model.eval()
        with torch.no_grad():
            l_cr_v, _, _, _ = model(xv)
            p_cr_v = F.softmax(l_cr_v, dim=-1).numpy()
            p_occ_v = np.clip(1.0 - p_cr_v[:, 0], 1e-7, 1.0 - 1e-7)
            v_nll = float(-np.mean(yv * np.log(p_occ_v) + (1.0 - yv) * np.log(1.0 - p_occ_v)))
            if v_nll < best_score:
                best_score = v_nll
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def _infer(Xn):
        with torch.no_grad():
            l_cr, l_dur, l_int, gates = model(torch.from_numpy(Xn))
            p_cr = F.softmax(l_cr, dim=-1).numpy()
            p_occ = np.clip(1.0 - p_cr[:, 0], 1e-7, 1.0 - 1e-7)
            p_ev = p_cr[:, 1:]
            joint = p_ev / np.maximum(p_ev.sum(axis=1, keepdims=True), 1e-9)
            daily_inc = p_ev[:, 0::2] + p_ev[:, 1::2]
            cif = np.clip(np.cumsum(daily_inc, axis=1), 1e-9, 1.0 - 1e-9)
            return p_occ, {
                "joint": joint,
                "cif": cif,
                "duration": F.softmax(l_dur, dim=-1).numpy(),
                "intensity": F.softmax(l_int, dim=-1).numpy(),
                "support": support,
                "gates": gates.numpy(),
            }

    (pva, predva), (pte, predte) = _infer(Xn_va), _infer(Xn_te)
    if calibrate:
        pva_cal, pte_cal, temp = temperature_calibrate(pva, yv, pte)
        # Scale CIF proportionally to preserve exact consistency CIF(H) == P(delta=1)
        predva["cif"] = np.clip(predva["cif"] * (pva_cal / np.maximum(pva, 1e-7))[:, None], 1e-9, 1.0 - 1e-9)
        predte["cif"] = np.clip(predte["cif"] * (pte_cal / np.maximum(pte, 1e-7))[:, None], 1e-9, 1.0 - 1e-9)
        predva["temperature"] = temp
        predte["temperature"] = temp
        pva, pte = pva_cal, pte_cal
    return (pva, predva), (pte, predte)
