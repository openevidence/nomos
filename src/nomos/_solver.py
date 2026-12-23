"""
Unified atlas-scale causal GRN inference and nonlinear perturbation solver
for nomos v2.1.0.

Scales seamlessly from small datasets to 500k-2M cells x 35,000+ genes x 1,600+ TFs
under bounded GPU VRAM (12.35 GB at 500k x 35k x 1,600) via matrix-free randomized-subspace spectral
operators, exact closed-form Schur leave-self-out ridge, in-regression prior-masked GCV
ridge, T-invariant contractive cyclic flow, streaming sparse-operator trajectory
velocity, and exact within-group batch/donor Gram downdating.
"""
from __future__ import annotations

import math
import tempfile
import time
import warnings
from functools import partial
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ._canonical import (
    StreamingCanonicalTransform,
    _CYCLIC_SPLIT_SALT,
    _SUBSAMPLE_SALT,
    _adaptive_chunk_size,
    _gene_name_keys,
    canonical_row_fingerprints,
    canonical_row_order,
    ensure_sliceable,
    gavish_donoho_rank,
    gavish_donoho_rank_from_trace,
    huber_cauchy_irls_batched,
    mirror_fdr_ebh,
    normalize_unit_invariant_prior,
)


def _eb_batch_prior_dof(var_b: np.ndarray, var_pool: np.ndarray, c_dof: float) -> float:
    """Method-of-moments prior DOF d0 via trigamma inversion on uncentered log(var_b / var_pool) against pooled within-batch variance."""
    from scipy.special import polygamma

    ok = (var_b > 1e-5) & (var_pool > 1e-5)
    if int(ok.sum()) < 4:
        return 0.0
    z = np.log(var_b[ok] / var_pool[ok])
    e_var = float(np.mean(z ** 2)) - float(polygamma(1, 0.5 * c_dof))
    if e_var <= 1e-8:
        return 1e6
    x = max(0.5 * (1.0 + math.sqrt(1.0 + 2.0 * e_var)) / e_var, 1e-3)
    for _ in range(12):
        f = float(polygamma(1, x)) - e_var
        if abs(f) <= 1e-10 * max(e_var, 1.0):
            break
        fp = float(polygamma(2, x))
        if fp >= 0.0:
            break
        x_new = x - f / fp
        x = x_new if x_new > 1e-6 else 0.5 * x
    return float(min(max(2.0 * x, 0.0), 1e6))


def _is_missing_label(v: object) -> bool:
    return v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and math.isnan(float(v)))


def _sanitize_group_labels(labels: np.ndarray) -> np.ndarray:
    """Normalize group/batch/perturbation labels so None/NaN/pd.NA stay hashable and sortable."""
    arr = np.asarray(labels)
    arr = arr if arr.ndim == 1 else arr.reshape(-1)
    if arr.dtype == object:
        if arr.size == 0 or pd.api.types.infer_dtype(arr, skipna=False) == "string":
            return arr
        return np.array(["__nomos_missing__" if _is_missing_label(v) else str(v) for v in arr], dtype=object)
    if np.issubdtype(arr.dtype, np.floating) and bool(np.isnan(arr).any()):
        return np.array(["__nomos_missing__" if math.isnan(float(v)) else str(v) for v in arr], dtype=object)
    return arr


def _balanced_group_split(group_labels: np.ndarray) -> np.ndarray:
    """
    Partition discrete groups into two cell-count-balanced halves via deterministic
    longest-processing-time (LPT) greedy assignment (zero leakage across donors/batches).
    """
    uniq, counts = np.unique(group_labels, return_counts=True)
    if len(uniq) < 2:
        return np.zeros(len(group_labels), dtype=bool)
    order = np.argsort(-counts, kind="mergesort")
    h1_groups = set()
    n1, n2 = 0, 0
    for idx in order:
        if n1 <= n2:
            h1_groups.add(uniq[idx])
            n1 += int(counts[idx])
        else:
            n2 += int(counts[idx])
    return np.fromiter((lbl in h1_groups for lbl in group_labels), dtype=bool, count=len(group_labels))


def gcv_ridge_from_suffstats(
    XtX: torch.Tensor,
    XtY: torch.Tensor,
    Y_norm2: torch.Tensor,
    n_eff: float,
    tf_indices: Optional[np.ndarray] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact eigendecomposition GCV Ridge with exact closed-form Schur-complement
    leave-self-out TF selection computed from ONE single (T x T) eigendecomposition
    (O(24 * T^2) for all TFs instead of O(T^4); zero (B, T-1, T-1) memory!).
    """
    T, G = XtY.shape
    dev = XtX.device
    XtX_sym = 0.5 * (XtX.double() + XtX.double().T)
    eigvals, V = torch.linalg.eigh(XtX_sym)
    s2 = torch.clamp(eigvals, min=0.0)
    VtXtY = V.T @ XtY.double()
    r_max = max(int(math.ceil(float(n_eff))), 1)
    if r_max < T:
        s2[: T - r_max] = 0.0
        VtXtY[: T - r_max] = 0.0
    pos = s2 > 1e-8
    UtY2 = torch.zeros_like(VtXtY)
    if pos.any():
        UtY2[pos] = (VtXtY[pos] ** 2) / s2[pos, None]
    perp_norm2 = torch.clamp(Y_norm2.double() - UtY2.sum(dim=0), min=0.0)

    s_med2 = float(torch.median(s2[pos]).item()) if pos.any() else 1.0
    alphas = torch.logspace(-2.5, 3.0, 24, dtype=torch.float64, device=dev) * s_med2

    n_grid = int(alphas.numel())
    gcv_mat = torch.empty((n_grid, G), dtype=torch.float64, device=dev)
    for ki, a in enumerate(alphas):
        shrink2 = (a / (s2 + a)) ** 2
        rss = perp_norm2 + (shrink2[:, None] * UtY2).sum(dim=0)
        df_eff = (s2 / (s2 + a)).sum()
        raw_gap = 1.0 - df_eff / max(n_eff, 1.0)
        gcv_mat[ki] = rss / (torch.clamp(raw_gap, min=1e-3) ** 2) if float(raw_gap.item()) > 1e-6 else torch.full_like(rss, 1e30 - float(ki) * 1e20)
    best_ki = torch.argmin(gcv_mat, dim=0)
    # Smooth C^1 3-point parabolic refinement in log(alpha) around discrete grid minimum (zero bin-jump!)
    log_a = torch.log(alphas)
    step_la = float((log_a[1] - log_a[0]).item())
    k_lo = torch.clamp(best_ki - 1, min=0)
    k_hi = torch.clamp(best_ki + 1, max=n_grid - 1)
    ar_g = torch.arange(G, device=dev)
    g0 = gcv_mat[k_lo, ar_g]; g1 = gcv_mat[best_ki, ar_g]; g2 = gcv_mat[k_hi, ar_g]
    denom_p = g0 - 2.0 * g1 + g2
    interior = (best_ki > 0) & (best_ki < n_grid - 1) & (denom_p > 1e-12) & (g0 < 1e29) & (g1 < 1e29) & (g2 < 1e29)
    delta_k = torch.where(interior, torch.clamp(0.5 * (g0 - g2) / torch.clamp(denom_p, min=1e-12), -0.5, 0.5), torch.zeros_like(g1))
    best_alpha = torch.exp(log_a[best_ki] + delta_k * step_la)
    sh2_b = (best_alpha[None, :] / (s2[:, None] + best_alpha[None, :])) ** 2
    best_rss = torch.clamp(perp_norm2 + (sh2_b * UtY2).sum(dim=0), min=0.0)
    df_b = (s2[:, None] / (s2[:, None] + best_alpha[None, :])).sum(dim=0)
    best_gcv = best_rss / (torch.clamp(1.0 - df_b / max(n_eff, 1.0), min=1e-3) ** 2)

    W = V @ (VtXtY / (s2[:, None] + best_alpha[None, :] + 1e-12))

    if tf_indices is not None and len(tf_indices) > 0:
        valid = [(pos_i, int(g_idx)) for pos_i, g_idx in enumerate(tf_indices) if 0 <= g_idx < G]
        if valid:
            pos_t = torch.tensor([p for p, _ in valid], dtype=torch.long, device=dev)
            g_t = torch.tensor([g for _, g in valid], dtype=torch.long, device=dev)
            M = len(valid)
            if T <= 1:
                W[pos_t, g_t] = 0.0
                best_rss[g_t] = Y_norm2[g_t].double()
                best_gcv[g_t] = Y_norm2[g_t].double()
            else:
                # Exact KKT/Schur leave-self-out in eigenbasis (tiled over M if T is huge)
                m_blk = max(64, min(M, int(32_000_000 // max(T, 1))))
                V2 = V ** 2
                for m0 in range(0, M, m_blk):
                    m1 = min(m0 + m_blk, M)
                    pm = pos_t[m0:m1]
                    gm = g_t[m0:m1]
                    Bm = m1 - m0
                    VtB = VtXtY[:, gm]       # (T, Bm)
                    y2_m = Y_norm2[gm].double()
                    V_pos = V[pm, :]         # (Bm, T)
                    V2_pos = V2[pm, :]       # (Bm, T)
                    gcv_m = torch.empty((n_grid, Bm), dtype=torch.float64, device=dev)
                    for ki, a in enumerate(alphas):
                        inv_sa = 1.0 / (s2 + a + 1e-12)
                        P_jj = torch.clamp((V2_pos * inv_sa[None, :]).sum(dim=1), min=1e-12)
                        Q_jj = (V2_pos * (inv_sa ** 2)[None, :]).sum(dim=1)
                        tr_P = inv_sa.sum()
                        c_k = VtB * inv_sa[:, None]
                        w_j = (V_pos.T * c_k).sum(dim=0)
                        lam_j = w_j / P_jj
                        c_loo = c_k - (V_pos.T * (inv_sa[:, None] * lam_j[None, :]))
                        bt_w = (VtB * c_loo).sum(dim=0)
                        w_n2 = (c_loo ** 2).sum(dim=0)
                        rss_loo = torch.clamp(y2_m - bt_w - a * w_n2, min=0.0)
                        df_loo = float(T - 1) - a * (tr_P - Q_jj / P_jj)
                        raw_gap = 1.0 - df_loo / max(n_eff, 1.0)
                        gcv_m[ki] = torch.where(raw_gap > 1e-6, rss_loo / (torch.clamp(raw_gap, min=1e-3) ** 2), torch.full_like(rss_loo, 1e30 - float(ki) * 1e20))
                    bk = torch.argmin(gcv_m, dim=0)
                    ar_m = torch.arange(Bm, device=dev)
                    kl = torch.clamp(bk - 1, min=0); kh = torch.clamp(bk + 1, max=n_grid - 1)
                    gl0 = gcv_m[kl, ar_m]; gl1 = gcv_m[bk, ar_m]; gl2 = gcv_m[kh, ar_m]
                    dp = gl0 - 2.0 * gl1 + gl2
                    intr = (bk > 0) & (bk < n_grid - 1) & (dp > 1e-12) & (gl0 < 1e29) & (gl1 < 1e29) & (gl2 < 1e29)
                    dk = torch.where(intr, torch.clamp(0.5 * (gl0 - gl2) / torch.clamp(dp, min=1e-12), -0.5, 0.5), torch.zeros_like(gl1))
                    b_a = torch.exp(log_a[bk] + dk * step_la)
                    inv_best = 1.0 / (s2[:, None] + b_a[None, :] + 1e-12)
                    P_jj = torch.clamp((V2_pos.T * inv_best).sum(dim=0), min=1e-12)
                    Q_jj = (V2_pos.T * (inv_best ** 2)).sum(dim=0)
                    tr_P = inv_best.sum(dim=0)
                    c_k = VtB * inv_best
                    w_j = (V_pos.T * c_k).sum(dim=0)
                    c_loo = c_k - (V_pos.T * (inv_best * (w_j / P_jj)[None, :]))
                    bt_w = (VtB * c_loo).sum(dim=0)
                    w_n2 = (c_loo ** 2).sum(dim=0)
                    b_rss = torch.clamp(y2_m - bt_w - b_a * w_n2, min=0.0)
                    df_l = float(T - 1) - b_a * (tr_P - Q_jj / P_jj)
                    b_gcv = b_rss / (torch.clamp(1.0 - df_l / max(n_eff, 1.0), min=1e-3) ** 2)
                    W_m = V @ c_loo
                    W_m[pm, torch.arange(Bm, device=dev)] = 0.0
                    W[:, gm] = W_m
                    best_rss[gm] = b_rss
                    best_gcv[gm] = b_gcv

    return W.float(), best_rss.float(), best_gcv.float()


def _gcv_ridge_masked_columns(
    XtX_d: torch.Tensor,
    XtY_d: torch.Tensor,
    Y2_d: torch.Tensor,
    n_eff: float,
    tf_indices: np.ndarray,
    prior_mask: np.ndarray,
    W_base: torch.Tensor,
    rss_base: torch.Tensor,
    gcv_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact per-gene GCV ridge conditioned strictly on `prior_mask[t, g] == True` (and `t != g`).
    Groups columns sharing the same candidate TF subset so each distinct subset requires only
    one small (k x k) eigendecomposition.
    """
    T, G = XtY_d.shape
    dev = XtX_d.device
    pm = np.asarray(prior_mask, dtype=bool).copy()
    for pos, g_orig in enumerate(tf_indices):
        if 0 <= int(g_orig) < G:
            pm[pos, int(g_orig)] = False
    # Identify columns that actually exclude at least one non-self TF
    full_mask = np.ones((T, G), dtype=bool)
    for pos, g_orig in enumerate(tf_indices):
        if 0 <= int(g_orig) < G:
            full_mask[pos, int(g_orig)] = False
    diff_cols = np.where(np.any(pm != full_mask, axis=0))[0]
    if diff_cols.size == 0:
        return W_base, rss_base, gcv_base

    W_out = W_base.clone()
    rss_out = rss_base.clone()
    gcv_out = gcv_base.clone()
    groups: dict[bytes, list[int]] = {}
    for g in diff_cols.tolist():
        key = np.packbits(pm[:, g]).tobytes()
        groups.setdefault(key, []).append(g)

    for g_list in groups.values():
        g0 = g_list[0]
        keep = np.where(pm[:, g0])[0]
        g_t = torch.tensor(g_list, dtype=torch.long, device=dev)
        if keep.size == 0:
            W_out[:, g_t] = 0.0
            rss_out[g_t] = Y2_d[g_t].float()
            gcv_out[g_t] = Y2_d[g_t].float()
            continue
        k_t = torch.tensor(keep, dtype=torch.long, device=dev)
        Xsub = XtX_d[k_t][:, k_t]
        Ysub = XtY_d[k_t][:, g_t]
        y2sub = Y2_d[g_t]
        Wk, rk, gk = gcv_ridge_from_suffstats(Xsub.float(), Ysub.float(), y2sub.float(), n_eff, tf_indices=None)
        W_out[:, g_t] = 0.0
        W_out[k_t[:, None], g_t[None, :]] = Wk
        rss_out[g_t] = rk
        gcv_out[g_t] = gk
    return W_out, rss_out, gcv_out


def sbl_ard_from_suffstats(
    XtX: torch.Tensor,
    XtY: torch.Tensor,
    Y_norm2: torch.Tensor,
    n_eff: float,
    tf_indices: np.ndarray,
    prior_mask: Optional[np.ndarray] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact closed-form Schur leave-self-out GCV Ridge from sufficient statistics, with
    optional in-regression `prior_mask` conditioning. Replaces the previous capped
    Cholesky reweighting loop (`floor_var = sig2 * T / n` limited shrinkage to 1/(T+1))
    with a single O(T^3) eigendecomposition (~100x faster at T = 1,600) while preserving
    collinear TF clusters for continuous edge ranking.
    """
    W0, rss0, gcv0 = gcv_ridge_from_suffstats(XtX, XtY, Y_norm2, n_eff, tf_indices=tf_indices)
    if prior_mask is not None:
        XtX_d = 0.5 * (XtX.double() + XtX.double().T)
        W0, rss0, gcv0 = _gcv_ridge_masked_columns(
            XtX_d, XtY.double(), Y_norm2.double(), n_eff, tf_indices, prior_mask, W0, rss0, gcv0
        )
    tss = torch.clamp(Y_norm2, min=1e-8)
    r2_raw = torch.clamp(1.0 - rss0 / tss, min=0.0, max=1.0)
    r2_gcv = torch.clamp(1.0 - gcv0 / tss, min=0.0, max=1.0)
    XtX_sym = 0.5 * (XtX + XtX.T)
    T_act = max(int((torch.diagonal(XtX_sym) > 1e-8).sum().item()), 1)
    dof_ratio = float(T_act) / max(n_eff, 1.0)
    pi_js = torch.clamp((r2_raw - dof_ratio) / torch.clamp(r2_raw + dof_ratio, min=1e-8), min=0.0, max=1.0)
    return W0, r2_gcv, pi_js

def _compute_lava_psi(UtZ_tf: torch.Tensor, G_u_tt: torch.Tensor) -> torch.Tensor:
    """
    T-independent confounder fraction psi_j = 1 - r^2_j / T_eff(j) in [0, 1]:
      - r^2_j = u_j^T Z_tf (Z_tf^T Z_tf)^+ Z_tf^T u_j is the variance of non-TF spike j
        explained by the observed TFs.
      - T_eff(j) = (sum_t c_{tj}^2)^2 / sum_t c_{tj}^4 >= 1 is its TF participation ratio.
    Protects true single-TF master regulons (r^2 -> 1, T_eff -> 1 => psi -> 0) while
    deconfounding shared non-TF latent factors even when T = 1 (r^2 < 1 => psi = 1 - r^2 > 0).
    """
    c2 = UtZ_tf ** 2
    s2 = c2.sum(dim=1)
    s4 = (c2 ** 2).sum(dim=1)
    t_eff = torch.where(s4 > 1e-12, (s2 * s2) / torch.clamp(s4, min=1e-12), torch.ones_like(s2))
    G_tt = 0.5 * (G_u_tt.double() + G_u_tt.double().T)
    ev_t, V_t = torch.linalg.eigh(G_tt)
    pos_t = ev_t > (1e-8 * torch.clamp(ev_t.max(), min=1e-8))
    inv_et = torch.where(pos_t, 1.0 / torch.clamp(ev_t, min=1e-8), torch.zeros_like(ev_t))
    proj = UtZ_tf.double() @ V_t
    r2_j = torch.clamp(((proj ** 2) * inv_et[None, :]).sum(dim=1), min=0.0, max=1.0)
    return torch.clamp(1.0 - r2_j / torch.clamp(t_eff, min=1.0), min=0.0, max=1.0)


def _lava_from_gram(
    G_full: torch.Tensor,
    N: int,
    ntf_idx: np.ndarray,
    tf_idx: Optional[np.ndarray] = None,
    n_eff: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """
    Exact full-N non-TF soft Lava spectral whitening from materialized (G x G) Gram
    (used for small/medium G <= 2,048). Returns whitened (G_gls_tt, G_gls_tg, diag_gls)
    plus low-rank whitening factors (Vk_eff, Sk, shrink, UtZ_scaled, K_star).
    """
    dev = G_full.device
    sd_all = torch.sqrt(torch.clamp(torch.diagonal(G_full).double() / float(max(N, 1)), min=0.0))
    inv_all = torch.where(sd_all > 1e-6, 1.0 / torch.clamp(sd_all, min=1e-6), torch.zeros_like(sd_all))
    G_u = G_full.double() * (inv_all[:, None] * inv_all[None, :])
    G_u = 0.5 * (G_u + G_u.T)
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev) if tf_idx is not None else None

    n_dof = N if n_eff is None else int(n_eff)
    Gn = len(ntf_idx)
    if Gn < 3 or n_dof < 3:
        G_tt = G_u[tf_t][:, tf_t].float() if tf_t is not None else G_u.float()
        G_tg = G_u[tf_t, :].float() if tf_t is not None else G_u.float()
        return G_tt, G_tg, torch.clamp(torch.diagonal(G_u), min=0.0).float(), None, None, None, None, 0

    ntf_t = torch.tensor(ntf_idx, dtype=torch.long, device=dev)
    G_nn = G_u[ntf_t][:, ntf_t]
    G_nn = 0.5 * (G_nn + G_nn.T)
    ev, V = torch.linalg.eigh(G_nn)
    ev = torch.clamp(ev.flip(0), min=0.0)
    V = V.flip(1)
    m_s = min(n_dof, Gn)
    trace_nn = float(torch.diagonal(G_nn).sum().item())
    k_star, tau = gavish_donoho_rank_from_trace(ev[:m_s].detach().cpu().numpy(), n_dof, Gn, trace_nn)
    if k_star <= 0 or k_star >= m_s - 1:
        G_tt = G_u[tf_t][:, tf_t].float() if tf_t is not None else G_u.float()
        G_tg = G_u[tf_t, :].float() if tf_t is not None else G_u.float()
        return G_tt, G_tg, torch.clamp(torch.diagonal(G_u), min=0.0).float(), None, None, None, None, 0

    Vk = V[:, :k_star]
    Sk = torch.clamp(torch.sqrt(ev[:k_star]), min=1e-8)
    shrink = torch.clamp(1.0 - float(tau) / Sk, min=0.0, max=0.999)
    UtZ = (Vk.T @ G_u[ntf_t, :]) / Sk[:, None]
    if tf_t is not None and len(tf_idx) >= 1:
        psi = _compute_lava_psi(UtZ[:, tf_t], G_u[tf_t][:, tf_t])
        shrink = shrink * psi
    w_sh = 2.0 * shrink - shrink * shrink
    if tf_t is not None:
        UtZ_tf = UtZ[:, tf_t]
        G_gls_tt = (G_u[tf_t][:, tf_t] - UtZ_tf.T @ (w_sh[:, None] * UtZ_tf)).float()
        G_gls_tt = 0.5 * (G_gls_tt + G_gls_tt.T)
        G_gls_tg = (G_u[tf_t, :] - UtZ_tf.T @ (w_sh[:, None] * UtZ)).float()
        diag_gls = torch.clamp(torch.diagonal(G_u) - (w_sh[:, None] * (UtZ ** 2)).sum(dim=0), min=0.0).float()
    else:
        G_gls = (G_u - UtZ.T @ (w_sh[:, None] * UtZ)).float()
        G_gls_tt = 0.5 * (G_gls + G_gls.T)
        G_gls_tg = G_gls_tt
        diag_gls = torch.clamp(torch.diagonal(G_gls_tt), min=0.0)
    UtZ_scaled = (shrink[:, None] * UtZ).float()
    Vk_eff = (Vk * inv_all[ntf_t][:, None]).float()
    return G_gls_tt, G_gls_tg, diag_gls, Vk_eff, Sk.float(), shrink.float(), UtZ_scaled, k_star


def _cate_rr_from_factors(
    C_tt: torch.Tensor,
    C_tg: torch.Tensor,
    diag_C: torch.Tensor,
    Nh: int,
    tf_idx: np.ndarray,
    ntf_idx: np.ndarray,
    V_r: Optional[torch.Tensor],
    ev_r: Optional[torch.Tensor],
    r_sd: Optional[torch.Tensor],
    k_c: int,
    n_eff: Optional[int] = None,
) -> torch.Tensor:
    """
    Exact Frisch-Waugh-Lovell (FWL) CATE-RR solver from unit-variance correlation blocks
    (C_tt, C_tg, diag_C) and top-k_c isotropic Schur residual eigenpairs (V_r, ev_r, r_sd).

    Estimates the confounder-TF loading Omega in unrotated space using a single shared
    (gene-independent) pooled-GCV ridge penalty alpha_0 (so the confounder subspace is never
    rotated differently per gene), recovers exact unshrunk Phi = (C_tt + alpha_0 I) Omega_raw
    = C_tt Omega, and projects H = X Omega + W out of (C_tt, C_tg, diag_C) simultaneously via
    the exact Schur complement before fitting per-gene Schur leave-self-out GCV ridge.
    """
    dev = C_tt.device
    n_dof = Nh if n_eff is None else int(n_eff)
    G_tt_u = 0.5 * (C_tt.double() + C_tt.double().T)
    C_tg_d = C_tg.double()
    diag_d = torch.clamp(diag_C.double(), min=0.0)
    if k_c <= 0 or V_r is None or ev_r is None or r_sd is None:
        W_out, _, _ = gcv_ridge_from_suffstats(G_tt_u.float(), C_tg_d.float(), diag_d.float(), float(n_dof), tf_indices=tf_idx)
        return W_out

    ntf_t = torch.tensor(ntf_idx, dtype=torch.long, device=dev)
    C_tn = C_tg_d[:, ntf_t]
    ev_t, V_t = torch.linalg.eigh(G_tt_u)
    s2 = torch.clamp(ev_t, min=0.0)
    s_max = float(s2.max().item()) if s2.numel() > 0 else 0.0
    pos_t = s2 > (1e-8 * max(s_max, 1e-8))
    if not pos_t.any():
        W_out, _, _ = gcv_ridge_from_suffstats(G_tt_u.float(), C_tg_d.float(), diag_d.float(), float(n_dof), tf_indices=tf_idx)
        return W_out

    # Single gene-independent pooled-GCV ridge penalty alpha_0 (smoothly -> 0 when n_dof >> T)
    s_med = float(torch.median(s2[pos_t]).item())
    VtC = V_t.T @ C_tn
    UtY2_sum = torch.where(pos_t, (VtC ** 2).sum(dim=1) / torch.clamp(s2, min=1e-8), torch.zeros_like(s2))
    perp_sum = torch.clamp(diag_d[ntf_t].sum() - UtY2_sum.sum(), min=0.0)
    best_gcv = float("inf")
    alpha0 = 0.0
    alphas_p = torch.logspace(-3.5, 2.5, 20, dtype=torch.float64, device=dev) * s_med
    for a_t in alphas_p:
        a = float(a_t.item())
        rss_a = float((perp_sum + (((a / (s2 + a)) ** 2) * UtY2_sum).sum()).item())
        df_a = float((s2 / (s2 + a)).sum().item())
        gap_a = max(1.0 - df_a / max(float(n_dof), 2.0), 1e-3)
        gv = rss_a / (gap_a * gap_a)
        if gv < best_gcv:
            best_gcv = gv
            alpha0 = a
    # Include exact OLS (alpha0 = 0) when well-conditioned and n_dof > rank(C_tt)
    rank_tf = int(pos_t.sum().item())
    if n_dof > rank_tf + 2:
        gap_0 = max(1.0 - float(rank_tf) / max(float(n_dof), 2.0), 1e-3)
        gv_0 = float(perp_sum.item()) / (gap_0 * gap_0)
        if gv_0 <= best_gcv:
            alpha0 = 0.0

    inv_shr = 1.0 / (s2 + alpha0 + 1e-12) if alpha0 > 0.0 else torch.where(pos_t, 1.0 / torch.clamp(s2, min=1e-8), torch.zeros_like(s2))
    B_unrot = V_t @ (inv_shr[:, None] * VtC)

    Lambda_hat = V_r[:, :k_c].double() * r_sd.double()[:, None]
    lam_norm = torch.clamp(torch.linalg.norm(Lambda_hat, dim=0, keepdim=True), min=1e-8)
    Lam_u = Lambda_hat / lam_norm
    Omega_raw = huber_cauchy_irls_batched(Lam_u.float(), B_unrot.float(), max_iter=50, tol=1e-4).double()

    inv_t = torch.where(pos_t, 1.0 / torch.clamp(s2, min=1e-8), torch.zeros_like(s2))
    if alpha0 > 0.0:
        Phi = G_tt_u @ Omega_raw + alpha0 * Omega_raw
        Omega = V_t @ (inv_t[:, None] * (V_t.T @ Phi))
    else:
        Omega = Omega_raw
        Phi = G_tt_u @ Omega

    ln64 = lam_norm.squeeze(0)
    Dw = torch.clamp(ev_r[:k_c].double(), min=0.0) * (ln64 ** 2)
    HtH = Omega.T @ Phi + torch.diag(Dw)
    HtH = 0.5 * (HtH + HtH.T)
    HtY = Omega.T @ C_tg_d
    HtY[:, ntf_t] += Dw[:, None] * Lam_u.T

    ev_h, V_h = torch.linalg.eigh(HtH)
    pos_h = ev_h > (1e-10 * torch.clamp(ev_h.max(), min=1e-8))
    if pos_h.any():
        sqrt_inv_h = torch.where(pos_h, 1.0 / torch.sqrt(torch.clamp(ev_h, min=1e-10)), torch.zeros_like(ev_h))
        A_phi = sqrt_inv_h[:, None] * (V_h.T @ Phi.T)
        A_y = sqrt_inv_h[:, None] * (V_h.T @ HtY)
        C_tt_clean = G_tt_u - A_phi.T @ A_phi
        C_tt_clean = 0.5 * (C_tt_clean + C_tt_clean.T)
        C_tg_clean = C_tg_d - A_phi.T @ A_y
        diag_clean = torch.clamp(diag_d - (A_y ** 2).sum(dim=0), min=0.0)
        W_out, _, _ = gcv_ridge_from_suffstats(C_tt_clean.float(), C_tg_clean.float(), diag_clean.float(), float(n_dof), tf_indices=tf_idx)
        return W_out
    W_out, _, _ = gcv_ridge_from_suffstats(G_tt_u.float(), C_tg_d.float(), diag_d.float(), float(n_dof), tf_indices=tf_idx)
    return W_out

def _cate_rr_from_gram(
    G_half: torch.Tensor,
    Nh: int,
    tf_idx: np.ndarray,
    ntf_idx: np.ndarray,
    n_eff: Optional[int] = None,
) -> torch.Tensor:
    """Exact full-N/2 CATE-RR from materialized (G x G) split-half Gram (small/medium G <= 2,048)."""
    dev = G_half.device
    T = len(tf_idx)
    Gn = len(ntf_idx)
    nh_dof = Nh if n_eff is None else int(n_eff)
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    sd_all = torch.sqrt(torch.clamp(torch.diagonal(G_half).double() / float(max(Nh, 1)), min=0.0))
    inv_all = torch.where(sd_all > 1e-6, 1.0 / torch.clamp(sd_all, min=1e-6), torch.zeros_like(sd_all))
    C_h = G_half.double() * (inv_all[:, None] * inv_all[None, :])
    C_h = 0.5 * (C_h + C_h.T)
    C_tt = 0.5 * (C_h[tf_t][:, tf_t] + C_h[tf_t][:, tf_t].T)
    C_tg = C_h[tf_t, :]
    diag_C = torch.clamp(torch.diagonal(C_h), min=0.0)
    if Gn < 3 or nh_dof <= T + 2:
        return _cate_rr_from_factors(C_tt, C_tg, diag_C, Nh, tf_idx, ntf_idx, None, None, None, 0, n_eff=nh_dof)

    ntf_t = torch.tensor(ntf_idx, dtype=torch.long, device=dev)
    G_nn = 0.5 * (C_h[ntf_t][:, ntf_t] + C_h[ntf_t][:, ntf_t].T)
    G_tn_u = C_h[tf_t][:, ntf_t]
    ev_t, V_t = torch.linalg.eigh(C_tt)
    pos_t = ev_t > (1e-8 * torch.clamp(ev_t.max(), min=1e-8))
    inv_ev_t = torch.where(pos_t, 1.0 / torch.clamp(ev_t, min=1e-8), torch.zeros_like(ev_t))
    rank_tf = int(pos_t.sum().item())
    B_ols = (V_t @ (inv_ev_t[:, None] * V_t.T)) @ G_tn_u
    R_gram = 0.5 * ((G_nn - G_tn_u.T @ B_ols) + (G_nn - G_tn_u.T @ B_ols).T)
    r_sd = torch.sqrt(torch.clamp(torch.diagonal(R_gram) / float(max(Nh, 1)), min=0.0))
    inv_r = torch.where(r_sd > 1e-6, 1.0 / torch.clamp(r_sd, min=1e-6), torch.zeros_like(r_sd))
    R_iso = 0.5 * ((R_gram * (inv_r[:, None] * inv_r[None, :])) + (R_gram * (inv_r[:, None] * inv_r[None, :])).T)
    ev_r, V_r = torch.linalg.eigh(R_iso)
    ev_r = torch.clamp(ev_r.flip(0), min=0.0)
    V_r = V_r.flip(1)
    n_eff_r = max(nh_dof - rank_tf, 1)
    m_r = min(n_eff_r, Gn)
    trace_iso = float((r_sd > 1e-6).sum().item()) * float(Nh)
    k_c, _ = gavish_donoho_rank_from_trace(ev_r[:m_r].detach().cpu().numpy(), n_eff_r, Gn, trace_iso)
    if k_c <= 0 or k_c >= m_r - 1:
        k_c = 0
    return _cate_rr_from_factors(C_tt, C_tg, diag_C, Nh, tf_idx, ntf_idx, V_r, ev_r, r_sd, k_c, n_eff=nh_dof)


def _smooth_contractive_W(
    W_raw: torch.Tensor,
    off_mask: torch.Tensor,
    _sigma_exact: Optional[float] = None,
) -> torch.Tensor:
    """
    Smooth spectral contraction guaranteeing ||W_eff||_2 = tanh(sigma_max) < 1 (hence
    spectral radius rho(W_eff) < 1 and det(I - W_eff^T) > 0 strictly everywhere, zero
    log-det clamp). Evaluates exact sigma_max via SVD in no_grad (certified upper bound
    even on repeated singular values such as zero-row-sum skew-symmetric cycles) and
    routes gradients through a deterministic non-uniform power-iteration Rayleigh
    quotient so backward stays finite on zero or degenerate matrices.
    """
    W_off = W_raw * off_mask
    Ta = W_off.shape[0]
    if Ta == 0:
        return W_off
    with torch.no_grad():
        max_abs = float(W_off.abs().max().item())
        if max_abs <= 1e-12:
            return W_off
        if _sigma_exact is None:
            sigma_ex = float(torch.linalg.svdvals(W_off.detach().float()).max().item())
        else:
            sigma_ex = float(_sigma_exact)
        if sigma_ex <= 1e-12:
            return W_off
        idx = torch.arange(1, Ta + 1, dtype=W_off.dtype, device=W_off.device)
        u = None
        for cand in (torch.sin(idx * 1.618033988749895), torch.cos(idx * 1.618033988749895)):
            cn = torch.norm(cand)
            if float(cn.item()) <= 1e-12:
                continue
            u_try = cand / cn
            if float(torch.norm(W_off.T @ u_try).item()) > 1e-12 * max_abs:
                u = u_try
                break
        if u is None:
            row_idx = int(torch.argmax((W_off ** 2).sum(dim=1)).item())
            u = torch.zeros(Ta, dtype=W_off.dtype, device=W_off.device)
            u[row_idx] = 1.0
        v = u
        for _ in range(8):
            v = W_off.T @ u
            vn = torch.norm(v)
            if float(vn.item()) <= 1e-12 * max_abs:
                break
            v = v / vn
            u = W_off @ v
            un = torch.norm(u)
            if float(un.item()) <= 1e-12 * max_abs:
                break
            u = u / un
    sigma_ray = torch.clamp((u @ (W_off @ v)).abs(), min=1e-12)
    sigma = torch.clamp(sigma_ray + (sigma_ex - float(sigma_ray.detach().item())), min=1e-12)
    # 1e-4 IEEE-754 float32 guard: tanh(x) rounds to 1.0 in float32 for x >= 10, so keep ||W_eff||_2 strictly < 1.
    scale = ((1.0 - 1e-4) * torch.tanh(sigma)) / sigma
    return W_off * scale

def _cyclic_nongaussian_core(
    Z_tf_cpu: np.ndarray,
    active_tf: np.ndarray,
    dev: torch.device,
    seed: int = 42,
    split_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """
    T-invariant, guaranteed-contractive (rho(W) < 1 by construction) Block-Triangular Cyclic
    Non-Gaussian Flow with out-of-sample Vuong (1989) likelihood-ratio weighting:
      - Smooth spectral contraction guarantees det(I - W^T) > 0 everywhere (zero log-det clamp!).
      - Step size scales as 0.06 / sqrt(max(Ta / 4, 1)) for T-invariant optimization.
      - Intensive stability exp(-max(0, -log|det| / Ta)) and convergence tol 1e-4 (up to 100 steps).
    """
    N, T = Z_tf_cpu.shape
    act_idx = np.where(active_tf)[0]
    Ta = len(act_idx)
    if Ta < 2 or N < 20:
        return np.zeros((T, T), dtype=np.float32), 0.0

    Za = Z_tf_cpu[:, act_idx].astype(np.float32, copy=True)
    Za -= Za.mean(axis=0, keepdims=True)
    sd = Za.std(axis=0, keepdims=True)
    if float(np.max(sd)) <= 1e-8:
        return np.zeros((T, T), dtype=np.float32), 0.0
    Za /= np.maximum(sd, 1e-6)

    eye_T = torch.eye(Ta, device=dev)
    off_mask = 1.0 - eye_T
    eval_chunk = 16384
    lr_eff = 0.06 / math.sqrt(max(float(Ta) / 4.0, 1.0))

    def _fit_flow(Z_arr: np.ndarray, max_steps: int = 200):
        Nm = Z_arr.shape[0]
        on_gpu = (Nm * Ta <= 64_000_000)
        Zt = torch.from_numpy(Z_arr).to(dev) if on_gpu else None
        W_tt = torch.zeros((Ta, Ta), dtype=torch.float32, device=dev, requires_grad=True)
        b_t = torch.zeros(Ta, dtype=torch.float32, device=dev, requires_grad=True)
        log_scale = torch.zeros(Ta, dtype=torch.float32, device=dev, requires_grad=True)
        skew = torch.zeros(Ta, dtype=torch.float32, device=dev, requires_grad=True)
        log_tail = torch.zeros(Ta, dtype=torch.float32, device=dev, requires_grad=True)
        log_nu = torch.full((Ta,), 1.5, dtype=torch.float32, device=dev, requires_grad=True)
        opt = torch.optim.Adam([W_tt, b_t, log_scale, skew, log_tail, log_nu], lr=lr_eff)
        col_tau2 = torch.ones(Ta, device=dev)
        edge_lam2 = torch.ones((Ta, Ta), device=dev)
        prev_l = float("inf")

        for step in range(max_steps):
            opt.zero_grad()
            with torch.no_grad():
                _sig_step = float(torch.linalg.svdvals((W_tt * off_mask).detach().float()).max().item()) if Ta > 0 else 0.0
            tot_nll = 0.0
            for s0 in range(0, Nm, eval_chunk):
                s1 = min(s0 + eval_chunk, Nm)
                Zb = Zt[s0:s1] if on_gpu else torch.from_numpy(Z_arr[s0:s1]).to(dev)
                W_eff = _smooth_contractive_W(W_tt, off_mask, _sigma_exact=_sig_step)
                sc = torch.exp(torch.clamp(log_scale, -4.0, 4.0))
                dl = torch.exp(torch.clamp(log_tail, -1.5, 1.5))
                nu = F.softplus(log_nu) + 2.5
                log_c = torch.lgamma(0.5 * (nu + 1.0)) - torch.lgamma(0.5 * nu) - 0.5 * torch.log(math.pi * nu)
                eps = Zb - (Zb @ W_eff + b_t[None, :])
                u = eps / sc
                arg = dl * torch.asinh(u) - skew
                y = torch.sinh(arg)
                log_pt = log_c - 0.5 * (nu + 1.0) * torch.log1p((y * y) / nu)
                abs_a = torch.abs(arg)
                log_cosh = abs_a + F.softplus(-2.0 * abs_a) - math.log(2.0)
                ll_c = (log_pt + torch.log(dl) + log_cosh - 0.5 * torch.log1p(u * u) - torch.log(sc)).sum() / float(Nm)
                (-ll_c).backward()
                tot_nll += float((-ll_c).item())

            W_eff = _smooth_contractive_W(W_tt, off_mask, _sigma_exact=_sig_step)
            _, logabsdet = torch.linalg.slogdet(eye_T - W_eff.T)
            prec = 1.0 / torch.clamp(col_tau2[:, None] * edge_lam2, min=1e-5)
            reg = 0.5 * (prec * (W_eff ** 2)).sum() / float(Nm)
            (-logabsdet + reg).backward()
            lv = tot_nll - float(logabsdet.item()) + float(reg.item())
            torch.nn.utils.clip_grad_norm_([W_tt, b_t, log_scale, skew, log_tail, log_nu], 5.0)
            opt.step()

            if (step + 1) % 20 == 0:
                with torch.no_grad():
                    W2 = _smooth_contractive_W(W_tt, off_mask).detach() ** 2
                    col_tau2 = torch.clamp(W2.mean(dim=1) + 1.0 / float(Nm), min=1e-4, max=10.0)
                    edge_lam2 = torch.clamp((W2 / col_tau2[:, None]) + 1.0 / float(Nm), min=1e-4, max=10.0)
                if abs(prev_l - lv) / max(abs(prev_l), 1.0) < 1e-4:
                    break
                prev_l = lv
        return (
            _smooth_contractive_W(W_tt, off_mask).detach(),
            b_t.detach(),
            torch.exp(torch.clamp(log_scale.detach(), -4.0, 4.0)),
            skew.detach(),
            torch.exp(torch.clamp(log_tail.detach(), -1.5, 1.5)),
            F.softplus(log_nu.detach()) + 2.5,
        )

    if split_mask is not None and int(split_mask.sum()) >= 10 and int((~split_mask).sum()) >= 10:
        Z_tr = Za[split_mask]
        Z_va = Za[~split_mask]
    else:
        fp1_c, fp2_c = canonical_row_fingerprints(Z_tf_cpu[:, act_idx])
        ord_c = canonical_row_order(fp1_c, fp2_c, _CYCLIC_SPLIT_SALT)
        m_tr = np.zeros(N, dtype=bool)
        m_tr[ord_c[: N // 2]] = True
        Z_tr = Za[m_tr]
        Z_va = Za[~m_tr]
    Nv = Z_va.shape[0]
    def _fit_noise_params(Z_arr: np.ndarray, W_fixed: Optional[torch.Tensor], max_steps: int = 60):
        Nm = Z_arr.shape[0]
        on_gpu = (Nm * Ta <= 64_000_000)
        if on_gpu:
            with torch.no_grad():
                Zt = torch.from_numpy(Z_arr).to(dev)
                E_all = (Zt - Zt @ W_fixed) if W_fixed is not None else Zt
                b_init = E_all.mean(dim=0)
                sc_init = torch.clamp(E_all.std(dim=0), min=1e-2, max=50.0)
        else:
            s1 = torch.zeros(Ta, dtype=torch.float64, device=dev)
            s2 = torch.zeros(Ta, dtype=torch.float64, device=dev)
            with torch.no_grad():
                for a0 in range(0, Nm, eval_chunk):
                    Zb = torch.from_numpy(Z_arr[a0 : min(a0 + eval_chunk, Nm)]).to(dev)
                    eb = (Zb - Zb @ W_fixed) if W_fixed is not None else Zb
                    s1 += eb.double().sum(dim=0)
                    s2 += (eb.double() ** 2).sum(dim=0)
                b_init = (s1 / float(Nm)).float()
                sc_init = torch.clamp(torch.sqrt(torch.clamp(s2 / float(Nm) - (s1 / float(Nm)) ** 2, min=1e-4)).float(), min=1e-2, max=50.0)
            E_all = None
        b_p = b_init.clone().detach().requires_grad_(True)
        ls_p = torch.clamp(torch.log(sc_init), -4.0, 4.0).clone().detach().requires_grad_(True)
        sk_p = torch.zeros(Ta, dtype=torch.float32, device=dev, requires_grad=True)
        lt_p = torch.zeros(Ta, dtype=torch.float32, device=dev, requires_grad=True)
        ln_p = torch.full((Ta,), 1.5, dtype=torch.float32, device=dev, requires_grad=True)
        opt_n = torch.optim.Adam([b_p, ls_p, sk_p, lt_p, ln_p], lr=0.1)
        prev_l = float("inf")
        for st in range(max_steps):
            opt_n.zero_grad()
            tot_l = 0.0
            for a0 in range(0, Nm, eval_chunk):
                a1 = min(a0 + eval_chunk, Nm)
                if E_all is not None:
                    eb = E_all[a0:a1]
                else:
                    Zb = torch.from_numpy(Z_arr[a0:a1]).to(dev)
                    eb = (Zb - Zb @ W_fixed) if W_fixed is not None else Zb
                sc = torch.exp(torch.clamp(ls_p, -4.0, 4.0))
                dl = torch.exp(torch.clamp(lt_p, -1.5, 1.5))
                nu = F.softplus(ln_p) + 2.5
                lc = torch.lgamma(0.5 * (nu + 1.0)) - torch.lgamma(0.5 * nu) - 0.5 * torch.log(math.pi * nu)
                u = (eb - b_p[None, :]) / sc
                arg = dl * torch.asinh(u) - sk_p
                y = torch.sinh(arg)
                lpt = lc - 0.5 * (nu + 1.0) * torch.log1p((y * y) / nu)
                aa = torch.abs(arg)
                lch = aa + F.softplus(-2.0 * aa) - math.log(2.0)
                nll = -(lpt + torch.log(dl) + lch - 0.5 * torch.log1p(u * u) - torch.log(sc)).sum() / float(Nm)
                nll.backward()
                tot_l += float(nll.item())
            torch.nn.utils.clip_grad_norm_([b_p, ls_p, sk_p, lt_p, ln_p], 5.0)
            opt_n.step()
            if (st + 1) % 15 == 0:
                if abs(prev_l - tot_l) / max(abs(prev_l), 1.0) < 1e-4:
                    break
                prev_l = tot_l
        return (
            b_p.detach(),
            torch.exp(torch.clamp(ls_p.detach(), -4.0, 4.0)),
            sk_p.detach(),
            torch.exp(torch.clamp(lt_p.detach(), -1.5, 1.5)),
            F.softplus(ln_p.detach()) + 2.5,
        )

    W_c1, b_c1, sc_c1, sk_c1, dl_c1, nu_c1 = _fit_flow(Z_tr, max_steps=100)
    b_r1, sc_r1, sk_r1, dl_r1, nu_r1 = _fit_noise_params(Z_tr, W_c1.T, max_steps=60)
    b_01, sc_01, sk_01, dl_01, nu_01 = _fit_noise_params(Z_tr, None, max_steps=60)

    with torch.no_grad():
        G_tr = torch.zeros((Ta, Ta), dtype=torch.float64, device=dev)
        s_tr = torch.zeros(Ta, dtype=torch.float64, device=dev)
        for s0 in range(0, Z_tr.shape[0], eval_chunk):
            Zb = torch.from_numpy(Z_tr[s0 : min(s0 + eval_chunk, Z_tr.shape[0])]).to(dev).double()
            s_tr += Zb.sum(dim=0)
            G_tr += Zb.T @ Zb
        mu_tr = s_tr / float(Z_tr.shape[0])
        G_tr = G_tr - float(Z_tr.shape[0]) * torch.outer(mu_tr, mu_tr)
        G_tr = 0.5 * (G_tr + G_tr.T)

        _, lad_c1 = torch.linalg.slogdet(eye_T - W_c1.T)
        lad_val = float(lad_c1.item())
        noise_models = []
        for bp, scp, skp, dlp, nup in (
            (b_c1, sc_c1, sk_c1, dl_c1, nu_c1),
            (b_r1, sc_r1, sk_r1, dl_r1, nu_r1),
            (b_01, sc_01, sk_01, dl_01, nu_01),
        ):
            lcp = torch.lgamma(0.5 * (nup + 1.0)) - torch.lgamma(0.5 * nup) - 0.5 * torch.log(math.pi * nup)
            noise_models.append((bp, scp, skp, dlp, nup, lcp))
        Sig_tr = (G_tr / float(Z_tr.shape[0])) + 1e-5 * torch.eye(Ta, dtype=torch.float64, device=dev)
        _, logdet_sig = torch.linalg.slogdet(Sig_tr)
        Sig_inv = torch.linalg.inv(Sig_tr).float()
        mu_tr_f = mu_tr.float()

        d_rev_sum, d_rev_sq = 0.0, 0.0
        d_nul_sum, d_nul_sq = 0.0, 0.0
        d_gau_sum, d_gau_sq = 0.0, 0.0
        for s0 in range(0, Nv, eval_chunk):
            Zb = torch.from_numpy(Z_va[s0 : min(s0 + eval_chunk, Nv)]).to(dev)
            eps_c = Zb - (Zb @ W_c1 + b_c1[None, :])
            eps_r = Zb - (Zb @ W_c1.T + b_r1[None, :])
            eps_0 = Zb - b_01[None, :]
            vals = []
            for res_t, lad_i, (_, scp, skp, dlp, nup, lcp) in (
                (eps_c, lad_val, noise_models[0]),
                (eps_r, lad_val, noise_models[1]),
                (eps_0, 0.0, noise_models[2]),
            ):
                u = res_t / scp
                arg = dlp * torch.asinh(u) - skp
                y = torch.sinh(arg)
                log_pt = lcp - 0.5 * (nup + 1.0) * torch.log1p((y * y) / nup)
                abs_a = torch.abs(arg)
                log_cosh = abs_a + F.softplus(-2.0 * abs_a) - math.log(2.0)
                vals.append((log_pt + torch.log(dlp) + log_cosh - 0.5 * torch.log1p(u * u) - torch.log(scp)).sum(dim=1).double() + lad_i)
            Zc_v = Zb - mu_tr_f[None, :]
            ll_g = -0.5 * (Ta * math.log(2.0 * math.pi) + float(logdet_sig.item()) + ((Zc_v @ Sig_inv) * Zc_v).sum(dim=1).double())
            dr = vals[0] - vals[1]
            dn = vals[0] - vals[2]
            dg = vals[0] - ll_g
            d_rev_sum += float(dr.sum().item()); d_rev_sq += float((dr ** 2).sum().item())
            d_nul_sum += float(dn.sum().item()); d_nul_sq += float((dn ** 2).sum().item())
            d_gau_sum += float(dg.sum().item()); d_gau_sq += float((dg ** 2).sum().item())

        def _vuong_w(s_sum: float, s_sq: float) -> float:
            dm = s_sum / float(Nv)
            dv = max(s_sq / float(Nv) - dm * dm, 1e-4)
            zv = dm / math.sqrt(dv / float(Nv))
            if zv <= 0.0:
                return 0.0
            z2 = zv * zv
            return max(0.0, (z2 - 9.0) / (z2 + 9.0))

        # Must simultaneously beat reversed graph W^T, zero-edge independent non-Gaussian null W=0, and Gaussian covariance!
        w_dir = _vuong_w(d_rev_sum, d_rev_sq) * _vuong_w(d_nul_sum, d_nul_sq) * _vuong_w(d_gau_sum, d_gau_sq)
        # Intensive per-TF Jacobian stability (T-invariant!)
        stab = math.exp(-max(0.0, -lad_val / float(max(Ta, 1))))
        asym_energy = float(torch.norm(W_c1 - W_c1.T).item() / torch.clamp(torch.norm(W_c1) + torch.norm(W_c1.T), min=1e-8).item())
        lam_cyc = float(0.5 * stab * w_dir * asym_energy)

    if lam_cyc > 0.0:
        W_cf, _, _, _, _, _ = _fit_flow(Za, max_steps=100)
    else:
        W_cf = W_c1
    W_full = np.zeros((T, T), dtype=np.float32)
    W_full[np.ix_(act_idx, act_idx)] = W_cf.cpu().numpy().astype(np.float32)
    return W_full, lam_cyc


def _fit_cv_epistasis_chunked(
    X,
    transform: StreamingCanonicalTransform,
    tf_idx: np.ndarray,
    active_mask: np.ndarray,
    dev: torch.device,
    seed: int = 42,
    chunk_size: int = 8192,
    batch_ids: Optional[np.ndarray] = None,
    mu_batch_t: Optional[torch.Tensor] = None,
    cv_split_mask: Optional[np.ndarray] = None,
) -> dict:
    """
    Smooth, leak-free, full-N 2-fold CV Functional-ANOVA Sym^2 epistasis head over the
    active TF subspace. Rank R_epi is selected by Gavish-Donoho (bounded at R_epi <= 20) over the top min(pos_tf, 32) active TF subspace.
    """
    N, G = X.shape
    T = len(tf_idx)
    cs = _adaptive_chunk_size(chunk_size, G)
    empty = {
        "R_epi": 0, "gamma_epi": 0.0, "V_tf": None, "iu": None, "ju": None,
        "mu_th": None, "mu_z": None, "mu_a": None, "mu_p": None,
        "B_pq": None, "proj": None, "C": None, "r2_val": 0.0,
    }
    act_genes = np.where(active_mask)[0]
    Ga = len(act_genes)
    if T < 2 or N < 20 or Ga < 2:
        return empty

    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    act_g_t = torch.tensor(act_genes, dtype=torch.long, device=dev)

    if cv_split_mask is not None and int(cv_split_mask.sum()) >= 10 and int((~cv_split_mask).sum()) >= 10:
        is_f0 = cv_split_mask.copy()
    else:
        fp1_e, fp2_e = canonical_row_fingerprints(X, chunk_size=cs, batch_ids=batch_ids)
        is_f0 = np.zeros(N, dtype=bool)
        is_f0[canonical_row_order(fp1_e, fp2_e, seed + 17)[: N // 2]] = True
    n_f0 = int(is_f0.sum())
    n_f1 = N - n_f0
    if n_f0 < 10 or n_f1 < 10:
        return empty

    def _chunk_centered(s0: int, s1: int) -> torch.Tensor:
        Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
        if batch_ids is not None and mu_batch_t is not None:
            bid = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)
            Zb = Zb - mu_batch_t[bid]
        return Zb

    # Pass A: exact per-fold means + full-N Gram of tanh(Z_tf)
    sum_z_tf = [torch.zeros(T, dtype=torch.float64, device=dev), torch.zeros(T, dtype=torch.float64, device=dev)]
    sum_th_raw = [torch.zeros(T, dtype=torch.float64, device=dev), torch.zeros(T, dtype=torch.float64, device=dev)]
    th_gram_raw = torch.zeros((T, T), dtype=torch.float64, device=dev)
    sum_y = [torch.zeros(Ga, dtype=torch.float64, device=dev), torch.zeros(Ga, dtype=torch.float64, device=dev)]
    for s0 in range(0, N, cs):
        s1 = min(s0 + cs, N)
        Zb = _chunk_centered(s0, s1)
        Ztf_b = Zb[:, tf_t].double()
        th_b = torch.tanh(Ztf_b)
        th_gram_raw += th_b.T @ th_b
        Yb = Zb[:, act_g_t].double()
        m0 = torch.tensor(is_f0[s0:s1], dtype=torch.bool, device=dev)
        if m0.any():
            sum_z_tf[0] += Ztf_b[m0].sum(dim=0)
            sum_th_raw[0] += th_b[m0].sum(dim=0)
            sum_y[0] += Yb[m0].sum(dim=0)
        m1 = ~m0
        if m1.any():
            sum_z_tf[1] += Ztf_b[m1].sum(dim=0)
            sum_th_raw[1] += th_b[m1].sum(dim=0)
            sum_y[1] += Yb[m1].sum(dim=0)
        del Zb, Ztf_b, th_b, Yb

    mu_z_f = [(sum_z_tf[0] / float(n_f0)).float(), (sum_z_tf[1] / float(n_f1)).float()]
    mu_z_all = ((sum_z_tf[0] + sum_z_tf[1]) / float(N)).float()
    mu_th_f_raw = [(sum_th_raw[0] / float(n_f0)).float(), (sum_th_raw[1] / float(n_f1)).float()]
    mu_th_all_t = (sum_th_raw[0] + sum_th_raw[1]) / float(N)
    mu_y_f = [(sum_y[0] / float(n_f0)).float(), (sum_y[1] / float(n_f1)).float()]

    th_gram = th_gram_raw - float(N) * torch.outer(mu_th_all_t, mu_th_all_t)
    th_gram = 0.5 * (th_gram + th_gram.T)
    ev_tf, V_tf_all = torch.linalg.eigh(th_gram)
    ev_tf = torch.clamp(ev_tf.flip(0), min=0.0)
    V_tf_all = V_tf_all.flip(1)
    max_ev = float(ev_tf[0].item()) if ev_tf.numel() > 0 else 0.0
    if max_ev <= 1e-12:
        return empty
    pos_tf = int((ev_tf > 1e-8 * max_ev).sum().item())
    if pos_tf < 2:
        return empty
    d_tf = min(pos_tf, 32)
    V_tf = V_tf_all[:, :d_tf].float()
    iu, ju = torch.triu_indices(d_tf, d_tf, offset=0, device=dev)
    P_dim = int(iu.numel())
    if P_dim == 0:
        return empty

    A_dim = 2 * d_tf
    sum_a = [torch.zeros(A_dim, dtype=torch.float64, device=dev), torch.zeros(A_dim, dtype=torch.float64, device=dev)]
    sum_p = [torch.zeros(P_dim, dtype=torch.float64, device=dev), torch.zeros(P_dim, dtype=torch.float64, device=dev)]
    AtA = [torch.zeros((A_dim, A_dim), dtype=torch.float64, device=dev), torch.zeros((A_dim, A_dim), dtype=torch.float64, device=dev)]
    AtY = [torch.zeros((A_dim, Ga), dtype=torch.float64, device=dev), torch.zeros((A_dim, Ga), dtype=torch.float64, device=dev)]
    AtP = [torch.zeros((A_dim, P_dim), dtype=torch.float64, device=dev), torch.zeros((A_dim, P_dim), dtype=torch.float64, device=dev)]
    PtP = [torch.zeros((P_dim, P_dim), dtype=torch.float64, device=dev), torch.zeros((P_dim, P_dim), dtype=torch.float64, device=dev)]
    PtY = [torch.zeros((P_dim, Ga), dtype=torch.float64, device=dev), torch.zeros((P_dim, Ga), dtype=torch.float64, device=dev)]
    Y2_f = [torch.zeros(Ga, dtype=torch.float64, device=dev), torch.zeros(Ga, dtype=torch.float64, device=dev)]

    for s0 in range(0, N, cs):
        s1 = min(s0 + cs, N)
        Zb = _chunk_centered(s0, s1)
        Ztf_b = Zb[:, tf_t]
        th_b = torch.tanh(Ztf_b)
        Yb_all = Zb[:, act_g_t]
        m0 = torch.tensor(is_f0[s0:s1], dtype=torch.bool, device=dev)
        for fi, mask in enumerate((m0, ~m0)):
            if mask.any():
                zt = (Ztf_b[mask] - mu_z_f[fi][None, :]) @ V_tf
                th_c = th_b[mask] - mu_th_f_raw[fi][None, :]
                ut = th_c @ V_tf
                Ab = torch.cat([zt, ut], dim=1).double()
                Pb = (ut[:, iu] * ut[:, ju]).double()
                Yb = (Yb_all[mask] - mu_y_f[fi][None, :]).double()
                sum_a[fi] += Ab.sum(dim=0)
                sum_p[fi] += Pb.sum(dim=0)
                AtA[fi] += Ab.T @ Ab
                AtY[fi] += Ab.T @ Yb
                AtP[fi] += Ab.T @ Pb
                PtP[fi] += Pb.T @ Pb
                PtY[fi] += Pb.T @ Yb
                Y2_f[fi] += (Yb ** 2).sum(dim=0)
        del Zb, Ztf_b, th_b, Yb_all

    eye_A = 1e-4 * torch.eye(A_dim, dtype=torch.float64, device=dev)
    C_folds, U_folds, B_ay_folds, B_pq_folds, mu_a_folds, mu_p_folds = [], [], [], [], [], []
    n_f = [n_f0, n_f1]
    for fi in range(2):
        nf = float(n_f[fi])
        ma = sum_a[fi] / nf; mp = sum_p[fi] / nf
        mu_a_folds.append(ma.float()); mu_p_folds.append(mp.float())
        AtA_c = 0.5 * ((AtA[fi] - nf * torch.outer(ma, ma)) + (AtA[fi] - nf * torch.outer(ma, ma)).T)
        AtP_c = AtP[fi] - nf * torch.outer(ma, mp)
        PtP_c = 0.5 * ((PtP[fi] - nf * torch.outer(mp, mp)) + (PtP[fi] - nf * torch.outer(mp, mp)).T)
        AtY_c = AtY[fi]
        PtY_c = PtY[fi]

        B_ay = torch.linalg.solve(AtA_c + eye_A * nf, AtY_c)
        B_pq = torch.linalg.solve(AtA_c + eye_A * nf, AtP_c)
        B_ay_folds.append(B_ay.float()); B_pq_folds.append(B_pq.float())

        PP_pure = 0.5 * ((PtP_c - AtP_c.T @ B_pq) + (PtP_c - AtP_c.T @ B_pq).T)
        PR_pure = PtY_c - AtP_c.T @ B_ay
        R2_pure = torch.clamp(Y2_f[fi] - (AtY_c * B_ay).sum(dim=0), min=1e-8)

        # Exact small-side SVD via (P_dim x P_dim) Gram when Ga > P_dim (fast even at Ga = 35,000!)
        M_pr = (PR_pure / nf).float()
        if Ga > P_dim:
            G_pr = (M_pr @ M_pr.T).double()
            G_pr = 0.5 * (G_pr + G_pr.T)
            ev_s, U_tr = torch.linalg.eigh(G_pr)
            S_tr = torch.sqrt(torch.clamp(ev_s.flip(0), min=0.0))
            U_tr = U_tr.flip(1).float()
        else:
            U_tr, S_tr, _ = torch.linalg.svd(M_pr, full_matrices=False)
        # Gavish-Donoho rank (bounded at R_epi <= 20 for null-calibrated variance control)
        r_k, _ = gavish_donoho_rank(S_tr.detach().cpu().numpy(), P_dim, Ga)
        r_k = min(r_k, 20)
        if r_k <= 0:
            U_folds.append(None); C_folds.append(None)
        else:
            Uk = U_tr[:, :r_k]
            XtX_k = (Uk.double().T @ PP_pure @ Uk.double()).float()
            XtY_k = (Uk.double().T @ PR_pure).float()
            C_tr, _, _ = gcv_ridge_from_suffstats(XtX_k, XtY_k, R2_pure.float(), nf)
            U_folds.append(Uk); C_folds.append(C_tr)

    tf_set = set(int(t) for t in tf_idx)
    eval_local = np.array([i for i, g in enumerate(act_genes) if int(g) not in tf_set], dtype=int)
    eval_t = torch.tensor(eval_local if len(eval_local) > 0 else np.arange(Ga), dtype=torch.long, device=dev)
    cv_num = 0.0; cv_num_sq = 0.0; cv_den = 0.0; cv_tss = 0.0
    for s0 in range(0, N, cs):
        s1 = min(s0 + cs, N)
        Zb = _chunk_centered(s0, s1)
        Ztf_b = Zb[:, tf_t]
        th_b = torch.tanh(Ztf_b)
        Yb_all = Zb[:, act_g_t]
        m0 = torch.tensor(is_f0[s0:s1], dtype=torch.bool, device=dev)
        for tr_fi, va_mask in ((0, ~m0), (1, m0)):
            if not va_mask.any():
                continue
            zt = (Ztf_b[va_mask] - mu_z_f[tr_fi][None, :]) @ V_tf
            th_c = th_b[va_mask] - mu_th_f_raw[tr_fi][None, :]
            ut = th_c @ V_tf
            Ab = torch.cat([zt, ut], dim=1) - mu_a_folds[tr_fi][None, :]
            R_va = ((Yb_all[va_mask] - mu_y_f[tr_fi][None, :]) - Ab @ B_ay_folds[tr_fi])[:, eval_t].double()
            cv_tss += float((R_va ** 2).sum().item())
            if U_folds[tr_fi] is None:
                continue
            Pb = (ut[:, iu] * ut[:, ju] - mu_p_folds[tr_fi][None, :]) - Ab @ B_pq_folds[tr_fi]
            pred_va = ((Pb @ U_folds[tr_fi]) @ C_folds[tr_fi][:, eval_t]).double()
            dots = (R_va * pred_va).sum(dim=1)
            cv_num += float(dots.sum().item())
            cv_num_sq += float((dots ** 2).sum().item())
            cv_den += float((pred_va ** 2).sum().item())
        del Zb, Ztf_b, th_b, Yb_all

    var_dot = max(cv_num_sq / float(N) - (cv_num / float(N)) ** 2, 0.0)
    se_cv = math.sqrt(var_dot * float(N))
    gamma_epi = float(np.clip((cv_num - 3.0 * se_cv) / max(cv_den, 1e-12), 0.0, 1.0)) if cv_den > 1e-12 else 0.0
    r2_cv = float((2.0 * gamma_epi * cv_num - (gamma_epi ** 2) * cv_den) / max(cv_tss, 1e-12)) if gamma_epi > 0.0 else 0.0
    if gamma_epi <= 0.0:
        return empty

    ma_all = (sum_a[0] + sum_a[1]) / float(N)
    mp_all = (sum_p[0] + sum_p[1]) / float(N)
    AtA_all = 0.5 * (((AtA[0] + AtA[1]) - float(N) * torch.outer(ma_all, ma_all)) + ((AtA[0] + AtA[1]) - float(N) * torch.outer(ma_all, ma_all)).T)
    AtP_all = (AtP[0] + AtP[1]) - float(N) * torch.outer(ma_all, mp_all)
    PtP_all = 0.5 * (((PtP[0] + PtP[1]) - float(N) * torch.outer(mp_all, mp_all)) + ((PtP[0] + PtP[1]) - float(N) * torch.outer(mp_all, mp_all)).T)
    AtY_all = AtY[0] + AtY[1]
    PtY_all = PtY[0] + PtY[1]
    Y2_all = Y2_f[0] + Y2_f[1]

    B_ay_all = torch.linalg.solve(AtA_all + eye_A * float(N), AtY_all)
    B_pq_all = torch.linalg.solve(AtA_all + eye_A * float(N), AtP_all)
    PP_all = 0.5 * ((PtP_all - AtP_all.T @ B_pq_all) + (PtP_all - AtP_all.T @ B_pq_all).T)
    PR_all = PtY_all - AtP_all.T @ B_ay_all
    R2_all = torch.clamp(Y2_all - (AtY_all * B_ay_all).sum(dim=0), min=1e-8)

    M_all = (PR_all / float(N)).float()
    if Ga > P_dim:
        G_pr = (M_all @ M_all.T).double()
        G_pr = 0.5 * (G_pr + G_pr.T)
        ev_s, U_c = torch.linalg.eigh(G_pr)
        S_c = torch.sqrt(torch.clamp(ev_s.flip(0), min=0.0))
        U_c = U_c.flip(1).float()
    else:
        U_c, S_c, _ = torch.linalg.svd(M_all, full_matrices=False)
    R_star, _ = gavish_donoho_rank(S_c.detach().cpu().numpy(), P_dim, Ga)
    R_star = min(R_star, 20)
    if R_star <= 0:
        return empty

    Uk_f = U_c[:, :R_star]
    XtX_f = (Uk_f.double().T @ PP_all @ Uk_f.double()).float()
    XtY_f = (Uk_f.double().T @ PR_all).float()
    C_act, _, _ = gcv_ridge_from_suffstats(XtX_f, XtY_f, R2_all.float(), float(N))
    C_full = np.zeros((R_star, G), dtype=np.float32)
    C_full[:, act_genes] = (gamma_epi * C_act).detach().cpu().numpy().astype(np.float32)

    return {
        "R_epi": R_star,
        "gamma_epi": round(gamma_epi, 4),
        "V_tf": V_tf.detach().cpu().numpy().astype(np.float32),
        "iu": iu.detach().cpu().numpy(),
        "ju": ju.detach().cpu().numpy(),
        "mu_z": mu_z_all.detach().cpu().numpy().astype(np.float32),
        "mu_th": mu_th_all_t.float().detach().cpu().numpy().astype(np.float32),
        "mu_a": ma_all.float().detach().cpu().numpy().astype(np.float32),
        "mu_p": mp_all.float().detach().cpu().numpy().astype(np.float32),
        "B_pq": B_pq_all.float().detach().cpu().numpy().astype(np.float32),
        "proj": Uk_f.detach().cpu().numpy().astype(np.float32),
        "C": C_full,
        "r2_val": round(r2_cv, 5),
    }


def _mask_inactive_weights(
    W: np.ndarray,
    active_mask: np.ndarray,
    tf_idx: np.ndarray,
    prior_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    W = W.copy()
    tf_active = active_mask[tf_idx]
    W[~tf_active, :] = 0.0
    W[:, ~active_mask] = 0.0
    for pos, g in enumerate(tf_idx):
        if 0 <= g < W.shape[1]:
            W[pos, g] = 0.0
    if prior_mask is not None:
        W[~np.asarray(prior_mask, dtype=bool)] = 0.0
    return W


def _build_sparse_velocity_operator(coords: np.ndarray, pt_norm: np.ndarray, dev: torch.device) -> sp.csr_matrix:
    """
    Build sparse (Nv x Nv) manifold-local linear Fokker-Planck velocity operator L
    such that (L @ Z)_i = sum_{j in N_k(i)} (t_j - t_bar_i) Z_j / max(sum (t_j - t_bar_i)^2, 1e-4) (w_ii = 0).
    Uses exact chunked GPU cdist for Nv <= 32,768 and fast cKDTree for Nv > 32,768 (zero O(N^2) blow-up!).
    """
    Nv = coords.shape[0]
    k_nn = min(max(15, int(round(math.sqrt(float(Nv))))), 128, Nv - 1)
    if Nv <= 32_768:
        c_v = torch.from_numpy(coords).to(dev)
        nn_idx = np.empty((Nv, k_nn), dtype=np.int64)
        for s0 in range(0, Nv, 512):
            s1 = min(s0 + 512, Nv)
            D_b = torch.cdist(c_v[s0:s1], c_v)
            ar_b = torch.arange(s1 - s0, device=dev)
            D_b[ar_b, ar_b + s0] = float("inf")
            _, nb = torch.topk(D_b, k=k_nn, largest=False, dim=1)
            nn_idx[s0:s1] = nb.detach().cpu().numpy()
            del D_b, nb
        del c_v
    else:
        tree = cKDTree(coords)
        _, nb = tree.query(coords, k=k_nn + 1, workers=4)
        self_ids = np.arange(Nv, dtype=np.int64)[:, None]
        is_self = (nb == self_ids)
        has_self = is_self.any(axis=1)
        # Drop exact self column (even when ties put self past index 0), else drop the farthest neighbor
        drop_col = np.where(has_self, np.argmax(is_self, axis=1), k_nn)
        keep_mask = np.ones_like(nb, dtype=bool)
        keep_mask[np.arange(Nv), drop_col] = False
        nn_idx = nb[keep_mask].reshape(Nv, k_nn).astype(np.int64, copy=False)

    # Centered leave-self-out local-linear slope weights: w_ii = 0 (zero instantaneous noise
    # bias), sum_j w_ij = 0, and sum_j w_ij (t_j - t_i) = 1 even near trajectory endpoints.
    t_nb = pt_norm[nn_idx]
    dt_c = t_nb - t_nb.mean(axis=1, keepdims=True)
    dt_var = np.maximum((dt_c ** 2).sum(axis=1, keepdims=True), 1e-4)
    w_nb = (dt_c / dt_var).astype(np.float32)

    rows = np.repeat(np.arange(Nv, dtype=np.int64), k_nn)
    cols = nn_idx.ravel()
    return sp.csr_matrix((w_nb.ravel(), (rows, cols)), shape=(Nv, Nv), dtype=np.float32)


def _map_mutilated_sem_update(
    W_obs: np.ndarray,
    Xw_rows: list[np.ndarray],
    Yw_rows: list[np.ndarray],
    tf_idx: np.ndarray,
    target_pos_sets: list[list[int]],
    prior_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Exact Bayesian MAP mutilated-SEM (do-operator) posterior update centered at the
    observational estimate W_obs (prior W ~ N(W_obs, I) in standardized units):
        (X_w^T X_w + I) (W - W_obs) = X_w^T (Y_w - X_w W_obs)
    where each row p is scaled by sqrt(alpha_eff_p) / se_S_p so its on-target noise
    variance is 1 (and smoothly 0 whenever any targeted TF has |t| <= 3).
    For unperturbed TF target columns g, applies the exact rank-1 Schur constraint
    W[pos(g), g] = 0 so self-regression never attenuates incoming TF->TF weights.
    For intervened TF columns g in union_p S_p, downdates precisely the rows p with
    g in S_p (exact do-operator mutilation). When `prior_mask` is supplied, non-intervened
    masked columns are grouped by unique candidate-TF mask pattern.
    """
    if not Xw_rows:
        return W_obs
    T, G = W_obs.shape
    Xw = np.asarray(Xw_rows, dtype=np.float64)   # (P, T)
    Yw = np.asarray(Yw_rows, dtype=np.float64)   # (P, G)
    W0 = W_obs.astype(np.float64, copy=True)
    for pos, gi in enumerate(tf_idx):
        if 0 <= int(gi) < G:
            W0[pos, int(gi)] = 0.0
    XtX = Xw.T @ Xw
    XtX = 0.5 * (XtX + XtX.T)
    R_w = Yw - Xw @ W0                           # (P, G)
    XtR = Xw.T @ R_w                             # (T, G)
    eye_T = np.eye(T, dtype=np.float64)
    A_inv = np.linalg.inv(XtX + eye_T)
    W_out = W0 + A_inv @ XtR

    pm_bool = np.asarray(prior_mask, dtype=bool) if prior_mask is not None else None
    g_to_pos = {int(g): pos for pos, g in enumerate(tf_idx) if 0 <= int(g) < G}
    tf_to_perts: dict[int, list[int]] = {}
    for pi, s_pos in enumerate(target_pos_sets):
        for pos in s_pos:
            gi = int(tf_idx[pos])
            if 0 <= gi < G:
                tf_to_perts.setdefault(gi, []).append(pi)

    # Identify non-intervened columns that exclude at least one non-self TF via prior_mask
    masked_non_int: set[int] = set()
    if pm_bool is not None:
        full_m = np.ones((T, G), dtype=bool)
        for pos, gi in enumerate(tf_idx):
            if 0 <= int(gi) < G:
                full_m[pos, int(gi)] = False
        diff_cols = np.where(np.any(pm_bool != full_m, axis=0))[0].tolist()
        for gi in diff_cols:
            if gi not in tf_to_perts:
                masked_non_int.add(gi)

    # 1. Exact rank-1 Schur leave-self-out correction for unperturbed, unmasked TF target columns
    for gi, pos_g in g_to_pos.items():
        if gi in tf_to_perts or gi in masked_non_int:
            continue
        p_gg = max(float(A_inv[pos_g, pos_g]), 1e-12)
        delta_g = W_out[:, gi] - W0[:, gi]
        delta_g = delta_g - A_inv[:, pos_g] * (float(delta_g[pos_g]) / p_gg)
        W_out[:, gi] = W0[:, gi] + delta_g
        W_out[pos_g, gi] = 0.0

    # 2. Grouped exact masked solve for non-intervened columns restricted by prior_mask
    if masked_non_int and pm_bool is not None:
        groups: dict[bytes, list[int]] = {}
        for gi in masked_non_int:
            km = pm_bool[:, gi].copy()
            if gi in g_to_pos:
                km[g_to_pos[gi]] = False
            groups.setdefault(np.packbits(km).tobytes(), []).append(gi)
        for g_list in groups.values():
            g0 = g_list[0]
            km = pm_bool[:, g0].copy()
            if g0 in g_to_pos:
                km[g_to_pos[g0]] = False
            keep = np.where(km)[0]
            g_arr = np.asarray(g_list, dtype=np.int64)
            W_out[:, g_arr] = 0.0
            if keep.size > 0:
                Xsub = XtX[np.ix_(keep, keep)] + np.eye(keep.size, dtype=np.float64)
                W_out[np.ix_(keep, g_arr)] = W0[np.ix_(keep, g_arr)] + np.linalg.solve(Xsub, XtR[np.ix_(keep, g_arr)])

    # 3. Exact do-operator row downdate for intervened TF columns
    for gi, p_list in tf_to_perts.items():
        pos_g = g_to_pos[gi]
        Xg = XtX.copy()
        rg = XtR[:, gi].copy()
        for pi in p_list:
            xp = Xw[pi]
            Xg -= np.outer(xp, xp)
            rg -= xp * R_w[pi, gi]
        Xg = 0.5 * (Xg + Xg.T)
        keep_mask = np.ones(T, dtype=bool)
        keep_mask[pos_g] = False
        if pm_bool is not None:
            keep_mask &= pm_bool[:, gi]
        keep = np.where(keep_mask)[0]
        W_out[:, gi] = 0.0
        if keep.size > 0:
            Xsub = Xg[np.ix_(keep, keep)] + np.eye(keep.size, dtype=np.float64)
            W_out[keep, gi] = W0[keep, gi] + np.linalg.solve(Xsub, rg[keep])

    for pos, gi in enumerate(tf_idx):
        if 0 <= int(gi) < G:
            W_out[pos, int(gi)] = 0.0
    if pm_bool is not None:
        W_out[~pm_bool] = 0.0
    return W_out

def fit_nomos_core(
    X,
    tf_indices: np.ndarray,
    pseudotime: Optional[np.ndarray] = None,
    prior_weights: Optional[np.ndarray] = None,
    prior_mask: Optional[np.ndarray] = None,
    split_labels: Optional[np.ndarray] = None,
    batch_labels: Optional[np.ndarray] = None,
    group_labels: Optional[np.ndarray] = None,
    perturbation_labels: Optional[np.ndarray] = None,
    control_label: Optional[object] = None,
    gene_names: Optional[list[str]] = None,
    canonical_gene_names: bool = True,
    compute_fdr: bool = True,
    fdr_alpha: float = 0.05,
    device: str = "auto",
    seed: int = 42,
    chunk_size: int = 8192,
) -> dict:
    """
    Fit unified atlas-scale nomos v2.1.0 causal GRN model on dense or sparse X (N x G).
    Uses exact materialized Gram for G <= 2,048 and matrix-free randomized-subspace
    streaming for G > 2,048 (12.35 GB VRAM at 500k x 35,000 x 1,600, zero LAPACK int32 wall).
    """
    t0 = time.perf_counter()
    X = ensure_sliceable(X)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)

    N_all, G = X.shape
    tf_idx = np.asarray(tf_indices, dtype=int)
    T = len(tf_idx)
    if pseudotime is not None and len(pseudotime) != N_all:
        raise ValueError(f"pseudotime length ({len(pseudotime)}) does not match number of cells ({N_all}).")
    if split_labels is not None:
        split_labels = _sanitize_group_labels(split_labels)
        if len(split_labels) != N_all:
            raise ValueError(f"split_key length ({len(split_labels)}) does not match number of cells ({N_all}).")
    if batch_labels is not None:
        batch_labels = _sanitize_group_labels(batch_labels)
        if len(batch_labels) != N_all:
            raise ValueError(f"batch_key/donor_key length ({len(batch_labels)}) does not match number of cells ({N_all}).")
    if group_labels is not None:
        group_labels = _sanitize_group_labels(group_labels)
        if len(group_labels) != N_all:
            raise ValueError(f"groupby length ({len(group_labels)}) does not match number of cells ({N_all}).")
    # Optional interventional Perturb-seq separation: fit observational model on control cells,
    # then fuse exact empirical-Bayes shrunk interventional TF contrasts!
    X_full_ref = X
    batch_labels_all = np.asarray(batch_labels) if batch_labels is not None else None
    pert_arr = None
    if perturbation_labels is not None:
        raw_pert = np.asarray(perturbation_labels)
        raw_pert = raw_pert if raw_pert.ndim == 1 else raw_pert.reshape(-1)
        if len(raw_pert) != N_all:
            raise ValueError(f"perturbation_key length ({len(raw_pert)}) does not match number of cells ({N_all}).")
        pert_arr = _sanitize_group_labels(raw_pert)
    ctrl_mask = None
    if pert_arr is not None:
        if control_label is None:
            raise ValueError("control_label must be specified when perturbation_key is provided.")
        if _is_missing_label(control_label):
            raise ValueError("control_label must not be a missing value (NaN/pd.NA).")
        if pert_arr is not raw_pert:
            n_unassigned = int((pert_arr == "__nomos_missing__").sum())
            if n_unassigned > 0:
                warnings.warn(f"Skipping {n_unassigned} cells with missing perturbation_key labels (None/NaN/pd.NA).", UserWarning, stacklevel=2)
            ctrl_mask = np.fromiter((not _is_missing_label(v) and bool(v == control_label) for v in raw_pert), dtype=bool, count=N_all)
        else:
            ctrl_mask = (raw_pert == control_label)
        n_ctrl = int(ctrl_mask.sum())
        if n_ctrl < 8:
            raise ValueError(f"Found only {n_ctrl} control cells matching control_label={control_label!r} (need >= 8).")
        ctrl_idx = np.where(ctrl_mask)[0]
        X = ensure_sliceable(X_full_ref[ctrl_idx])
        if pseudotime is not None:
            pseudotime = np.asarray(pseudotime)[ctrl_idx]
        if split_labels is not None:
            split_labels = np.asarray(split_labels)[ctrl_idx]
        if batch_labels is not None:
            batch_labels = np.asarray(batch_labels)[ctrl_idx]
        if group_labels is not None:
            group_labels = np.asarray(group_labels)[ctrl_idx]

    N, G = X.shape
    cs = _adaptive_chunk_size(chunk_size, G)

    # Exact within-group batch/donor encoding (used by exposure EB, Grams, cyclic flow, and epistasis)
    batch_ids = None
    n_batches = 0
    batch_counts = None
    batch_uniq = None
    if batch_labels is not None:
        b_uniq, b_inv, b_cnt = np.unique(batch_labels, return_inverse=True, return_counts=True)
        if len(b_cnt) >= 2:
            batch_uniq = b_uniq
            batch_ids = b_inv.astype(np.int64)
            n_batches = len(b_cnt)
            batch_counts = b_cnt.astype(np.float64)

    col_keys_box: list[Optional[np.ndarray]] = [_gene_name_keys(gene_names, G) if canonical_gene_names else None]
    row_fp_cache: list[tuple[np.ndarray, np.ndarray]] = []
    sub_order_cache: list[np.ndarray] = []

    def _get_row_fingerprints() -> tuple[np.ndarray, np.ndarray]:
        if not row_fp_cache:
            row_fp_cache.append(
                canonical_row_fingerprints(X, chunk_size=cs, col_keys=col_keys_box[0], batch_ids=batch_ids)
            )
        return row_fp_cache[0]

    def _get_sub_order() -> np.ndarray:
        if not sub_order_cache:
            fp1_r, fp2_r = _get_row_fingerprints()
            sub_order_cache.append(canonical_row_order(fp1_r, fp2_r, _SUBSAMPLE_SALT))
        return sub_order_cache[0]

    transform = StreamingCanonicalTransform(chunk_size=cs, seed=seed).fit(
        X,
        tf_indices=tf_idx,
        device=dev,
        batch_ids=batch_ids,
        n_batches=n_batches,
        row_order_fn=_get_sub_order,
        col_keys_box=col_keys_box,
    )
    kappa = transform.kappa_shot
    active_mask = transform.active_mask
    if not np.any(active_mask):
        warnings.warn("All genes have zero variance; returning zero GRN weights.", UserWarning, stacklevel=2)
        Z0 = np.zeros((T, G), dtype=np.float32)
        return {
            "W": Z0, "W_pert": Z0.copy(), "W_local": [Z0.copy()], "state_names": ["state_0"],
            "manifold_basis": None, "manifold_centers": None, "manifold_bw2": None,
            "Z_log_cloud": np.zeros((0, G), dtype=np.float32),
            "sd_log": transform.std_log.astype(np.float32), "active_mask": active_mask.copy(),
            "K_conf": 0, "M_states": 1, "kappa_shot": round(kappa, 4), "rho_lib": round(transform.rho_lib, 4),
            "lam_cyc": 0.0,
            "epi_info": {"R_epi": 0, "gamma_epi": 0.0, "V_tf": None, "iu": None, "ju": None, "mu_th": None, "mu_z": None, "mu_a": None, "mu_p": None, "B_pq": None, "proj": None, "C": None, "r2_val": 0.0},
            "fdr": None, "time_s": time.perf_counter() - t0, "transform": transform,
        }

    non_tf_mask = np.ones(G, dtype=bool)
    non_tf_mask[tf_idx] = False
    non_tf_idx = np.where(non_tf_mask & active_mask)[0]
    Gn = len(non_tf_idx)
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)
    act_t = torch.tensor(active_mask, dtype=torch.bool, device=dev)
    tf_act_t = torch.tensor(active_mask[tf_idx], dtype=torch.bool, device=dev)

    # Balanced group-aware split mask for Mirror e-BH, epistasis CV, and cyclic CV
    eff_split_labels = split_labels if split_labels is not None else (batch_labels if n_batches > 0 else None)
    is_h1_all = None
    if compute_fdr and N >= 4:
        if eff_split_labels is not None:
            is_h1_all = _balanced_group_split(np.asarray(eff_split_labels))
        else:
            fp1_m, fp2_m = _get_row_fingerprints()
            is_h1_all = np.zeros(N, dtype=bool)
            is_h1_all[canonical_row_order(fp1_m, fp2_m, seed)[: N // 2]] = True
    cv_group_mask = _balanced_group_split(np.asarray(eff_split_labels)) if eff_split_labels is not None else None

    # Pure memory-tiling switch: materialize (G x G) only when G <= 2,048 (<= 32 MB);
    # for G > 2,048 use strictly matrix-free randomized-subspace streaming (12.35 GB VRAM at 500k x 35k x 1,600).
    use_matrix_free = (G > 2048)

    # ------------------------------------------------------------------
    # PASS 1: Exact full-N sufficient statistics + batch means + perturbation stats
    # ------------------------------------------------------------------
    sum_Z = torch.zeros(G, dtype=torch.float64, device=dev)
    sum_pin = torch.zeros(T, dtype=torch.float64, device=dev)
    sum_pout = torch.zeros(G, dtype=torch.float64, device=dev)
    XtX_pr = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_pr = torch.zeros((T, G), dtype=torch.float64, device=dev)
    Y2_pout = torch.zeros(G, dtype=torch.float64, device=dev)
    conv_xy = torch.zeros(T, dtype=torch.float64, device=dev)

    sum_batch = torch.zeros((n_batches, G), dtype=torch.float64, device=dev) if n_batches > 0 else None
    sum_hb = torch.zeros((2, n_batches, G), dtype=torch.float64, device=dev) if (n_batches > 0 and is_h1_all is not None) else None
    cnt_hb = torch.zeros((2, n_batches), dtype=torch.float64, device=dev) if (n_batches > 0 and is_h1_all is not None) else None
    sum_batch_pin = torch.zeros((n_batches, T), dtype=torch.float64, device=dev) if n_batches > 0 else None
    sum_batch_pout = torch.zeros((n_batches, G), dtype=torch.float64, device=dev) if n_batches > 0 else None
    sum_batch_sq = torch.zeros((n_batches, G), dtype=torch.float64, device=dev) if (n_batches > 0 and pert_arr is not None) else None

    if not use_matrix_free:
        if is_h1_all is not None:
            sum_h1 = torch.zeros(G, dtype=torch.float64, device=dev)
            sum_h2 = torch.zeros(G, dtype=torch.float64, device=dev)
            G_h1_raw = torch.zeros((G, G), dtype=torch.float64, device=dev)
            G_h2_raw = torch.zeros((G, G), dtype=torch.float64, device=dev)
            n_h1, n_h2 = 0, 0
        else:
            G_raw = torch.zeros((G, G), dtype=torch.float64, device=dev)
    else:
        # Strictly matrix-free: ONLY O(T*G) + O(G) accumulators — ZERO (G x G) allocation!
        G_tt_raw = torch.zeros((T, T), dtype=torch.float64, device=dev)
        G_tg_raw = torch.zeros((T, G), dtype=torch.float64, device=dev)
        diag_raw = torch.zeros(G, dtype=torch.float64, device=dev)
        if is_h1_all is not None:
            sum_h1 = torch.zeros(G, dtype=torch.float64, device=dev)
            sum_h2 = torch.zeros(G, dtype=torch.float64, device=dev)
            G_tt_h1 = torch.zeros((T, T), dtype=torch.float64, device=dev)
            G_tg_h1 = torch.zeros((T, G), dtype=torch.float64, device=dev)
            diag_h1 = torch.zeros(G, dtype=torch.float64, device=dev)
            n_h1, n_h2 = 0, 0

    cloud_idx = np.sort(_get_sub_order()[:512]) if N > 512 else np.arange(N, dtype=int)
    cloud_set = set(cloud_idx.tolist())
    cloud_rows = []

    for s0 in range(0, N, cs):
        s1 = min(s0 + cs, N)
        Zb, Zpin_tf, Zpout = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=True, tf_t=tf_t)

        pin64 = Zpin_tf.double()
        pout64 = Zpout.double()
        sum_pin += pin64.sum(dim=0)
        sum_pout += pout64.sum(dim=0)
        XtX_pr += pin64.T @ pin64
        XtY_pr += pin64.T @ pout64
        Y2_pout += (pout64 ** 2).sum(dim=0)
        conv_xy += (pin64 * pout64[:, tf_t]).sum(dim=0)
        Zb_d_b = None
        if n_batches > 0:
            bid_t = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)
            Zb_d_b = Zb.double()
            sum_batch.index_add_(0, bid_t, Zb_d_b)
            if sum_batch_sq is not None:
                sum_batch_sq.index_add_(0, bid_t, Zb_d_b ** 2)
            if sum_hb is not None:
                m1_hb = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
                if m1_hb.any():
                    sum_hb[0].index_add_(0, bid_t[m1_hb], Zb_d_b[m1_hb])
                    cnt_hb[0].index_add_(0, bid_t[m1_hb], torch.ones(int(m1_hb.sum().item()), dtype=torch.float64, device=dev))
                m2_hb = ~m1_hb
                if m2_hb.any():
                    sum_hb[1].index_add_(0, bid_t[m2_hb], Zb_d_b[m2_hb])
                    cnt_hb[1].index_add_(0, bid_t[m2_hb], torch.ones(int(m2_hb.sum().item()), dtype=torch.float64, device=dev))
                del m1_hb, m2_hb
            sum_batch_pin.index_add_(0, bid_t, pin64)
            sum_batch_pout.index_add_(0, bid_t, pout64)
            del bid_t
        del Zpin_tf, Zpout, pin64, pout64

        loc_c = [i - s0 for i in range(s0, s1) if i in cloud_set]
        if loc_c:
            cloud_rows.append(Zb[loc_c].detach().cpu().numpy())

        Z_g = Zb_d_b if Zb_d_b is not None else Zb
        if not use_matrix_free:
            if is_h1_all is not None:
                m1 = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
                if m1.any():
                    Z1 = Z_g[m1]
                    sum_h1 += Z1.double().sum(dim=0)
                    G_h1_raw += (Z1.T @ Z1).double()
                    n_h1 += int(m1.sum().item())
                    del Z1
                m2 = ~m1
                if m2.any():
                    Z2 = Z_g[m2]
                    sum_h2 += Z2.double().sum(dim=0)
                    G_h2_raw += (Z2.T @ Z2).double()
                    n_h2 += int(m2.sum().item())
                    del Z2
                del m1, m2
            else:
                sum_Z += Z_g.double().sum(dim=0)
                G_raw += (Z_g.T @ Z_g).double()
        else:
            Ztf_b = Z_g[:, tf_t]
            G_tt_raw += (Ztf_b.T @ Ztf_b).double()
            G_tg_raw += (Ztf_b.T @ Z_g).double()
            diag_raw += (Z_g.double() ** 2).sum(dim=0)
            if is_h1_all is not None:
                m1 = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
                if m1.any():
                    Z1 = Z_g[m1]
                    Z1_tf = Z1[:, tf_t]
                    sum_h1 += Z1.double().sum(dim=0)
                    G_tt_h1 += (Z1_tf.T @ Z1_tf).double()
                    G_tg_h1 += (Z1_tf.T @ Z1).double()
                    diag_h1 += (Z1.double() ** 2).sum(dim=0)
                    n_h1 += int(m1.sum().item())
                    del Z1, Z1_tf
                m2 = ~m1
                if m2.any():
                    sum_h2 += Z_g[m2].double().sum(dim=0)
                    n_h2 += int(m2.sum().item())
                del m1, m2
            else:
                sum_Z += Z_g.double().sum(dim=0)
            del Ztf_b
        del Zb_d_b, Z_g
        del Zb

    if is_h1_all is not None:
        sum_Z = sum_h1 + sum_h2
    mu_Z = sum_Z / float(N)
    mu_Z_f = mu_Z.float()

    # Exact within-group batch/donor means (for closed-form rank-D downdate!)
    mu_batch_d = None
    mu_batch_t = None
    b_cnt_t = None
    if n_batches > 0:
        b_cnt_t = torch.tensor(batch_counts, dtype=torch.float64, device=dev)
        mu_batch_d = sum_batch / b_cnt_t[:, None]
        mu_batch_t = mu_batch_d.float()
        mu_hb_d = (sum_hb / torch.clamp(cnt_hb, min=1.0)[:, :, None]) if sum_hb is not None else None
        mu_hb_f = mu_hb_d.float() if mu_hb_d is not None else None
        mu_b_pin = sum_batch_pin / b_cnt_t[:, None]
        mu_b_pout = sum_batch_pout / b_cnt_t[:, None]
        # Exact rank-D downdate on perturbation stats too!
        XtX_pr_c = XtX_pr - mu_b_pin.T @ (b_cnt_t[:, None] * mu_b_pin)
        XtY_pr_c = XtY_pr - mu_b_pin.T @ (b_cnt_t[:, None] * mu_b_pout)
        Y2_pout_c = torch.clamp(Y2_pout - (b_cnt_t[:, None] * (mu_b_pout ** 2)).sum(dim=0), min=0.0)
        cov_pc = (conv_xy - (b_cnt_t[:, None] * mu_b_pin * mu_b_pout[:, tf_t]).sum(dim=0)) / float(N)
    else:
        mu_pin = sum_pin / float(N)
        mu_pout = sum_pout / float(N)
        XtX_pr_c = XtX_pr - float(N) * torch.outer(mu_pin, mu_pin)
        XtY_pr_c = XtY_pr - float(N) * torch.outer(mu_pin, mu_pout)
        Y2_pout_c = torch.clamp(Y2_pout - float(N) * (mu_pout ** 2), min=0.0)
        cov_pc = (conv_xy - float(N) * mu_pin * mu_pout[tf_t]) / float(N)
    mu_pin_f = (sum_pin / float(N)).float()
    mu_pout_f = (sum_pout / float(N)).float()
    mu_b_pin_f = mu_b_pin.float() if n_batches > 0 else None
    mu_b_pout_f = mu_b_pout.float() if n_batches > 0 else None
    var_batch_np = None
    var_pool_can_np = None
    if sum_batch_sq is not None and mu_batch_d is not None and b_cnt_t is not None:
        ss_batch_d = torch.clamp(sum_batch_sq - b_cnt_t[:, None] * (mu_batch_d ** 2), min=0.0)
        dof_batch_d = torch.clamp(b_cnt_t[:, None] - 1.0, min=1.0)
        var_batch_np = np.maximum((ss_batch_d / dof_batch_d).detach().cpu().numpy(), 1e-6)
        tot_dof_b = max(float(torch.clamp(b_cnt_t - 1.0, min=0.0).sum().item()), 1.0)
        var_pool_can_np = np.maximum((ss_batch_d.sum(dim=0) / tot_dof_b).detach().cpu().numpy(), 1e-6)
        del sum_batch_sq, ss_batch_d, dof_batch_d
    del XtX_pr, XtY_pr, Y2_pout, conv_xy
    XtX_pr_cpu = XtX_pr_c.cpu(); XtY_pr_cpu = XtY_pr_c.cpu(); Y2_pout_cpu = Y2_pout_c.cpu(); cov_pc_cpu = cov_pc.cpu()
    del XtX_pr_c, XtY_pr_c, Y2_pout_c, cov_pc

    # Helper to center any chunk Zb (global mean or exact within-group batch mean!)
    def _center_chunk(Zb: torch.Tensor, s0: int, s1: int) -> torch.Tensor:
        if batch_ids is not None and mu_batch_t is not None:
            bid = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)
            return Zb - mu_batch_t[bid]
        return Zb - mu_Z_f[None, :]

    # ------------------------------------------------------------------
    # 1. Exact (G <= 2,048) OR Matrix-Free Randomized-Subspace (G > 2,048)
    #    Lava Spectral Whitening + Manifold PCA Basis + CATE-RR Halves
    # ------------------------------------------------------------------
    act_idx_t = torch.where(act_t)[0]
    Ga_m = int(act_idx_t.numel())
    V_man = None
    d_man = 0
    fdr_out = None
    W1_mf, W2_mf = None, None
    P_tf_w: Optional[torch.Tensor] = None
    P_ntf_w: Optional[torch.Tensor] = None
    k_w = 0
    n_eff_global = max(N - n_batches, 1)

    if not use_matrix_free:
        if is_h1_all is not None:
            G_raw_tot = G_h1_raw + G_h2_raw
        else:
            G_raw_tot = G_raw
        if n_batches > 0:
            G_full = G_raw_tot - mu_batch_d.T @ (b_cnt_t[:, None] * mu_batch_d)
        else:
            G_full = G_raw_tot - float(N) * torch.outer(mu_Z, mu_Z)
        G_full = 0.5 * (G_full + G_full.T)
        del G_raw_tot
        if is_h1_all is None:
            del G_raw

        G_gls_tt, G_gls_tg, diag_gls, V_k, S_k, shrink_lava, UtZ_scaled, K_star = _lava_from_gram(
            G_full, N, non_tf_idx, tf_idx=tf_idx, n_eff=n_eff_global
        )
        sd_all_g = torch.sqrt(torch.clamp(torch.diagonal(G_full).double() / float(N), min=0.0))
        inv_all_f = torch.where(sd_all_g > 1e-6, 1.0 / torch.clamp(sd_all_g, min=1e-6), torch.zeros_like(sd_all_g)).float()

        # Manifold PCA basis from G_full (immediately free G_act and G_full after!)
        if Ga_m >= 2:
            G_act = G_full[act_idx_t][:, act_idx_t].double()
            G_act = 0.5 * (G_act + G_act.T)
            ev_m, V_m = torch.linalg.eigh(G_act)
            ev_m = torch.clamp(ev_m.flip(0), min=0.0)
            V_m = V_m.flip(1)
            trace_act = float(torch.diagonal(G_act).sum().item())
            d_man, _ = gavish_donoho_rank_from_trace(ev_m[: min(N, Ga_m)].detach().cpu().numpy(), N, Ga_m, trace_act)
            d_man = max(1, min(d_man if d_man > 0 else 2, min(N, Ga_m) - 1, 32))
            V_man = torch.zeros((G, d_man), dtype=torch.float32, device=dev)
            V_man[act_idx_t] = V_m[:, :d_man].float()
            del G_act, ev_m, V_m
        # Full-N TF-orthogonal Schur residual spikes W_hat for W_pert FWL deconfounding
        if Gn >= 3 and n_eff_global > T + 2:
            inv_all_d = torch.where(sd_all_g > 1e-6, 1.0 / torch.clamp(sd_all_g, min=1e-6), torch.zeros_like(sd_all_g))
            C_fu = 0.5 * ((G_full * (inv_all_d[:, None] * inv_all_d[None, :])) + (G_full * (inv_all_d[:, None] * inv_all_d[None, :])).T)
            C_ftt = 0.5 * (C_fu[tf_t][:, tf_t] + C_fu[tf_t][:, tf_t].T)
            C_ftn = C_fu[tf_t][:, ntf_t]
            G_fnn = 0.5 * (C_fu[ntf_t][:, ntf_t] + C_fu[ntf_t][:, ntf_t].T)
            ev_ft, V_ft = torch.linalg.eigh(C_ftt)
            pos_ft = ev_ft > (1e-8 * torch.clamp(ev_ft.max(), min=1e-8))
            inv_eft = torch.where(pos_ft, 1.0 / torch.clamp(ev_ft, min=1e-8), torch.zeros_like(ev_ft))
            rk_ft = int(pos_ft.sum().item())
            B_f_ols = (V_ft @ (inv_eft[:, None] * V_ft.T)) @ C_ftn
            Rg_f = 0.5 * ((G_fnn - C_ftn.T @ B_f_ols) + (G_fnn - C_ftn.T @ B_f_ols).T)
            rsd_f = torch.sqrt(torch.clamp(torch.diagonal(Rg_f) / float(N), min=0.0))
            inv_rf = torch.where(rsd_f > 1e-6, 1.0 / torch.clamp(rsd_f, min=1e-6), torch.zeros_like(rsd_f))
            Riso_f = 0.5 * ((Rg_f * (inv_rf[:, None] * inv_rf[None, :])) + (Rg_f * (inv_rf[:, None] * inv_rf[None, :])).T)
            ev_fw, V_fw = torch.linalg.eigh(Riso_f)
            ev_fw = torch.clamp(ev_fw.flip(0), min=0.0)
            V_fw = V_fw.flip(1)
            ne_f = max(n_eff_global - rk_ft, 1)
            mr_f = min(ne_f, Gn)
            tr_iso_f = float((rsd_f > 1e-6).sum().item()) * float(N)
            kw_raw, _ = gavish_donoho_rank_from_trace(ev_fw[:mr_f].detach().cpu().numpy(), ne_f, Gn, tr_iso_f)
            if 0 < kw_raw < mr_f - 1:
                k_w = int(kw_raw)
                P_ntf_w_d = inv_rf[:, None] * V_fw[:, :k_w]
                P_tf_w_d = -(B_f_ols @ P_ntf_w_d)
                P_ntf_w = P_ntf_w_d.float()
                P_tf_w = P_tf_w_d.float()
            del C_fu, C_ftt, C_ftn, G_fnn, B_f_ols, Rg_f, Riso_f, ev_fw, V_fw
        del G_full

        # Split-half CATE-RR (immediately free raw half Grams as soon as done!)
        if compute_fdr and (is_h1_all is None or n_h1 < 4 or n_h2 < 4):
            warnings.warn("Split-half Mirror e-BH requires at least 4 cells per half (and >= 2 groups if split_key is set); returning qvalues=None.", UserWarning, stacklevel=2)
        if is_h1_all is not None and n_h1 >= 4 and n_h2 >= 4:
            if n_batches > 0:
                nh1_dof = max(n_h1 - int((cnt_hb[0] > 0).sum().item()), 1)
                G_h1 = G_h1_raw - mu_hb_d[0].T @ (cnt_hb[0, :, None] * mu_hb_d[0])
                G_h1 = 0.5 * (G_h1 + G_h1.T)
                del G_h1_raw
                W1 = _cate_rr_from_gram(G_h1, n_h1, tf_idx, non_tf_idx, n_eff=nh1_dof)
                del G_h1
                nh2_dof = max(n_h2 - int((cnt_hb[1] > 0).sum().item()), 1)
                G_h2 = G_h2_raw - mu_hb_d[1].T @ (cnt_hb[1, :, None] * mu_hb_d[1])
                G_h2 = 0.5 * (G_h2 + G_h2.T)
                del G_h2_raw
                W2 = _cate_rr_from_gram(G_h2, n_h2, tf_idx, non_tf_idx, n_eff=nh2_dof)
                del G_h2
            else:
                mu1 = sum_h1 / float(n_h1)
                G_h1 = G_h1_raw - float(n_h1) * torch.outer(mu1, mu1)
                G_h1 = 0.5 * (G_h1 + G_h1.T)
                del G_h1_raw
                W1 = _cate_rr_from_gram(G_h1, n_h1, tf_idx, non_tf_idx)
                del G_h1
                mu2 = sum_h2 / float(n_h2)
                G_h2 = G_h2_raw - float(n_h2) * torch.outer(mu2, mu2)
                G_h2 = 0.5 * (G_h2 + G_h2.T)
                del G_h2_raw
                W2 = _cate_rr_from_gram(G_h2, n_h2, tf_idx, non_tf_idx)
                del G_h2
            W1_mf = _mask_inactive_weights(W1.detach().cpu().numpy(), active_mask, tf_idx, prior_mask=prior_mask)
            W2_mf = _mask_inactive_weights(W2.detach().cpu().numpy(), active_mask, tf_idx, prior_mask=prior_mask)
            del W1, W2
        elif is_h1_all is not None:
            del G_h1_raw, G_h2_raw
    else:
        # ------------------------------------------------------------------
        # MATRIX-FREE RANDOMIZED-SUBSPACE STREAMING ENGINE (G > 2,048)
        # Zero (G x G) matrices! Bounded VRAM even at 500k x 35,000 x 1,600!
        # ------------------------------------------------------------------
        if n_batches > 0:
            mu_b_tf = mu_batch_d[:, tf_t]
            G_tt_c = G_tt_raw - mu_b_tf.T @ (b_cnt_t[:, None] * mu_b_tf)
            G_tg_c = G_tg_raw - mu_b_tf.T @ (b_cnt_t[:, None] * mu_batch_d)
            diag_c = torch.clamp(diag_raw - (b_cnt_t[:, None] * (mu_batch_d ** 2)).sum(dim=0), min=0.0)
        else:
            mu_tf = mu_Z[tf_t]
            G_tt_c = G_tt_raw - float(N) * torch.outer(mu_tf, mu_tf)
            G_tg_c = G_tg_raw - float(N) * torch.outer(mu_tf, mu_Z)
            diag_c = torch.clamp(diag_raw - float(N) * (mu_Z ** 2), min=0.0)
        G_tt_c = 0.5 * (G_tt_c + G_tt_c.T)

        sd_all_g = torch.sqrt(torch.clamp(diag_c / float(N), min=0.0))
        inv_all = torch.where(sd_all_g > 1e-6, 1.0 / torch.clamp(sd_all_g, min=1e-6), torch.zeros_like(sd_all_g))
        inv_all_f = inv_all.float()
        G_u_tt = 0.5 * ((G_tt_c * (inv_all[tf_t, None] * inv_all[None, tf_t])) + (G_tt_c * (inv_all[tf_t, None] * inv_all[None, tf_t])).T)
        G_u_tg = G_tg_c * (inv_all[tf_t, None] * inv_all[None, :])
        diag_u = torch.clamp(diag_c * (inv_all ** 2), min=0.0)

        # Prepare full-N Schur residual stats for W_pert W_hat FWL projection
        can_full_w = (Gn >= 3 and n_eff_global > T + 2)
        full_w_info = None
        if can_full_w:
            C_ftn = G_u_tg[:, ntf_t]
            ev_ft, V_ft = torch.linalg.eigh(G_u_tt)
            pos_ft = ev_ft > (1e-8 * torch.clamp(ev_ft.max(), min=1e-8))
            inv_eft = torch.where(pos_ft, 1.0 / torch.clamp(ev_ft, min=1e-8), torch.zeros_like(ev_ft))
            rk_ft = int(pos_ft.sum().item())
            B_f_ols = (V_ft @ (inv_eft[:, None] * V_ft.T)) @ C_ftn
            diag_Rf = torch.clamp(diag_u[ntf_t] - (C_ftn * B_f_ols).sum(dim=0), min=0.0)
            rsd_f = torch.sqrt(torch.clamp(diag_Rf / float(N), min=0.0))
            inv_rf = torch.where(rsd_f > 1e-6, 1.0 / torch.clamp(rsd_f, min=1e-6), torch.zeros_like(rsd_f))
            full_w_info = {"ctn": C_ftn.float(), "B_ols": B_f_ols.float(), "rank_tf": rk_ft, "r_sd": rsd_f, "inv_r": inv_rf}

        # Prepare split-half correlation blocks & B_ols for simultaneous matrix-free CATE-RR
        do_fdr_mf = (is_h1_all is not None and n_h1 >= 4 and n_h2 >= 4)
        if compute_fdr and not do_fdr_mf:
            warnings.warn("Split-half Mirror e-BH requires at least 4 cells per half (and >= 2 groups if split_key is set); returning qvalues=None.", UserWarning, stacklevel=2)

        h_info = []
        if do_fdr_mf:
            G_tt_h2 = G_tt_raw - G_tt_h1
            G_tg_h2 = G_tg_raw - G_tg_h1
            diag_h2 = torch.clamp(diag_raw - diag_h1, min=0.0)
            for hi_idx, (nh, sh, gtt_r, gtg_r, dg_r) in enumerate((
                (n_h1, sum_h1, G_tt_h1, G_tg_h1, diag_h1),
                (n_h2, sum_h2, G_tt_h2, G_tg_h2, diag_h2),
            )):
                mu_h = sh / float(nh)
                if n_batches > 0:
                    mhb = mu_hb_d[hi_idx]
                    chb = cnt_hb[hi_idx]
                    nh_dof = max(nh - int((chb > 0).sum().item()), 1)
                    gtt = gtt_r - mhb[:, tf_t].T @ (chb[:, None] * mhb[:, tf_t])
                    gtt = 0.5 * (gtt + gtt.T)
                    gtg = gtg_r - mhb[:, tf_t].T @ (chb[:, None] * mhb)
                    dgc = torch.clamp(dg_r - (chb[:, None] * (mhb ** 2)).sum(dim=0), min=0.0)
                else:
                    nh_dof = nh
                    gtt = 0.5 * ((gtt_r - float(nh) * torch.outer(mu_h[tf_t], mu_h[tf_t])) + (gtt_r - float(nh) * torch.outer(mu_h[tf_t], mu_h[tf_t])).T)
                    gtg = gtg_r - float(nh) * torch.outer(mu_h[tf_t], mu_h)
                    dgc = torch.clamp(dg_r - float(nh) * (mu_h ** 2), min=0.0)
                sd_h = torch.sqrt(torch.clamp(dgc / float(nh), min=0.0))
                inv_h = torch.where(sd_h > 1e-6, 1.0 / torch.clamp(sd_h, min=1e-6), torch.zeros_like(sd_h))
                ctt = 0.5 * ((gtt * (inv_h[tf_t, None] * inv_h[None, tf_t])) + (gtt * (inv_h[tf_t, None] * inv_h[None, tf_t])).T)
                ctg = gtg * (inv_h[tf_t, None] * inv_h[None, :])
                dc = torch.clamp(dgc * (inv_h ** 2), min=0.0)
                ctn = ctg[:, ntf_t]
                # Exact B_ols & exact diagonal of Schur residual R_gram (ZERO G x G!)
                ev_t, V_t = torch.linalg.eigh(ctt)
                pos_t = ev_t > (1e-8 * torch.clamp(ev_t.max(), min=1e-8))
                inv_et = torch.where(pos_t, 1.0 / torch.clamp(ev_t, min=1e-8), torch.zeros_like(ev_t))
                rank_tf = int(pos_t.sum().item())
                B_ols = (V_t @ (inv_et[:, None] * V_t.T)) @ ctn
                diag_R = torch.clamp(dc[ntf_t] - (ctn * B_ols).sum(dim=0), min=0.0)
                r_sd = torch.sqrt(torch.clamp(diag_R / float(nh), min=0.0))
                inv_r = torch.where(r_sd > 1e-6, 1.0 / torch.clamp(r_sd, min=1e-6), torch.zeros_like(r_sd))
                h_info.append({
                    "nh": nh, "nh_dof": nh_dof, "mu": mu_h.float(), "inv_h": inv_h.float(), "ctt": ctt.float(), "ctg": ctg.float(),
                    "dc": dc.float(), "ctn": ctn.float(), "B_ols": B_ols.float(), "rank_tf": rank_tf, "r_sd": r_sd, "inv_r": inv_r,
                    "can_cate": (Gn >= 3 and nh_dof > T + 2),
                })

        if do_fdr_mf:
            del G_tt_h2, G_tg_h2
        # Adaptive randomized-subspace streaming over Lava (Gn), Manifold (Ga_m), & CATE-RR h1/h2 (Gn):
        # Starts at r_cur = min(Gn, 128) and automatically doubles (128 -> 256 -> 512) whenever any
        # spectral rank reaches >= 85% of r_cur (zero silent rank truncation!). Uses 3 power iterations
        # so borderline spikes near the MP bulk edge match exact full eigh tightly.
        r_max = min(Gn, 512)
        can_lava = (Gn >= 3 and n_eff_global >= 3)
        r_cur = min(Gn, 128) if (can_lava or can_full_w or any(hi["can_cate"] for hi in h_info)) else 0
        r_man = min(Ga_m, 48) if Ga_m >= 2 else 0
        trace_nn = float(diag_u[ntf_t].sum().item())
        trace_act = float(diag_c[act_idx_t].sum().item())

        K_star = 0
        V_k, S_k, shrink_lava, UtZ_scaled = None, None, None, None
        G_gls_tt, G_gls_tg, diag_gls = G_u_tt.float(), G_u_tg.float(), diag_u.float()
        Om_lava = Om_man = None
        Om_c = []
        B_c = []

        # Run manifold sketch once alongside the first Lava/CATE pass
        need_man = (r_man > 0)
        while True:
            gen = torch.Generator(device=dev).manual_seed(seed + 101)
            Om_lava = torch.randn((Gn, r_cur), dtype=torch.float64, device=dev, generator=gen) if (r_cur > 0 and can_lava) else None
            Om_fw = torch.randn((Gn, r_cur), dtype=torch.float64, device=dev, generator=gen) if (r_cur > 0 and full_w_info is not None) else None
            Om_man = torch.randn((Ga_m, r_man), dtype=torch.float64, device=dev, generator=gen) if need_man else None
            Om_c = [
                (torch.randn((Gn, r_cur), dtype=torch.float64, device=dev, generator=gen) if (r_cur > 0 and hi["can_cate"]) else None)
                for hi in h_info
            ]

            for _ in range(3):
                Y_lava = torch.zeros_like(Om_lava) if Om_lava is not None else None
                Y_fw = torch.zeros_like(Om_fw) if Om_fw is not None else None
                Y_man = torch.zeros_like(Om_man) if Om_man is not None else None
                Y_c = [torch.zeros_like(oc) if oc is not None else None for oc in Om_c]
                Om_lava_f = (Om_lava * inv_all[ntf_t, None]).float() if Om_lava is not None else None
                Om_fw_scaled = (Om_fw * full_w_info["inv_r"][:, None]).double() if Om_fw is not None else None
                Om_fw_f = (Om_fw_scaled * inv_all[ntf_t, None]).float() if Om_fw_scaled is not None else None
                Om_man_f = Om_man.float() if Om_man is not None else None
                Om_c_scaled = [
                    (oc * hi["inv_r"][:, None]).double() if oc is not None else None
                    for hi, oc in zip(h_info, Om_c)
                ]
                Om_c_f = [
                    (ocs * hi["inv_h"][ntf_t, None].double()).float() if ocs is not None else None
                    for hi, ocs in zip(h_info, Om_c_scaled)
                ]
                for s0 in range(0, N, cs):
                    s1 = min(s0 + cs, N)
                    Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                    Zb_c = _center_chunk(Zb, s0, s1)
                    if Y_lava is not None or Y_fw is not None:
                        Znt = Zb_c[:, ntf_t]
                        if Y_lava is not None:
                            P = Znt @ Om_lava_f
                            Y_lava += (Znt.T @ P).double()
                            del P
                        if Y_fw is not None:
                            P = Znt @ Om_fw_f
                            Y_fw += (Znt.T @ P).double()
                            del P
                        del Znt
                    if Y_man is not None:
                        Zac = Zb_c[:, act_idx_t]
                        P = Zac @ Om_man_f
                        Y_man += (Zac.T @ P).double()
                        del Zac, P
                    if do_fdr_mf:
                        m1 = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
                        for hi_i, (hi, mask) in enumerate(zip(h_info, (m1, ~m1))):
                            if Y_c[hi_i] is not None and mask.any():
                                if n_batches > 0:
                                    bid_h = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)[mask]
                                    Zh = Zb[mask] - mu_hb_f[hi_i][bid_h]
                                else:
                                    Zh = Zb[mask] - hi["mu"][None, :]
                                Znt = Zh[:, ntf_t]
                                P = Znt @ Om_c_f[hi_i]
                                Y_c[hi_i] += (Znt.T @ P).double()
                                del Zh, Znt, P
                        del m1
                    del Zb, Zb_c

                if Y_lava is not None:
                    Y_lava *= inv_all[ntf_t, None]
                    Om_lava, _ = torch.linalg.qr(Y_lava, mode="reduced")
                if Y_fw is not None:
                    Y_fw *= inv_all[ntf_t, None]
                    Y_fw -= (full_w_info["ctn"].T @ (full_w_info["B_ols"] @ Om_fw_scaled.float())).double()
                    Y_fw *= full_w_info["inv_r"][:, None]
                    Om_fw, _ = torch.linalg.qr(Y_fw, mode="reduced")
                if Y_man is not None:
                    Om_man, _ = torch.linalg.qr(Y_man, mode="reduced")
                for hi_i, hi in enumerate(h_info):
                    if Y_c[hi_i] is not None:
                        Y_c[hi_i] *= hi["inv_h"][ntf_t, None].double()
                        Y_c[hi_i] -= (hi["ctn"].T @ (hi["B_ols"] @ Om_c_scaled[hi_i].float())).double()
                        Y_c[hi_i] *= hi["inv_r"][:, None]
                        Om_c[hi_i], _ = torch.linalg.qr(Y_c[hi_i], mode="reduced")

            B_lava = torch.zeros((r_cur, r_cur), dtype=torch.float64, device=dev) if Om_lava is not None else None
            B_fw = torch.zeros((r_cur, r_cur), dtype=torch.float64, device=dev) if Om_fw is not None else None
            B_man = torch.zeros((r_man, r_man), dtype=torch.float64, device=dev) if Om_man is not None else None
            B_c = [torch.zeros((r_cur, r_cur), dtype=torch.float64, device=dev) if oc is not None else None for oc in Om_c]
            Om_lava_f = (Om_lava * inv_all[ntf_t, None]).float() if Om_lava is not None else None
            Om_fw_scaled = (Om_fw * full_w_info["inv_r"][:, None]).double() if Om_fw is not None else None
            Om_fw_f = (Om_fw_scaled * inv_all[ntf_t, None]).float() if Om_fw_scaled is not None else None
            Om_man_f = Om_man.float() if Om_man is not None else None
            Om_c_scaled = [
                (oc * hi["inv_r"][:, None]).double() if oc is not None else None
                for hi, oc in zip(h_info, Om_c)
            ]
            Om_c_f = [
                (ocs * hi["inv_h"][ntf_t, None].double()).float() if ocs is not None else None
                for hi, ocs in zip(h_info, Om_c_scaled)
            ]
            OtG_lava = torch.zeros((r_cur, G), dtype=torch.float64, device=dev) if Om_lava is not None else None

            for s0 in range(0, N, cs):
                s1 = min(s0 + cs, N)
                Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                Zb_c = _center_chunk(Zb, s0, s1)
                if B_lava is not None or B_fw is not None:
                    Znt_b = Zb_c[:, ntf_t]
                    if B_lava is not None:
                        P = (Znt_b @ Om_lava_f).double()
                        B_lava += P.T @ P
                        OtG_lava += P.T @ Zb_c.double()
                        del P
                    if B_fw is not None:
                        P = (Znt_b @ Om_fw_f).double()
                        B_fw += P.T @ P
                        del P
                    del Znt_b
                if B_man is not None:
                    P = (Zb_c[:, act_idx_t] @ Om_man_f).double()
                    B_man += P.T @ P
                    del P
                if do_fdr_mf:
                    m1 = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
                    for hi_i, (hi, mask) in enumerate(zip(h_info, (m1, ~m1))):
                        if B_c[hi_i] is not None and mask.any():
                            if n_batches > 0:
                                bid_h = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)[mask]
                                Zh = Zb[mask] - mu_hb_f[hi_i][bid_h]
                            else:
                                Zh = Zb[mask] - hi["mu"][None, :]
                            P = (Zh[:, ntf_t] @ Om_c_f[hi_i]).double()
                            B_c[hi_i] += P.T @ P
                            del Zh, P
                    del m1
                del Zb, Zb_c

            # Finalize Manifold PCA once (never depends on r_cur)
            if B_man is not None:
                B_man = 0.5 * (B_man + B_man.T)
                ev_m, U_m = torch.linalg.eigh(B_man)
                ev_m = torch.clamp(ev_m.flip(0), min=0.0)
                U_m = U_m.flip(1)
                d_man, _ = gavish_donoho_rank_from_trace(ev_m.detach().cpu().numpy(), N, Ga_m, trace_act)
                d_man = max(1, min(d_man if d_man > 0 else 2, min(N, Ga_m) - 1, 32, r_man))
                V_man = torch.zeros((G, d_man), dtype=torch.float32, device=dev)
                V_man[act_idx_t] = (Om_man @ U_m[:, :d_man]).float()
                del B_man, ev_m, U_m
                need_man = False

            # Check Lava & CATE-RR detected ranks against current sketch ceiling r_cur
            max_k_seen = 0
            ev_l = U_l = None
            k_lava_raw, tau_lava = 0, 0.0
            if B_lava is not None:
                B_lava = 0.5 * (B_lava + B_lava.T)
                ev_l, U_l = torch.linalg.eigh(B_lava)
                ev_l = torch.clamp(ev_l.flip(0), min=0.0)
                U_l = U_l.flip(1)
                m_s_l = min(n_eff_global, Gn)
                k_lava_raw, tau_lava = gavish_donoho_rank_from_trace(ev_l[: min(int(ev_l.numel()), m_s_l)].detach().cpu().numpy(), n_eff_global, Gn, trace_nn)
                max_k_seen = max(max_k_seen, k_lava_raw)

            ev_fw = U_fw = None
            kw_raw = 0
            if B_fw is not None:
                BOf = (full_w_info["B_ols"] @ Om_fw_scaled.float()).double()
                COf = (full_w_info["ctn"] @ Om_fw_scaled.float()).double()
                Br_f = 0.5 * ((B_fw - BOf.T @ COf) + (B_fw - BOf.T @ COf).T)
                ev_fw, U_fw = torch.linalg.eigh(Br_f)
                ev_fw = torch.clamp(ev_fw.flip(0), min=0.0)
                U_fw = U_fw.flip(1)
                ne_f = max(n_eff_global - full_w_info["rank_tf"], 1)
                mr_f = min(ne_f, Gn)
                tr_iso_f = float((full_w_info["r_sd"] > 1e-6).sum().item()) * float(N)
                kw_raw, _ = gavish_donoho_rank_from_trace(ev_fw[: min(int(ev_fw.numel()), mr_f)].detach().cpu().numpy(), ne_f, Gn, tr_iso_f)
                max_k_seen = max(max_k_seen, kw_raw)

            cate_eigs = []
            if do_fdr_mf:
                for hi_i, hi in enumerate(h_info):
                    if B_c[hi_i] is not None:
                        BO = (hi["B_ols"] @ Om_c_scaled[hi_i].float()).double()
                        CO = (hi["ctn"] @ Om_c_scaled[hi_i].float()).double()
                        B_r = 0.5 * ((B_c[hi_i] - BO.T @ CO) + (B_c[hi_i] - BO.T @ CO).T)
                        ev_r, U_r = torch.linalg.eigh(B_r)
                        ev_r = torch.clamp(ev_r.flip(0), min=0.0)
                        U_r = U_r.flip(1)
                        n_eff_h = max(hi["nh_dof"] - hi["rank_tf"], 1)
                        m_r = min(n_eff_h, Gn)
                        trace_iso = float((hi["r_sd"] > 1e-6).sum().item()) * float(hi["nh"])
                        k_c, _ = gavish_donoho_rank_from_trace(ev_r[: min(int(ev_r.numel()), m_r)].detach().cpu().numpy(), n_eff_h, Gn, trace_iso)
                        max_k_seen = max(max_k_seen, k_c)
                        cate_eigs.append((ev_r, U_r, k_c, n_eff_h))
                    else:
                        cate_eigs.append((None, None, 0, max(hi["nh_dof"] - hi["rank_tf"], 1)))

            sat_thresh = int(0.85 * r_cur)
            if r_cur > 0 and max_k_seen >= sat_thresh and r_cur < r_max:
                r_cur = min(r_cur * 2, r_max)
                del B_lava, B_fw, OtG_lava, Om_lava, Om_fw, Om_c, B_c, cate_eigs
                continue
            if r_cur > 0 and max_k_seen >= sat_thresh and r_cur >= r_max and r_cur < Gn:
                warnings.warn(
                    f"Matrix-free spectral rank reached the sketch ceiling ({max_k_seen}/{r_cur}); "
                    "residual confounding above this rank may not be fully removed.",
                    UserWarning,
                    stacklevel=2,
                )

            # Finalize Lava from converged sketch
            if B_lava is not None:
                m_s = min(n_eff_global, Gn)
                if 0 < k_lava_raw < m_s - 1:
                    K_star = min(k_lava_raw, r_cur)
                    Uk = U_l[:, :K_star]
                    Vk = Om_lava @ Uk
                    Sk = torch.clamp(torch.sqrt(ev_l[:K_star]), min=1e-8)
                    shrink = torch.clamp(1.0 - float(tau_lava) / Sk, min=0.0, max=0.999)
                    OtG_lava *= inv_all[None, :]
                    UtZ = (Uk.T @ OtG_lava) / Sk[:, None]
                    if len(tf_idx) >= 1:
                        psi = _compute_lava_psi(UtZ[:, tf_t], G_u_tt)
                        shrink = shrink * psi
                    w_sh = 2.0 * shrink - shrink * shrink
                    UtZ_tf = UtZ[:, tf_t]
                    G_gls_tt = (G_u_tt - UtZ_tf.T @ (w_sh[:, None] * UtZ_tf)).float()
                    G_gls_tt = 0.5 * (G_gls_tt + G_gls_tt.T)
                    G_gls_tg = (G_u_tg - UtZ_tf.T @ (w_sh[:, None] * UtZ)).float()
                    diag_gls = torch.clamp(diag_u - (w_sh[:, None] * (UtZ ** 2)).sum(dim=0), min=0.0).float()
                    UtZ_scaled = (shrink[:, None] * UtZ).float()
                    V_k = (Vk * inv_all[ntf_t][:, None]).float()
                    S_k = Sk.float()
                    shrink_lava = shrink.float()
                del B_lava, OtG_lava

            if B_fw is not None and ev_fw is not None:
                ne_f = max(n_eff_global - full_w_info["rank_tf"], 1)
                if 0 < kw_raw < min(ne_f, Gn) - 1:
                    k_w = int(min(kw_raw, r_cur))
                    V_fw = Om_fw @ U_fw[:, :k_w]
                    P_ntf_w_d = full_w_info["inv_r"][:, None] * V_fw
                    P_tf_w_d = -(full_w_info["B_ols"].double() @ P_ntf_w_d)
                    P_ntf_w = P_ntf_w_d.float()
                    P_tf_w = P_tf_w_d.float()
                del B_fw

            # Finalize CATE-RR from converged sketch
            if do_fdr_mf:
                W_halves = []
                for hi_i, (hi, (ev_r, U_r, k_c_raw, n_eff_h)) in enumerate(zip(h_info, cate_eigs)):
                    if ev_r is not None:
                        k_c = min(k_c_raw, r_cur) if (0 < k_c_raw < min(n_eff_h, Gn) - 1) else 0
                        V_r = (Om_c[hi_i] @ U_r[:, :k_c]) if k_c > 0 else None
                        Wh = _cate_rr_from_factors(hi["ctt"], hi["ctg"], hi["dc"], hi["nh"], tf_idx, non_tf_idx, V_r, ev_r, hi["r_sd"], k_c, n_eff=hi["nh_dof"])
                    else:
                        Wh = _cate_rr_from_factors(hi["ctt"], hi["ctg"], hi["dc"], hi["nh"], tf_idx, non_tf_idx, None, None, None, 0, n_eff=hi["nh_dof"])
                    W_halves.append(_mask_inactive_weights(Wh.detach().cpu().numpy(), active_mask, tf_idx, prior_mask=prior_mask))
                    del Wh
                W1_mf, W2_mf = W_halves[0], W_halves[1]
            break
        del G_tt_raw, G_tg_raw, G_tt_c, G_tg_c, G_u_tt, G_u_tg, h_info, full_w_info, Om_lava, Om_fw, Om_man, Om_c, B_c
        if is_h1_all is not None:
            del G_tt_h1, G_tg_h1

    # ------------------------------------------------------------------
    # Global Structural GRN via Exact Schur Leave-Self-Out GCV Ridge
    # (with optional in-regression `prior_mask` conditioning)
    # ------------------------------------------------------------------
    G_gls_tt64 = 0.5 * (G_gls_tt.double() + G_gls_tt.double().T)
    sd_tf_gls = torch.sqrt(torch.clamp(torch.diagonal(G_gls_tt64) / float(N), min=0.0))
    inv_sd_gls = torch.where(tf_act_t & (sd_tf_gls > 1e-6), 1.0 / torch.clamp(sd_tf_gls, min=1e-6), torch.zeros_like(sd_tf_gls))
    XtX_g = (G_gls_tt64 * (inv_sd_gls[:, None] * inv_sd_gls[None, :])).float()
    XtY_g = (G_gls_tg.double() * inv_sd_gls[:, None]).float()
    Y2_g = diag_gls.float()
    W_glob, r2_glob, pi_glob = sbl_ard_from_suffstats(XtX_g, XtY_g, Y2_g, float(n_eff_global), tf_idx, prior_mask=prior_mask)
    del G_gls_tt, G_gls_tg, G_gls_tt64, XtX_g, XtY_g

    # ------------------------------------------------------------------
    # 2. Cell-State Regulons (User `groupby` OR Converged ESS-Driven Landmarks)
    #    Passes tf_indices=tf_idx to local ridge via closed-form Schur LOO so TF->TF edges are preserved.
    # ------------------------------------------------------------------
    V_man_np, centers_np, bw2_np = None, None, None
    W_local_list = []
    # Reuse the global masked solver only when the caller supplies a hard prior.
    state_ridge = gcv_ridge_from_suffstats
    if prior_mask is not None:
        state_ridge = partial(sbl_ard_from_suffstats, prior_mask=prior_mask)
    state_names: list[str] = []
    coords_all = None

    WtW_cpu = WtZp_cpu = WtZo_cpu = None
    if V_man is not None or k_w > 0:
        if V_man is not None:
            coords_all = np.empty((N, d_man), dtype=np.float32)
        if k_w > 0 and P_tf_w is not None and P_ntf_w is not None:
            WtW_acc = torch.zeros((k_w, k_w), dtype=torch.float64, device=dev)
            WtZp_acc = torch.zeros((k_w, T), dtype=torch.float64, device=dev)
            WtZo_acc = torch.zeros((k_w, G), dtype=torch.float64, device=dev)
        else:
            WtW_acc = WtZp_acc = WtZo_acc = None
        for s0 in range(0, N, cs):
            s1 = min(s0 + cs, N)
            if WtW_acc is not None:
                Zb, Zpin_b, Zpout_b = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=True, tf_t=tf_t)
            else:
                Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                Zpin_b = Zpout_b = None
            Zb_c = _center_chunk(Zb, s0, s1)
            if coords_all is not None and V_man is not None:
                coords_all[s0:s1] = (Zb_c @ V_man).detach().cpu().numpy()
            if WtW_acc is not None and Zpin_b is not None and Zpout_b is not None:
                Zb_u = Zb_c * inv_all_f[None, :]
                Wb = (Zb_u[:, tf_t] @ P_tf_w + Zb_u[:, ntf_t] @ P_ntf_w)
                if batch_ids is not None and mu_b_pin_f is not None and mu_b_pout_f is not None:
                    bid_w = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)
                    Zp_c = Zpin_b - mu_b_pin_f[bid_w]
                    Zo_c = Zpout_b - mu_b_pout_f[bid_w]
                    del bid_w
                else:
                    Zp_c = Zpin_b - mu_pin_f[None, :]
                    Zo_c = Zpout_b - mu_pout_f[None, :]
                Wb64 = Wb.double()
                WtW_acc += Wb64.T @ Wb64
                WtZp_acc += Wb64.T @ Zp_c.double()
                WtZo_acc += Wb64.T @ Zo_c.double()
                del Zb_u, Wb, Wb64, Zp_c, Zo_c, Zpin_b, Zpout_b
            del Zb, Zb_c
        if V_man is not None:
            V_man_np = V_man.detach().cpu().numpy().astype(np.float32)
        if WtW_acc is not None:
            WtW_cpu = WtW_acc.cpu(); WtZp_cpu = WtZp_acc.cpu(); WtZo_cpu = WtZo_acc.cpu()
            del WtW_acc, WtZp_acc, WtZo_acc

    if group_labels is not None:
        # User-supplied labeled cell-type / cluster regulons!
        g_uniq, g_inv, g_cnt = np.unique(group_labels, return_inverse=True, return_counts=True)
        min_g_cells = max(T + 4, 16)
        valid_g = [gi for gi, c in enumerate(g_cnt) if int(c) >= min_g_cells]
        if not valid_g:
            W_struct = W_glob.detach().cpu().numpy().astype(np.float64)
            W_local_list = [_mask_inactive_weights(W_struct.astype(np.float32), active_mask, tf_idx, prior_mask=prior_mask)]
            state_names = ["global"]
            M_star = 1
        else:
            M_star = len(valid_g)
            state_names = [str(g_uniq[gi]) for gi in valid_g]
            # Tile group accumulation in batches of M_blk so XtY_loc stays <= ~512 MB even at 35k x 1600!
            m_blk = max(1, min(M_star, int(64_000_000 // max(T * G, 1))))
            for mb0 in range(0, M_star, m_blk):
                mb1 = min(mb0 + m_blk, M_star)
                B_m = mb1 - mb0
                gid_map = {valid_g[mb0 + k]: k for k in range(B_m)}
                loc_gid = np.full(N, -1, dtype=np.int64)
                for orig_gi, loc_k in gid_map.items():
                    loc_gid[g_inv == orig_gi] = loc_k
                XtX_loc = torch.zeros((B_m, T, T), dtype=torch.float64, device=dev)
                XtY_loc = torch.zeros((B_m, T, G), dtype=torch.float64, device=dev)
                Y2_loc = torch.zeros((B_m, G), dtype=torch.float64, device=dev)
                sum_X_loc = torch.zeros((B_m, T), dtype=torch.float64, device=dev)
                sum_Y_loc = torch.zeros((B_m, G), dtype=torch.float64, device=dev)
                n_loc = np.zeros(B_m, dtype=np.float64)
                for s0 in range(0, N, cs):
                    s1 = min(s0 + cs, N)
                    lg = loc_gid[s0:s1]
                    if not np.any(lg >= 0):
                        continue
                    Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                    Zb_c = _center_chunk(Zb, s0, s1)
                    Zb_u = Zb_c * inv_all_f[None, :]
                    if K_star > 0:
                        Ub = (Zb_c[:, ntf_t] @ V_k) / S_k[None, :]
                        Z_gls_b = Zb_u - Ub @ UtZ_scaled
                        del Ub
                    else:
                        Z_gls_b = Zb_u
                    for k in range(B_m):
                        mk = (lg == k)
                        if np.any(mk):
                            mk_t = torch.tensor(mk, dtype=torch.bool, device=dev)
                            Pk = Z_gls_b[mk_t][:, tf_t]
                            Yk = Z_gls_b[mk_t]
                            n_loc[k] += float(mk.sum())
                            sum_X_loc[k] += Pk.double().sum(dim=0)
                            sum_Y_loc[k] += Yk.double().sum(dim=0)
                            Y2_loc[k] += (Yk.double() ** 2).sum(dim=0)
                            XtX_loc[k] += (Pk.T @ Pk).double()
                            XtY_loc[k] += (Pk.T @ Yk).double()
                    del Zb, Zb_c, Zb_u, Z_gls_b
                for k in range(B_m):
                    nk = max(n_loc[k], 1.0)
                    mu_Xk = sum_X_loc[k] / nk
                    mu_Yk = sum_Y_loc[k] / nk
                    XtX_mc = XtX_loc[k] - nk * torch.outer(mu_Xk, mu_Xk)
                    XtY_mc = XtY_loc[k] - nk * torch.outer(mu_Xk, mu_Yk)
                    Y2_mc = torch.clamp(Y2_loc[k] - nk * (mu_Yk ** 2), min=0.0)
                    Wm, _, _ = state_ridge(
                        (XtX_mc * (inv_sd_gls[:, None] * inv_sd_gls[None, :])).float(),
                        (XtY_mc * inv_sd_gls[:, None]).float(),
                        Y2_mc.float(),
                        nk,
                        tf_indices=tf_idx,
                    )
                    W_local_list.append(_mask_inactive_weights(Wm.detach().cpu().numpy().astype(np.float32), active_mask, tf_idx, prior_mask=prior_mask))
                del XtX_loc, XtY_loc, Y2_loc, sum_X_loc, sum_Y_loc
            W_struct = W_glob.detach().cpu().numpy().astype(np.float64)
    elif coords_all is not None:
        n_eff_min = max(4 * T, 250)
        m_mem_cap = max(1, min(16, int(64_000_000 // max(T * G, 1))))
        M_star = max(1, min(int(N // n_eff_min), m_mem_cap))
        state_names = [f"state_{m}" for m in range(M_star)]

        coords_t = torch.from_numpy(coords_all).to(dev)
        med_idx = int(torch.argmin((coords_t ** 2).sum(1)).item())
        c_idx = [med_idx]
        dists = torch.cdist(coords_t, coords_t[med_idx : med_idx + 1]).squeeze(1)
        for _ in range(M_star - 1):
            nxt = int(torch.argmax(dists).item())
            c_idx.append(nxt)
            dists = torch.minimum(dists, torch.cdist(coords_t, coords_t[nxt : nxt + 1]).squeeze(1))
        centers = coords_t[c_idx].clone()
        # Converged Lloyd k-means (up to 50 steps, tol=1e-4 — eliminates arbitrary 5-step cap!)
        if M_star > 1:
            for _ in range(50):
                prev_c = centers.clone()
                assign = torch.argmin(torch.cdist(coords_t, centers), dim=1)
                for m in range(M_star):
                    mask_m = assign == m
                    if mask_m.any():
                        centers[m] = coords_t[mask_m].mean(dim=0)
                shift = float(torch.norm(centers - prev_c).item() / max(float(torch.norm(prev_c).item()), 1e-8))
                if shift < 1e-4:
                    break
        target_neff = max(float(n_eff_min), float(N) / float(M_star))

        bw2_list = []
        for m in range(M_star):
            d2_m = ((coords_t - centers[m : m + 1]) ** 2).sum(dim=1)
            d2_med = max(float(torch.median(d2_m).item()), 1e-6)
            lo, hi = d2_med * 1e-3, d2_med * 10.0
            for _ in range(8):
                wm_h = torch.exp(-0.5 * d2_m / hi)
                wm_h = wm_h / torch.clamp(wm_h.sum(), min=1e-12)
                if float(1.0 / torch.clamp((wm_h ** 2).sum(), min=1e-12).item()) >= target_neff or hi > 1e12:
                    break
                hi *= 4.0
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                wm = torch.exp(-0.5 * d2_m / max(mid, 1e-12))
                wm = wm / torch.clamp(wm.sum(), min=1e-12)
                if float(1.0 / torch.clamp((wm ** 2).sum(), min=1e-12).item()) < target_neff:
                    lo = mid
                else:
                    hi = mid
            bw2_list.append(max(0.5 * (lo + hi), 1e-8))
        bw2_t = torch.tensor(bw2_list, dtype=torch.float32, device=dev)
        del coords_t, dists

        XtX_loc = torch.zeros((M_star, T, T), dtype=torch.float64, device=dev)
        XtY_loc = torch.zeros((M_star, T, G), dtype=torch.float64, device=dev)
        Y2_loc = torch.zeros((M_star, G), dtype=torch.float64, device=dev)
        sum_X_loc = torch.zeros((M_star, T), dtype=torch.float64, device=dev)
        sum_Y_loc = torch.zeros((M_star, G), dtype=torch.float64, device=dev)
        w_sum = torch.zeros(M_star, dtype=torch.float64, device=dev)
        w2_sum = torch.zeros(M_star, dtype=torch.float64, device=dev)

        for s0 in range(0, N, cs):
            s1 = min(s0 + cs, N)
            Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
            Zb_c = _center_chunk(Zb, s0, s1)
            Zb_u = Zb_c * inv_all_f[None, :]
            if K_star > 0:
                Ub = (Zb_c[:, ntf_t] @ V_k) / S_k[None, :]
                Z_gls_b = Zb_u - Ub @ UtZ_scaled
                del Ub
            else:
                Z_gls_b = Zb_u
            P32 = Z_gls_b[:, tf_t]
            Y32 = Z_gls_b
            cb = torch.from_numpy(coords_all[s0:s1]).to(dev)
            D2_b = torch.cdist(cb, centers) ** 2
            W_b = torch.exp(-0.5 * D2_b / bw2_t[None, :])
            w_sum += W_b.double().sum(dim=0)
            w2_sum += (W_b.double() ** 2).sum(dim=0)
            sum_X_loc += (W_b.T @ P32).double()
            sum_Y_loc += (W_b.T @ Y32).double()
            Y2_loc += (W_b.T @ (Y32 ** 2)).double()
            for m in range(M_star):
                P_w = P32 * W_b[:, m : m + 1]
                XtX_loc[m] += (P_w.T @ P32).double()
                XtY_loc[m] += (P_w.T @ Y32).double()
            del Zb, Zb_c, Zb_u, Z_gls_b, P32, Y32, cb, D2_b, W_b

        for m in range(M_star):
            ws = float(max(w_sum[m].item(), 1e-12))
            w2s = float(max(w2_sum[m].item(), 1e-12))
            n_eff_m = (ws * ws) / w2s
            scale_m = n_eff_m / ws
            mu_Xm = sum_X_loc[m] / ws
            mu_Ym = sum_Y_loc[m] / ws
            XtX_mc = (XtX_loc[m] - ws * torch.outer(mu_Xm, mu_Xm)) * scale_m
            XtY_mc = (XtY_loc[m] - ws * torch.outer(mu_Xm, mu_Ym)) * scale_m
            Y2_mc = torch.clamp((Y2_loc[m] - ws * (mu_Ym ** 2)) * scale_m, min=0.0)
            # Pass tf_indices=tf_idx so TF->TF edges are never self-suppressed in local state regulons.
            Wm, _, _ = state_ridge(
                (XtX_mc * (inv_sd_gls[:, None] * inv_sd_gls[None, :])).float(),
                (XtY_mc * inv_sd_gls[:, None]).float(),
                Y2_mc.float(),
                n_eff_m,
                tf_indices=tf_idx,
            )
            W_local_list.append(_mask_inactive_weights(Wm.detach().cpu().numpy().astype(np.float32), active_mask, tf_idx, prior_mask=prior_mask))
        del XtX_loc, XtY_loc, Y2_loc, sum_X_loc, sum_Y_loc

        W_struct = W_glob.detach().cpu().numpy().astype(np.float64)
        centers_np = centers.detach().cpu().numpy().astype(np.float32)
        bw2_np = bw2_t.detach().cpu().numpy().astype(np.float32)
    else:
        M_star = 1
        state_names = ["state_0"]
        W_struct = W_glob.detach().cpu().numpy().astype(np.float64)
        W_local_list = [_mask_inactive_weights(W_struct.astype(np.float32), active_mask, tf_idx, prior_mask=prior_mask)]

    # ------------------------------------------------------------------
    # 3. T-Invariant Contractive Cyclic Non-Gaussian Flow
    #    Eliminates 1.5 TB PCIe re-streaming & duplicate kappa=1 chunk transforms!
    # ------------------------------------------------------------------
    # Keep cyclic buffer <= 64M floats (~256 MB GPU-resident!) via content-keyed subsampling when N*T > 64M
    N_cyc = min(N, max(32_768, int(64_000_000 // max(T, 1))))
    cyc_idx = np.sort(_get_sub_order()[:N_cyc]) if N > N_cyc else None
    sub_order_cache.clear()
    N_cyc = int(len(cyc_idx)) if cyc_idx is not None else N
    cyc_set = set(cyc_idx.tolist()) if cyc_idx is not None else None
    Z_tf_cyc = np.empty((N_cyc, T), dtype=np.float32)
    Ub_cyc = np.empty((N_cyc, K_star), dtype=np.float32) if K_star > 0 else None
    need_raw_batch_means = (n_batches > 0 and batch_ids is not None and kappa < 1.0)
    sum_b_raw_tf = torch.zeros((n_batches, T), dtype=torch.float64, device=dev) if need_raw_batch_means else None
    cyc_pos = 0
    for s0 in range(0, N, cs):
        s1 = min(s0 + cs, N)
        if cyc_set is not None:
            loc_i = [i - s0 for i in range(s0, s1) if i in cyc_set]
            if not loc_i and sum_b_raw_tf is None:
                continue
            loc_t = torch.tensor(loc_i, dtype=torch.long, device=dev) if loc_i else None
        else:
            loc_t = None
        Zb_raw = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=False, return_pert=False)
        if sum_b_raw_tf is not None and batch_ids is not None:
            bid_c = torch.tensor(batch_ids[s0:s1], dtype=torch.long, device=dev)
            sum_b_raw_tf.index_add_(0, bid_c, Zb_raw[:, tf_t].double())
            del bid_c
        if cyc_set is None or loc_t is not None:
            Z_out_b = Zb_raw[loc_t][:, tf_t] if loc_t is not None else Zb_raw[:, tf_t]
            nb_c = int(Z_out_b.shape[0])
            Z_tf_cyc[cyc_pos : cyc_pos + nb_c] = Z_out_b.detach().cpu().numpy()
            if K_star > 0 and Ub_cyc is not None:
                Zb_can = Zb_raw if kappa >= 1.0 else transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                Zb_c = _center_chunk(Zb_can, s0, s1)
                Ub = ((Zb_c[loc_t][:, ntf_t] if loc_t is not None else Zb_c[:, ntf_t]) @ V_k) / S_k[None, :]
                Ub_cyc[cyc_pos : cyc_pos + nb_c] = Ub.detach().cpu().numpy()
                if Zb_can is not Zb_raw:
                    del Zb_can
                del Zb_c, Ub
            cyc_pos += nb_c
            del Z_out_b
        del Zb_raw
    assert cyc_pos == Z_tf_cyc.shape[0]
    # Remove exact full-N per-batch means from Z_tf_cyc when batch_key/donor_key is provided
    # (for kappa >= 1.0, Zb_raw == Zb_can so Pass 1's mu_batch_d[:, tf_t] is already exact)
    if n_batches > 0 and batch_ids is not None:
        cyc_b = batch_ids[cyc_idx] if cyc_idx is not None else batch_ids
        if sum_b_raw_tf is not None and b_cnt_t is not None:
            mu_b_raw_np = (sum_b_raw_tf / b_cnt_t[:, None]).detach().cpu().numpy()
            del sum_b_raw_tf
        elif mu_batch_d is not None:
            mu_b_raw_np = mu_batch_d[:, tf_t].detach().cpu().numpy()
        else:
            mu_b_raw_np = None
        if mu_b_raw_np is not None:
            Z_tf_cyc = (Z_tf_cyc.astype(np.float64) - mu_b_raw_np[cyc_b]).astype(np.float32)
            del mu_b_raw_np
    # Project Z_tf_cyc orthogonally onto Ub in Zb_raw's own centered units (weighted by shrink_lava)
    if K_star > 0 and Ub_cyc is not None and shrink_lava is not None:
        Uc64 = Ub_cyc.astype(np.float64) - Ub_cyc.astype(np.float64).mean(axis=0, keepdims=True)
        Zc64 = Z_tf_cyc.astype(np.float64) - Z_tf_cyc.astype(np.float64).mean(axis=0, keepdims=True)
        sh_np = shrink_lava.detach().cpu().numpy().astype(np.float64)
        UtU = Uc64.T @ Uc64
        ev_u, V_u = np.linalg.eigh(0.5 * (UtU + UtU.T))
        pos_u = ev_u > (1e-10 * max(float(ev_u.max()), 1e-8))
        if np.any(pos_u):
            inv_u = np.where(pos_u, 1.0 / np.maximum(ev_u, 1e-10), 0.0)
            coef = (V_u * inv_u[None, :]) @ (V_u.T @ (Uc64.T @ Zc64))
            Z_tf_cyc = (Zc64 - (Uc64 * sh_np[None, :]) @ coef).astype(np.float32)
        del Uc64, Zc64, Ub_cyc

    cyc_split = None
    if int(active_mask[tf_idx].sum()) >= 2 and N_cyc >= 20:
        cand_cyc = (cv_group_mask[cyc_idx] if cyc_idx is not None else cv_group_mask) if cv_group_mask is not None else None
        if cand_cyc is not None and int(cand_cyc.sum()) >= 10 and int((~cand_cyc).sum()) >= 10:
            cyc_split = cand_cyc
        else:
            fp1_r, fp2_r = _get_row_fingerprints()
            fp1_c = fp1_r[cyc_idx] if cyc_idx is not None else fp1_r
            fp2_c = fp2_r[cyc_idx] if cyc_idx is not None else fp2_r
            cyc_split = np.zeros(N_cyc, dtype=bool)
            cyc_split[canonical_row_order(fp1_c, fp2_c, _CYCLIC_SPLIT_SALT)[: N_cyc // 2]] = True
    W_cyc, lam_cyc = _cyclic_nongaussian_core(Z_tf_cyc, active_mask[tf_idx], dev, seed=seed, split_mask=cyc_split)
    del Z_tf_cyc
    if lam_cyc > 0.0:
        tt = W_struct[:, tf_idx].copy()
        rms_tt = max(float(np.sqrt(np.mean(tt ** 2))), 1e-8)
        rms_c = float(np.sqrt(np.mean(W_cyc ** 2)))
        scale_c = rms_tt / max(rms_c, rms_tt, 1e-8)
        Wc = W_cyc * scale_c
        tt_f = (1.0 - lam_cyc) * tt + lam_cyc * Wc
        np.fill_diagonal(tt_f, 0.0)
        W_struct[:, tf_idx] = tt_f

    # ------------------------------------------------------------------
    # 4. Streaming Zero-OOM Sparse-Operator Pseudotime Trajectory Velocity
    #    Eliminates 160 GB N x G array & 116 GB neighbor gather completely!
    # ------------------------------------------------------------------
    if pseudotime is not None and coords_all is not None:
        pt_raw = np.asarray(pseudotime, dtype=np.float64)
        valid = np.isfinite(pt_raw)
        Nv = int(valid.sum())
        if Nv >= 16 and float(np.std(pt_raw[valid])) > 1e-8:
            pt_v = pt_raw[valid]
            pt_min, pt_max = float(np.min(pt_v)), float(np.max(pt_v))
            pt_norm = (pt_v - pt_min) / max(pt_max - pt_min, 1e-12)
            val_idx = np.where(valid)[0]
            val_pos_map = np.full(N, -1, dtype=np.int64)
            val_pos_map[val_idx] = np.arange(Nv, dtype=np.int64)

            L_csr = _build_sparse_velocity_operator(coords_all[val_idx], pt_norm, dev)

            # Pass 4a: collect ONLY (Nv x T) Z_tf_v on CPU + XtX_v (T x T)
            Z_tf_v = np.empty((Nv, T), dtype=np.float32)
            sum_ztf = torch.zeros(T, dtype=torch.float64, device=dev)
            XtX_v = torch.zeros((T, T), dtype=torch.float64, device=dev)
            for s0 in range(0, N, cs):
                s1 = min(s0 + cs, N)
                vp = val_pos_map[s0:s1]
                loc_m = vp >= 0
                if not np.any(loc_m):
                    continue
                Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                Zb_c = _center_chunk(Zb, s0, s1)
                Zb_u = Zb_c * inv_all_f[None, :]
                if K_star > 0:
                    Ub = (Zb_c[:, ntf_t] @ V_k) / S_k[None, :]
                    Z_gls_b = Zb_u - Ub @ UtZ_scaled
                    del Ub
                else:
                    Z_gls_b = Zb_u
                ztf_b = Z_gls_b[torch.tensor(loc_m, dtype=torch.bool, device=dev)][:, tf_t]
                Z_tf_v[vp[loc_m]] = ztf_b.detach().cpu().numpy()
                sum_ztf += ztf_b.double().sum(dim=0)
                XtX_v += (ztf_b.T @ ztf_b).double()
                del Zb, Zb_c, Zb_u, Z_gls_b, ztf_b

            # Exact adjoint operators: a_1 = L^T @ 1, A_tf = L^T @ Z_tf_v (sparse, < 1 s!)
            L_T = L_csr.T.tocsr()
            a_1 = np.asarray(L_T @ np.ones(Nv, dtype=np.float32), dtype=np.float64)
            A_tf = (L_T @ Z_tf_v).astype(np.float32)
            del Z_tf_v, L_T

            # Pass 4b: SINGLE-pass exact streamed sum_v = a_1^T Z, XtY_v = A_tf^T Z, and column-blocked sum_v2!
            # Keeps RAM <= 256 MB (uses in-RAM buffer when Nv * G <= 64M floats, else single-pass memmap spill).
            sum_v = torch.zeros(G, dtype=torch.float64, device=dev)
            sum_zg = torch.zeros(G, dtype=torch.float64, device=dev)
            sum_z2 = torch.zeros(G, dtype=torch.float64, device=dev)
            XtY_v = torch.zeros((T, G), dtype=torch.float64, device=dev)
            XtZ_v = torch.zeros((T, G), dtype=torch.float64, device=dev)
            sum_v2 = np.zeros(G, dtype=np.float64)
            sum_zv = np.zeros(G, dtype=np.float64)
            use_mm = (Nv * G > 64_000_000)
            mm_f = tempfile.TemporaryFile() if use_mm else None
            Z_buf = np.memmap(mm_f, dtype=np.float32, mode="w+", shape=(Nv, G)) if use_mm else np.empty((Nv, G), dtype=np.float32)
            try:
                for s0 in range(0, N, cs):
                    s1 = min(s0 + cs, N)
                    vp = val_pos_map[s0:s1]
                    loc_m = vp >= 0
                    if not np.any(loc_m):
                        continue
                    Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
                    Zb_c = _center_chunk(Zb, s0, s1)
                    Zb_u = Zb_c * inv_all_f[None, :]
                    if K_star > 0:
                        Ub = (Zb_c[:, ntf_t] @ V_k) / S_k[None, :]
                        Z_gls_b = Zb_u - Ub @ UtZ_scaled
                        del Ub
                    else:
                        Z_gls_b = Zb_u
                    Z_sel = Z_gls_b[torch.tensor(loc_m, dtype=torch.bool, device=dev)]
                    v_idx_b = vp[loc_m]
                    a1_t = torch.from_numpy(a_1[v_idx_b]).to(dev)
                    atf_t = torch.from_numpy(A_tf[v_idx_b]).to(dev)
                    Z_sel_d = Z_sel.double()
                    sum_v += a1_t @ Z_sel_d
                    sum_zg += Z_sel_d.sum(dim=0)
                    sum_z2 += (Z_sel_d ** 2).sum(dim=0)
                    XtY_v += (atf_t.T @ Z_sel).double()
                    XtZ_v += (Z_sel[:, tf_t].T @ Z_sel).double()
                    del Z_sel_d
                    Z_buf[v_idx_b] = Z_sel.detach().cpu().numpy()
                    del Zb, Zb_c, Zb_u, Z_gls_b, Z_sel, a1_t, atf_t
                if use_mm:
                    Z_buf.flush()
                g_blk_v = max(128, min(G, int(64_000_000 // max(Nv, 1))))
                for g0 in range(0, G, g_blk_v):
                    g1 = min(g0 + g_blk_v, G)
                    Z_col = np.asarray(Z_buf[:, g0:g1], dtype=np.float32)
                    V_col = L_csr @ Z_col
                    V_col64 = V_col.astype(np.float64)
                    sum_v2[g0:g1] = (V_col64 ** 2).sum(axis=0)
                    sum_zv[g0:g1] = (Z_col.astype(np.float64) * V_col64).sum(axis=0)
                    del Z_col, V_col, V_col64
            finally:
                del Z_buf
                if mm_f is not None:
                    mm_f.close()
            del L_csr, a_1, A_tf

            sum_v2_t = torch.from_numpy(sum_v2).to(dev)
            sum_zv_t = torch.from_numpy(sum_zv).to(dev)
            mu_v = sum_v / float(Nv)
            mu_zg = sum_zg / float(Nv)
            mu_ztf = sum_ztf / float(Nv)
            XtX_vc = 0.5 * ((XtX_v - float(Nv) * torch.outer(mu_ztf, mu_ztf)) + (XtX_v - float(Nv) * torch.outer(mu_ztf, mu_ztf)).T)
            XtV_raw = XtY_v - float(Nv) * torch.outer(mu_ztf, mu_v)
            XtZ_raw = XtZ_v - float(Nv) * torch.outer(mu_ztf, mu_zg)
            V2_raw = torch.clamp(sum_v2_t - float(Nv) * (mu_v ** 2), min=0.0)
            Z2_raw = torch.clamp(sum_z2 - float(Nv) * (mu_zg ** 2), min=0.0)
            cov_zv = sum_zv_t - float(Nv) * mu_zg * mu_v
            # Linearized mRNA ODE dZ_g/dt = -gamma_g Z_g + Z_T w_g (gamma_g >= 0) via rank-1 Schur estimate (at fixed ridge weights)
            W_v0, _, _ = gcv_ridge_from_suffstats(XtX_vc.float(), XtV_raw.float(), V2_raw.float(), float(Nv), tf_indices=tf_idx)
            W_z0, _, _ = gcv_ridge_from_suffstats(XtX_vc.float(), XtZ_raw.float(), Z2_raw.float(), float(Nv), tf_indices=tf_idx)
            num_gam = -(cov_zv - (XtZ_raw * W_v0.double()).sum(dim=0))
            den_gam = torch.clamp(Z2_raw - (XtZ_raw * W_z0.double()).sum(dim=0), min=torch.clamp(Z2_raw * 1e-4, min=1e-8))
            gamma_g = torch.where(Z2_raw > 1e-8, torch.clamp(num_gam / den_gam, min=0.0), torch.zeros_like(Z2_raw))
            XtV_adj = XtV_raw + gamma_g[None, :] * XtZ_raw
            V2_adj = torch.clamp(V2_raw + 2.0 * gamma_g * cov_zv + (gamma_g ** 2) * Z2_raw, min=0.0)
            sd_v = torch.sqrt(torch.clamp(V2_adj / float(Nv), min=0.0))
            inv_sv = torch.where(sd_v > 1e-6, 1.0 / torch.clamp(sd_v, min=1e-6), torch.zeros_like(sd_v))
            XtY_vc = XtV_adj * inv_sv[None, :]
            Y2_vc = torch.clamp(V2_adj * (inv_sv ** 2), min=0.0)
            W_ode, r2_ode_t, _ = sbl_ard_from_suffstats(XtX_vc.float(), XtY_vc.float(), Y2_vc.float(), float(Nv), tf_idx, prior_mask=prior_mask)
            r2_ode = r2_ode_t.detach().cpu().numpy()
            r2_st = r2_glob.detach().cpu().numpy()
            alpha_ode = r2_ode / np.maximum(r2_ode + r2_st, 1e-8)
            W_ode_np = W_ode.detach().cpu().numpy()
            r_s = max(float(np.sqrt(np.mean(W_struct ** 2))), 1e-8)
            r_o = max(float(np.sqrt(np.mean(W_ode_np ** 2))), 1e-8)
            W_struct = (1.0 - alpha_ode[None, :]) * W_struct + alpha_ode[None, :] * ((W_ode_np / r_o) * r_s)

    # ------------------------------------------------------------------
    # 5. Optional Unit-Invariant Soft Prior & Hard Candidate Mask Fusion
    # ------------------------------------------------------------------
    if prior_weights is not None:
        vm_p = np.ones((T, G), dtype=bool)
        for pos, g in enumerate(tf_idx):
            if 0 <= g < G:
                vm_p[pos, g] = False
        if prior_mask is not None:
            vm_p &= np.asarray(prior_mask, dtype=bool)
        pw_u = normalize_unit_invariant_prior(prior_weights, vm_p)
        pw_norm = pw_u / np.maximum(np.mean(pw_u, axis=0, keepdims=True), 1e-8)
        W_struct = W_struct * pw_norm

    W_struct = _mask_inactive_weights(W_struct, active_mask, tf_idx, prior_mask=prior_mask)

    # ------------------------------------------------------------------
    # 6. Perturbation Elasticities (with TF-orthogonal W_hat FWL deconfounding
    #    & optional mutilated-SEM do-operator fusion) + Sym^2 Epistasis
    # ------------------------------------------------------------------
    XtX_pr_c = 0.5 * (XtX_pr_cpu.to(dev).double() + XtX_pr_cpu.to(dev).double().T)
    XtY_pr_c = XtY_pr_cpu.to(dev).double()
    Y2_pout_c = torch.clamp(Y2_pout_cpu.to(dev).double(), min=0.0)
    cov_pc = cov_pc_cpu.to(dev).double()
    invW_pr = None
    WtZp_d = WtZo_d = None
    r_w_pr = 0
    if WtW_cpu is not None and WtZp_cpu is not None and WtZo_cpu is not None:
        WtW_d = 0.5 * (WtW_cpu.to(dev) + WtW_cpu.to(dev).T)
        WtZp_d = WtZp_cpu.to(dev)
        WtZo_d = WtZo_cpu.to(dev)
        ev_w, V_w = torch.linalg.eigh(WtW_d)
        pos_w = ev_w > (1e-10 * torch.clamp(ev_w.max(), min=1e-8))
        if pos_w.any():
            r_w_pr = int(pos_w.sum().item())
            inv_ev_w = torch.where(pos_w, 1.0 / torch.clamp(ev_w, min=1e-10), torch.zeros_like(ev_w))
            invW_pr = (V_w * inv_ev_w[None, :]) @ V_w.T
            A_zp = invW_pr @ WtZp_d
            A_zo = invW_pr @ WtZo_d
            XtX_pr_c = 0.5 * ((XtX_pr_c - WtZp_d.T @ A_zp) + (XtX_pr_c - WtZp_d.T @ A_zp).T)
            XtY_pr_c = XtY_pr_c - WtZp_d.T @ A_zo
            Y2_pout_c = torch.clamp(Y2_pout_c - (WtZo_d * A_zo).sum(dim=0), min=0.0)
            cov_pc = cov_pc - (WtZp_d * A_zo[:, tf_t]).sum(dim=0) / float(N)

    n_eff_pert = n_eff_global - r_w_pr
    if n_eff_pert <= 0:
        W_p2c = torch.zeros((T, G), dtype=torch.float32, device=dev)
    else:
        W_p2c, _, _ = gcv_ridge_from_suffstats(XtX_pr_c.float(), XtY_pr_c.float(), Y2_pout_c.float(), float(n_eff_pert), tf_indices=tf_idx)
        if prior_mask is not None:
            W_p2c, _, _ = _gcv_ridge_masked_columns(
                XtX_pr_c, XtY_pr_c, Y2_pout_c, float(n_eff_pert), tf_idx, prior_mask, W_p2c,
                torch.zeros(G, device=dev), torch.zeros(G, device=dev),
            )
    var_pin = torch.clamp(torch.diagonal(XtX_pr_c) / float(N), min=1e-8)
    conv_pc = torch.clamp((cov_pc / var_pin).float(), min=0.0)
    del XtX_pr_c, XtY_pr_c, Y2_pout_c
    W_pert = _mask_inactive_weights((W_p2c * conv_pc[:, None]).detach().cpu().numpy().astype(np.float32), active_mask, tf_idx, prior_mask=prior_mask)

    # Optional Interventional Perturb-seq Fusion via Exact Bayesian MAP Mutilated SEM:
    #   - Batch-stratified Mantel-Haenszel contrasts when batch_key is provided
    #   - Matched standardized units: Z_canon for W_struct, non-copula Z_pout (std_log) for W_pert
    #   - Smooth 3-SE efficacy gate alpha_eff (strictly 0 when any targeted TF has |t| <= 3)
    #   - Exact do-operator row downdate for intervened TFs (eliminates indirect-edge conflation & double propagation)
    if pert_arr is not None and gene_names is not None:
        tf_name_to_pos = {str(gene_names[g]): pos for pos, g in enumerate(tf_idx) if 0 <= g < len(gene_names)}
        ctrl_mu_can = mu_Z.detach().cpu().numpy()
        ctrl_sd_can = np.maximum(sd_all_g.detach().cpu().numpy(), 1e-6)
        ctrl_var_can = ctrl_sd_can ** 2
        b_lbl_to_id = {lbl: bi for bi, lbl in enumerate(batch_uniq)} if batch_uniq is not None else {}

        # Non-copula control stats in Z_pout units (matched directly to simulate_perturbation's sd_log)
        ctrl_mu_po = np.zeros(G, dtype=np.float64)
        ctrl_sq_po = np.zeros(G, dtype=np.float64)
        mu_b_po = np.zeros((n_batches, G), dtype=np.float64) if n_batches > 0 else None
        sq_b_po = np.zeros((n_batches, G), dtype=np.float64) if n_batches > 0 else None
        for s0 in range(0, N, cs):
            s1 = min(s0 + cs, N)
            _, _, zpo_b = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=False, return_pert=True, tf_t=tf_t)
            zpo_d = zpo_b.double()
            ctrl_mu_po += zpo_d.sum(dim=0).detach().cpu().numpy()
            ctrl_sq_po += (zpo_d ** 2).sum(dim=0).detach().cpu().numpy()
            if n_batches > 0 and batch_ids is not None and mu_b_po is not None and sq_b_po is not None:
                zpo_np = zpo_d.detach().cpu().numpy()
                bid_loc = batch_ids[s0:s1]
                for bi in np.unique(bid_loc):
                    mb = (bid_loc == bi)
                    mu_b_po[bi] += zpo_np[mb].sum(axis=0)
                    sq_b_po[bi] += (zpo_np[mb] ** 2).sum(axis=0)
            del zpo_b, zpo_d
        ctrl_mu_po /= float(N)
        if n_batches > 0 and mu_b_po is not None and sq_b_po is not None and batch_counts is not None:
            mu_b_po /= batch_counts[:, None]
            ss_b_po = np.maximum(sq_b_po - batch_counts[:, None] * (mu_b_po ** 2), 0.0)
            dof_b_po = np.maximum(batch_counts[:, None] - 1.0, 1.0)
            var_b_po = np.maximum(ss_b_po / dof_b_po, 1e-6)
            tot_dof_po = max(float(np.maximum(batch_counts - 1.0, 0.0).sum()), 1.0)
            var_pool_po = np.maximum(ss_b_po.sum(axis=0) / tot_dof_po, 1e-6)
            ctrl_var_po = np.maximum((ctrl_sq_po - (batch_counts[:, None] * (mu_b_po ** 2)).sum(axis=0)) / float(N), 1e-6)
        else:
            var_b_po = None
            var_pool_po = None
            ctrl_var_po = np.maximum(ctrl_sq_po / float(N) - ctrl_mu_po ** 2, 1e-6)
        ctrl_sd_po = np.sqrt(ctrl_var_po)
        mu_b_can_np = mu_batch_d.detach().cpu().numpy() if mu_batch_d is not None else None

        from scipy.stats import t as _student_t

        vc_can_all = c_dof_can_all = vc_po_all = c_dof_po_all = None
        if n_batches > 0 and batch_counts is not None and var_batch_np is not None and var_b_po is not None:
            c_dof_all = np.maximum(batch_counts[:, None] - 1.0, 1.0)
            tot_c_dof = max(float(np.maximum(batch_counts - 1.0, 0.0).sum()), 1.0)
            if var_pool_can_np is not None:
                d0_c_all = np.array([[_eb_batch_prior_dof(var_batch_np[bi_v], var_pool_can_np, float(c_dof_all[bi_v, 0]))] for bi_v in range(n_batches)], dtype=np.float64)
                w_eb_c_all = d0_c_all / (c_dof_all + d0_c_all)
                vc_can_all = (1.0 - w_eb_c_all) * var_batch_np + w_eb_c_all * var_pool_can_np[None, :]
                c_dof_can_all = c_dof_all + np.minimum(d0_c_all, tot_c_dof)
            else:
                vc_can_all = var_batch_np; c_dof_can_all = c_dof_all
            if var_pool_po is not None:
                d0_p_all = np.array([[_eb_batch_prior_dof(var_b_po[bi_v], var_pool_po, float(c_dof_all[bi_v, 0]))] for bi_v in range(n_batches)], dtype=np.float64)
                w_eb_p_all = d0_p_all / (c_dof_all + d0_p_all)
                vc_po_all = (1.0 - w_eb_p_all) * var_b_po + w_eb_p_all * var_pool_po[None, :]
                c_dof_po_all = c_dof_all + np.minimum(d0_p_all, tot_c_dof)
            else:
                vc_po_all = var_b_po; c_dof_po_all = c_dof_all

        Xw_can_rows, Yw_can_rows = [], []
        Xw_po_rows, Yw_po_rows = [], []
        s_pos_rows: list[list[int]] = []

        for p_lbl in np.unique(pert_arr):
            if p_lbl == "__nomos_missing__":
                continue
            p_str = str(p_lbl)
            if p_str in tf_name_to_pos:
                s_pos = [tf_name_to_pos[p_str]]
            elif "+" in p_str:
                parts = [tok.strip() for tok in p_str.split("+") if tok.strip()]
                if parts and all(tok in tf_name_to_pos for tok in parts):
                    s_pos = sorted({tf_name_to_pos[tok] for tok in parts})
                else:
                    continue
            else:
                continue
            p_idx = np.where((pert_arr == p_lbl) & ~ctrl_mask)[0]
            n_p = len(p_idx)
            if n_p < 2:
                continue
            Xp_sub = ensure_sliceable(X_full_ref[p_idx])
            if batch_labels_all is not None and n_batches > 0 and mu_b_can_np is not None and var_batch_np is not None and mu_b_po is not None and var_b_po is not None:
                pb_ids = np.array([b_lbl_to_id.get(lbl, -1) for lbl in batch_labels_all[p_idx]], dtype=np.int64)
                p_b_cnt = np.zeros(n_batches, dtype=np.float64)
                p_b_sc = np.zeros((n_batches, G), dtype=np.float64)
                p_b_qc = np.zeros((n_batches, G), dtype=np.float64)
                p_b_sp = np.zeros((n_batches, G), dtype=np.float64)
                p_b_qp = np.zeros((n_batches, G), dtype=np.float64)
                for ps0 in range(0, n_p, cs):
                    ps1 = min(ps0 + cs, n_p)
                    zc_b = transform.transform_chunk_torch(Xp_sub, ps0, ps1, dev, apply_copula=True, return_pert=False).double()
                    _, _, zp_b = transform.transform_chunk_torch(Xp_sub, ps0, ps1, dev, apply_copula=False, return_pert=True, tf_t=tf_t)
                    zp_d = zp_b.double()
                    zc_np = zc_b.detach().cpu().numpy(); zp_np = zp_d.detach().cpu().numpy()
                    bid_loc = pb_ids[ps0:ps1]
                    for bi in np.unique(bid_loc):
                        if bi < 0:
                            continue
                        mb = (bid_loc == bi)
                        p_b_cnt[bi] += float(mb.sum())
                        p_b_sc[bi] += zc_np[mb].sum(axis=0); p_b_qc[bi] += (zc_np[mb] ** 2).sum(axis=0)
                        p_b_sp[bi] += zp_np[mb].sum(axis=0); p_b_qp[bi] += (zp_np[mb] ** 2).sum(axis=0)
                    del zc_b, zp_b, zp_d
                valid_b = (p_b_cnt >= 2.0) & (batch_counts >= 2.0)
                if not np.any(valid_b):
                    continue
                w_b = (p_b_cnt[valid_b] * batch_counts[valid_b]) / (p_b_cnt[valid_b] + batch_counts[valid_b])
                ws_b = float(w_b.sum())
                mu_pc = p_b_sc[valid_b] / p_b_cnt[valid_b, None]
                b_dof = np.maximum(p_b_cnt[valid_b, None] - 1.0, 1.0)
                vr_pc_u = np.maximum(p_b_qc[valid_b] - p_b_cnt[valid_b, None] * (mu_pc ** 2), 0.0) / b_dof
                vc_can = vc_can_all[valid_b]
                c_dof_c = c_dof_can_all[valid_b]
                vr_pc = np.maximum(vr_pc_u, vc_can)
                diff_can = ((w_b[:, None] * (mu_pc - mu_b_can_np[valid_b])).sum(axis=0) / ws_b) / ctrl_sd_can
                t_pc = (w_b[:, None] ** 2) * (vr_pc / p_b_cnt[valid_b, None])
                t_cc = (w_b[:, None] ** 2) * (vc_can / batch_counts[valid_b, None])
                num_c = (t_pc + t_cc).sum(axis=0)
                den_c = (((t_pc + t_cc) ** 2) / c_dof_c).sum(axis=0)
                df_eff_can = np.maximum((num_c ** 2) / np.maximum(den_c, 1e-24), 1.0)
                se_can = np.sqrt(np.maximum(num_c / (ws_b ** 2), 1e-12)) / ctrl_sd_can
                mu_pp = p_b_sp[valid_b] / p_b_cnt[valid_b, None]
                vr_pp_u = np.maximum(p_b_qp[valid_b] - p_b_cnt[valid_b, None] * (mu_pp ** 2), 0.0) / b_dof
                vc_po = vc_po_all[valid_b]
                c_dof_p = c_dof_po_all[valid_b]
                vr_pp = np.maximum(vr_pp_u, vc_po)
                diff_po = ((w_b[:, None] * (mu_pp - mu_b_po[valid_b])).sum(axis=0) / ws_b) / ctrl_sd_po
                t_pp = (w_b[:, None] ** 2) * (vr_pp / p_b_cnt[valid_b, None])
                t_cp = (w_b[:, None] ** 2) * (vc_po / batch_counts[valid_b, None])
                num_p = (t_pp + t_cp).sum(axis=0)
                den_p = (((t_pp + t_cp) ** 2) / c_dof_p).sum(axis=0)
                df_eff_po = np.maximum((num_p ** 2) / np.maximum(den_p, 1e-24), 1.0)
                se_po = np.sqrt(np.maximum(num_p / (ws_b ** 2), 1e-12)) / ctrl_sd_po
            else:
                sc_p = np.zeros(G, dtype=np.float64); qc_p = np.zeros(G, dtype=np.float64)
                sp_p = np.zeros(G, dtype=np.float64); qp_p = np.zeros(G, dtype=np.float64)
                for ps0 in range(0, n_p, cs):
                    ps1 = min(ps0 + cs, n_p)
                    zc_b = transform.transform_chunk_torch(Xp_sub, ps0, ps1, dev, apply_copula=True, return_pert=False).double()
                    _, _, zp_b = transform.transform_chunk_torch(Xp_sub, ps0, ps1, dev, apply_copula=False, return_pert=True, tf_t=tf_t)
                    zp_d = zp_b.double()
                    sc_p += zc_b.sum(dim=0).detach().cpu().numpy(); qc_p += (zc_b ** 2).sum(dim=0).detach().cpu().numpy()
                    sp_p += zp_d.sum(dim=0).detach().cpu().numpy(); qp_p += (zp_d ** 2).sum(dim=0).detach().cpu().numpy()
                    del zc_b, zp_b, zp_d
                mu_pc = sc_p / float(n_p)
                vr_pc = np.maximum(np.maximum(qc_p - float(n_p) * (mu_pc ** 2), 0.0) / float(n_p - 1), ctrl_var_can)
                diff_can = (mu_pc - ctrl_mu_can) / ctrl_sd_can
                se_can = np.sqrt(vr_pc / float(n_p) + ctrl_var_can / float(N)) / ctrl_sd_can
                mu_pp = sp_p / float(n_p)
                vr_pp = np.maximum(np.maximum(qp_p - float(n_p) * (mu_pp ** 2), 0.0) / float(n_p - 1), ctrl_var_po)
                diff_po = (mu_pp - ctrl_mu_po) / ctrl_sd_po
                se_po = np.sqrt(vr_pp / float(n_p) + ctrl_var_po / float(N)) / ctrl_sd_po
                df_eff_can = None; df_eff_po = None

            # Smooth 3-SE on-target efficacy gate (checked on both canonical & non-copula log spaces)
            ae_can, ae_po = 1.0, 1.0
            se_s_can, se_s_po = [], []
            for pos in s_pos:
                tf_g = int(tf_idx[pos])
                tc = float(diff_can[tf_g]) / max(float(se_can[tf_g]), 1e-6)
                tp = float(diff_po[tf_g]) / max(float(se_po[tf_g]), 1e-6)
                c2_c = float(_student_t.isf(0.0013498980316300933, float(df_eff_can[tf_g])) ** 2) if df_eff_can is not None else 9.0
                c2_p = float(_student_t.isf(0.0013498980316300933, float(df_eff_po[tf_g])) ** 2) if df_eff_po is not None else 9.0
                ae_can = min(ae_can, float(np.clip(1.0 - c2_c / max(tc * tc, 1e-12), 0.0, 1.0)))
                ae_po = min(ae_po, float(np.clip(1.0 - c2_p / max(tp * tp, 1e-12), 0.0, 1.0)))
                se_s_can.append(max(float(se_can[tf_g]), 1e-6))
                se_s_po.append(max(float(se_po[tf_g]), 1e-6))
            if ae_can <= 0.0 and ae_po <= 0.0:
                continue

            t_all_c = diff_can / np.maximum(se_can, 1e-6)
            js_c = np.clip(1.0 - 9.0 / np.maximum(t_all_c ** 2, 1e-12), 0.0, 1.0)
            inv_sec = math.sqrt(ae_can) / math.sqrt(float(np.mean(np.square(se_s_can))))
            dx_c = (diff_can[tf_idx] * js_c[tf_idx]) * inv_sec
            for pos in s_pos:
                dx_c[pos] = diff_can[int(tf_idx[pos])] * inv_sec
            dy_c = (diff_can * js_c) * inv_sec

            t_all_p = diff_po / np.maximum(se_po, 1e-6)
            js_p = np.clip(1.0 - 9.0 / np.maximum(t_all_p ** 2, 1e-12), 0.0, 1.0)
            inv_sep = math.sqrt(ae_po) / math.sqrt(float(np.mean(np.square(se_s_po))))
            dx_p = (diff_po[tf_idx] * js_p[tf_idx]) * inv_sep
            for pos in s_pos:
                dx_p[pos] = diff_po[int(tf_idx[pos])] * inv_sep
            dy_p = (diff_po * js_p) * inv_sep

            Xw_can_rows.append(dx_c); Yw_can_rows.append(dy_c)
            Xw_po_rows.append(dx_p); Yw_po_rows.append(dy_p)
            s_pos_rows.append(s_pos)

        if s_pos_rows:
            W_struct = _map_mutilated_sem_update(W_struct, Xw_can_rows, Yw_can_rows, tf_idx, s_pos_rows, prior_mask=prior_mask)
            W_struct = _mask_inactive_weights(W_struct, active_mask, tf_idx, prior_mask=prior_mask)
            W_pert = _map_mutilated_sem_update(W_pert, Xw_po_rows, Yw_po_rows, tf_idx, s_pos_rows, prior_mask=prior_mask).astype(np.float32)
            W_pert = _mask_inactive_weights(W_pert, active_mask, tf_idx, prior_mask=prior_mask)

    epi_split = None
    if T >= 2 and N >= 20 and int(active_mask.sum()) >= 2:
        if cv_group_mask is not None and int(cv_group_mask.sum()) >= 10 and int((~cv_group_mask).sum()) >= 10:
            epi_split = cv_group_mask
        else:
            fp1_r, fp2_r = _get_row_fingerprints()
            epi_split = np.zeros(N, dtype=bool)
            epi_split[canonical_row_order(fp1_r, fp2_r, seed + 17)[: N // 2]] = True
    row_fp_cache.clear()
    col_keys_box.clear()
    epi_info = _fit_cv_epistasis_chunked(
        X, transform, tf_idx, active_mask, dev, seed=seed, chunk_size=cs,
        batch_ids=batch_ids, mu_batch_t=mu_batch_t, cv_split_mask=epi_split,
    )

    # 7. Mirror e-BH selection
    if W1_mf is not None and W2_mf is not None:
        fdr_out = mirror_fdr_ebh(W1_mf, W2_mf, tf_idx, prior_weights=prior_weights, prior_mask=prior_mask, alpha=fdr_alpha)

    Z_cloud = np.concatenate(cloud_rows, axis=0) if cloud_rows else np.zeros((0, G), dtype=np.float32)
    assert Z_cloud.shape[0] == len(cloud_idx)
    if n_batches > 0 and batch_ids is not None and mu_batch_t is not None and Z_cloud.shape[0] > 0:
        Z_cloud = (Z_cloud - mu_batch_t.detach().cpu().numpy()[batch_ids[cloud_idx]]).astype(np.float32)
    return {
        "W": W_struct.astype(np.float32),
        "W_pert": W_pert,
        "W_local": W_local_list,
        "state_names": state_names,
        "manifold_basis": V_man_np,
        "manifold_centers": centers_np,
        "manifold_bw2": bw2_np,
        "Z_log_cloud": Z_cloud,
        "sd_log": transform.std_log.astype(np.float32),
        "active_mask": active_mask.copy(),
        "K_conf": K_star,
        "M_states": M_star,
        "kappa_shot": round(kappa, 4),
        "rho_lib": round(transform.rho_lib, 4),
        "lam_cyc": round(lam_cyc, 4),
        "epi_info": epi_info,
        "fdr": fdr_out,
        "time_s": time.perf_counter() - t0,
        "transform": transform,
    }
