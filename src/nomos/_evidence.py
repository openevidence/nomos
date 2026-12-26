"""Deterministic multi-parent deconfounded e-values, randomization inference, and e-BH FDR control."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.special import log_ndtr, ndtri
import torch
from ._response import _fast_eigh, _krylov_non_tf_spikes, schur_cate_partial_from_rep


def _det_median(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Deterministic median across CPU and CUDA backends."""
    if x.ndim == 1 and dim in (-1, 0):
        xs = x.sort().values
        n = xs.numel()
        if n == 0:
            return x.new_tensor(0.0)
        mid = 0.5 * (xs[(n - 1) // 2] + xs[n // 2])
        return mid.unsqueeze(0) if keepdim else mid
    xs = x.sort(dim=dim).values
    n = xs.shape[dim]
    lo = xs.select(dim, (n - 1) // 2)
    hi = xs.select(dim, n // 2)
    mid = 0.5 * (lo + hi)
    return mid.unsqueeze(dim) if keepdim else mid


def calibrate(p: np.ndarray) -> np.ndarray:
    """Calibrate p-values into exact e-values via integral_0^1 a * p^(a-1) da."""
    p = np.asarray(p, dtype=float)
    u = -np.log(np.clip(p, np.finfo(float).tiny, 1.0))
    out = np.empty_like(u)
    small = u <= np.cbrt(np.finfo(float).eps)
    out[small] = 0.5 + u[small] / 6.0
    x = u[~small]
    out[~small] = (np.expm1(x) - x) / (x * x)
    return out


def qvalues(evalues: np.ndarray, included: np.ndarray) -> np.ndarray:
    """Invert the e-BH step-up rule over included hypotheses (exact O(|E > 1|) reduction: E <= 1 always has M / (k * E) >= 1)."""
    out = np.ones(evalues.shape, dtype=np.float64)
    m_tot = int(np.count_nonzero(included))
    if m_tot == 0:
        return out
    pos_mask = included & (evalues > 1.0)
    if not np.any(pos_mask):
        return out
    e_pos = np.asarray(evalues[pos_mask], dtype=np.float64)
    order = np.argsort(-e_pos, kind="mergesort")
    k = np.arange(1, len(order) + 1, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore"):
        cutoff = float(m_tot) / e_pos[order] / k
    q_pos = np.minimum.accumulate(np.minimum(cutoff, 1.0)[::-1])[::-1]
    flat = np.empty_like(e_pos)
    flat[order] = q_pos
    out[pos_mask] = flat
    return out


def _masked_tf_partial_from_blocks(
    g_tt: torch.Tensor,
    c_tg: torch.Tensor,
    d_all: torch.Tensor,
    n_obs: int,
    tf_t: torch.Tensor,
    included_np: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Regulator-subspace partial correlation with strict column-wise mask isolation."""
    dev = g_tt.device
    t, g = c_tg.shape
    d_t = torch.diagonal(g_tt).clamp_min(1e-8).sqrt()
    r_tt = 0.5 * ((g_tt / (d_t[:, None] * d_t[None, :])) + (g_tt / (d_t[:, None] * d_t[None, :])).T)
    r_tg = c_tg / (d_t[:, None] * d_all.clamp_min(1e-8).sqrt()[None, :])

    if t <= 1:
        pcorr = r_tg.clone()
        if t == 1:
            pcorr[0, tf_t[0]] = 0.0
        p_np = np.clip(pcorr.cpu().numpy(), -0.999999, 0.999999)
        return np.where(included_np, p_np, 0.0), 0.0

    expected_unmasked = np.ones((t, g), dtype=bool)
    tf_cpu = tf_t.cpu().numpy()
    expected_unmasked[np.arange(t), tf_cpu] = False

    lam_full = float(t) / float(max(n_obs + t, 1))
    is_unmasked = np.array_equal(included_np, expected_unmasked)
    use_f32_m = (dev.type == "cuda") and (t > 512)
    if use_f32_m:
        a_f = (1.0 - lam_full) * r_tt.float() + lam_full * torch.eye(t, dtype=torch.float32, device=dev)
        chol_t, info_c = torch.linalg.cholesky_ex(a_f)
        if int(info_c.item()) == 0:
            th_tt = torch.cholesky_inverse(chol_t).double()
            df_tf = max(0.0, float(t) - lam_full * float(torch.diagonal(th_tt).sum().item()))
            if is_unmasked:
                b_mat = torch.cholesky_solve(((1.0 - lam_full) * r_tg).float(), chol_t).double()
                sig2 = (1.0 - ((1.0 - lam_full) * r_tg * b_mat).sum(dim=0)).clamp_min(1e-6)
                dt = torch.diagonal(th_tt).clamp_min(1e-12)
                pcorr = b_mat / torch.sqrt(sig2[None, :] * dt[:, None] + b_mat.square())
                p_tt = -th_tt / torch.sqrt(dt[:, None] * dt[None, :])
                p_tt.fill_diagonal_(0.0)
                pcorr[:, tf_t] = p_tt
                return np.clip(pcorr.cpu().numpy(), -0.999999, 0.999999), df_tf
            del th_tt
        a_tt = a_f
    else:
        a_tt = (1.0 - lam_full) * r_tt + lam_full * torch.eye(t, dtype=torch.float64, device=dev)
        chol_t, info_c = torch.linalg.cholesky_ex(a_tt)
        if int(info_c.item()) == 0:
            th_tt = torch.cholesky_inverse(chol_t)
            df_tf = max(0.0, float(t) - lam_full * float(torch.diagonal(th_tt).sum().item()))
            if is_unmasked:
                b_mat = torch.cholesky_solve((1.0 - lam_full) * r_tg, chol_t)
                sig2 = (1.0 - ((1.0 - lam_full) * r_tg * b_mat).sum(dim=0)).clamp_min(1e-6)
                dt = torch.diagonal(th_tt).clamp_min(1e-12)
                pcorr = b_mat / torch.sqrt(sig2[None, :] * dt[:, None] + b_mat.square())
                p_tt = -th_tt / torch.sqrt(dt[:, None] * dt[None, :])
                p_tt.fill_diagonal_(0.0)
                pcorr[:, tf_t] = p_tt
                return np.clip(pcorr.cpu().numpy(), -0.999999, 0.999999), df_tf
            del th_tt
    if int(info_c.item()) != 0:
        ev_t, v_t = _fast_eigh(r_tt)
        ev_t = ev_t.clamp_min(0.0)
        df_tf = float(((1.0 - lam_full) * ev_t / ((1.0 - lam_full) * ev_t + lam_full)).sum().item())
        if is_unmasked:
            th_tt = (v_t * (1.0 / ((1.0 - lam_full) * ev_t + lam_full))[None, :]) @ v_t.T
            b_mat = th_tt @ ((1.0 - lam_full) * r_tg)
            sig2 = (1.0 - ((1.0 - lam_full) * r_tg * b_mat).sum(dim=0)).clamp_min(1e-6)
            dt = torch.diagonal(th_tt).clamp_min(1e-12)
            pcorr = b_mat / torch.sqrt(sig2[None, :] * dt[:, None] + b_mat.square())
            p_tt = -th_tt / torch.sqrt(dt[:, None] * dt[None, :])
            p_tt.fill_diagonal_(0.0)
            pcorr[:, tf_t] = p_tt
            return np.clip(pcorr.cpu().numpy(), -0.999999, 0.999999), df_tf
    del a_tt, chol_t

    uniq_patterns, inv_grp = np.unique(included_np, axis=1, return_inverse=True)
    p_out = torch.zeros((t, g), dtype=torch.float64, device=dev)
    for p_idx in range(uniq_patterns.shape[1]):
        allowed = np.where(uniq_patterns[:, p_idx])[0]
        if allowed.size == 0:
            continue
        cols = torch.as_tensor(np.where(inv_grp == p_idx)[0], dtype=torch.long, device=dev)
        al_t = torch.as_tensor(allowed, dtype=torch.long, device=dev)
        k_s = int(al_t.numel())
        if k_s == 1:
            p_out[al_t[0], cols] = r_tg[al_t[0], cols]
            continue
        lam_s = float(k_s) / float(max(n_obs + k_s, 1))
        eye_s = torch.eye(k_s, dtype=torch.float64, device=dev)
        r_sub = r_tt[al_t][:, al_t]
        chol_s = torch.linalg.cholesky((1.0 - lam_s) * r_sub + lam_s * eye_s + 1e-10 * eye_s)
        th_s = torch.cholesky_inverse(chol_s)
        dt_s = torch.diagonal(th_s).clamp_min(1e-12)
        rtg_s = r_tg[al_t][:, cols]
        b_s = torch.cholesky_solve((1.0 - lam_s) * rtg_s, chol_s)
        sig2_s = (1.0 - ((1.0 - lam_s) * rtg_s * b_s).sum(dim=0)).clamp_min(1e-6)
        p_s = b_s / torch.sqrt(sig2_s[None, :] * dt_s[:, None] + b_s.square())
        p_out[al_t[:, None], cols[None, :]] = p_s

    p_np = np.clip(p_out.cpu().numpy(), -0.999999, 0.999999)
    return np.where(included_np, p_np, 0.0), df_tf


def _unified_whitened_pearl_channel(
    obj_cpu: torch.Tensor,
    is_gram: bool,
    n_obs: int,
    tf_t: torch.Tensor,
    included_np: np.ndarray,
    device: torch.device,
    e_tf_bar: float = 1.0,
    e_rel: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Unified Pearl and Schur CATE-RR deconfounded partial correlation across all dimensions."""
    g = int(obj_cpu.shape[1])
    non_tf = torch.ones(g, dtype=torch.bool, device=device)
    non_tf[tf_t] = False
    gn = int(non_tf.sum().item())
    act_all = torch.ones(g, dtype=torch.bool, device=device)

    if is_gram:
        tf_c = tf_t.cpu() if obj_cpu.device.type == "cpu" else tf_t
        g_tt = obj_cpu[tf_c][:, tf_c].to(device=device, dtype=torch.float64)
        c_tg = obj_cpu[tf_c, :].to(device=device, dtype=torch.float64)
        d_all = torch.diagonal(obj_cpu).to(device=device, dtype=torch.float64).clamp_min(1e-8)
        z_dev = None
    elif obj_cpu.device.type == "cpu" and obj_cpu.numel() > 15_000_000:
        z_dev = None
        tf_c = tf_t.cpu()
        ztf_f = obj_cpu[:, tf_c].to(device=device, dtype=torch.float32)
        g_tt = (ztf_f.T @ ztf_f).double()
        c_tg = torch.zeros((int(tf_t.numel()), g), dtype=torch.float64, device=device)
        d_all = torch.zeros(g, dtype=torch.float64, device=device)
        for j0 in range(0, g, 4096):
            j1 = min(g, j0 + 4096)
            zb = obj_cpu[:, j0:j1].to(device=device, dtype=torch.float32)
            c_tg[:, j0:j1] = (ztf_f.T @ zb).double()
            d_all[j0:j1] = zb.square().sum(dim=0, dtype=torch.float64)
            del zb
        d_all = d_all.clamp_min(1e-8)
        del ztf_f
    else:
        z_dev = obj_cpu.to(device)
        if z_dev.numel() > 25_000_000:
            ztf_f = z_dev[:, tf_t].float()
            g_tt = (ztf_f.T @ ztf_f).double()
            c_tg = (ztf_f.T @ z_dev.float()).double()
            d_all = z_dev.float().square().sum(dim=0, dtype=torch.float64).clamp_min(1e-8)
            del ztf_f
        else:
            z_tf = z_dev[:, tf_t].double()
            g_tt = z_tf.T @ z_tf
            c_tg = z_tf.T @ z_dev.double()
            d_all = z_dev.double().square().sum(dim=0).clamp_min(1e-8)
            del z_tf

    p_tf, df_tf0 = _masked_tf_partial_from_blocks(g_tt, c_tg, d_all, n_obs, tf_t, included_np)
    dt_unm = np.float32 if (int(tf_t.numel()) * g) > 8_000_000 else np.float64
    p_unm = np.abs(p_tf).astype(dt_unm, copy=True)
    p_dec = p_tf
    df_tf = df_tf0
    df_conf = 0.0

    if gn >= 3:
        ntf_idx = torch.where(non_tf)[0]
        if is_gram:
            sk, ut_z, tau_s_t = _krylov_non_tf_spikes(obj_cpu, ntf_idx, tf_t, act_all, n_obs, device)
            tau2 = float(tau_s_t.item()) ** 2
        elif z_dev is None:
            ms = min(n_obs, gn)
            if ms < 3:
                sk = torch.zeros(0, dtype=torch.float64, device=device)
                ut_z = torch.zeros((0, g), dtype=torch.float64, device=device)
                tau2 = 1.0
            else:
                m_dual = int(obj_cpu.shape[0])
                ntf_c = ntf_idx.cpu()
                kd = torch.zeros((m_dual, m_dual), dtype=torch.float64, device=device)
                for j0 in range(0, gn, 4096):
                    j1 = min(gn, j0 + 4096)
                    zb = obj_cpu[:, ntf_c[j0:j1]].to(device=device, dtype=torch.float32)
                    kd.add_((zb @ zb.T).double())
                    del zb
                kd = 0.5 * (kd + kd.T)
                ev_d, u_d = _fast_eigh(kd)
                ev_n = ev_d.clamp_min(0.0).flip(0)
                u_n = u_d.flip(1)
                bmp = float(ms) / float(max(n_obs, gn))
                om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
                ev_top = ev_n[:ms] if ev_n.numel() >= ms else torch.cat([ev_n, torch.zeros(ms - ev_n.numel(), device=device, dtype=torch.float64)])
                tau2 = (om * om) * max(float(_det_median(ev_top).item()), 1e-8)
                k_max = min(96, gn // 2, max(1, n_obs // 10), max(0, ms - 2))
                ks = min(int((ev_n[:ms] > tau2).sum().item()), k_max)
                if ks > 0:
                    sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                    ut_z = torch.zeros((ks, g), dtype=torch.float64, device=device)
                    uf_sel = u_n[:, :ks].float()
                    for j0 in range(0, g, 4096):
                        j1 = min(g, j0 + 4096)
                        zb = obj_cpu[:, j0:j1].to(device=device, dtype=torch.float32)
                        ut_z[:, j0:j1] = (uf_sel.T @ zb).double()
                        del zb
                    del uf_sel
                else:
                    sk = torch.zeros(0, dtype=torch.float64, device=device)
                    ut_z = torch.zeros((0, g), dtype=torch.float64, device=device)
                del kd, u_d, u_n
        else:
            z_ntf = z_dev[:, ntf_idx]
            m_dual = int(z_ntf.shape[0])
            if m_dual < gn:
                ms = min(n_obs, gn)
                if ms < 3:
                    sk = torch.zeros(0, dtype=torch.float64, device=device)
                    ut_z = torch.zeros((0, g), dtype=torch.float64, device=device)
                    tau2 = 1.0
                else:
                    kd = (z_ntf.float() @ z_ntf.float().T).double() if (m_dual * gn > 15_000_000) else (z_ntf.double() @ z_ntf.double().T)
                    kd = 0.5 * (kd + kd.T)
                    ev_d, u_d = _fast_eigh(kd)
                    ev_n = ev_d.clamp_min(0.0).flip(0)
                    u_n = u_d.flip(1)
                    bmp = float(ms) / float(max(n_obs, gn))
                    om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
                    ev_top = ev_n[:ms] if ev_n.numel() >= ms else torch.cat([ev_n, torch.zeros(ms - ev_n.numel(), device=device, dtype=torch.float64)])
                    tau2 = (om * om) * max(float(_det_median(ev_top).item()), 1e-8)
                    k_max = min(96, gn // 2, max(1, n_obs // 10), max(0, ms - 2))
                    ks = min(int((ev_n[:ms] > tau2).sum().item()), k_max)
                    if ks > 0:
                        sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                        ut_z = (u_n[:, :ks].to(z_dev.dtype).T @ z_dev).double()
                    else:
                        sk = torch.zeros(0, dtype=torch.float64, device=device)
                        ut_z = torch.zeros((0, g), dtype=torch.float64, device=device)
                    del kd, u_d, u_n
            else:
                gram_full = 0.5 * ((z_dev.double().T @ z_dev.double()) + (z_dev.double().T @ z_dev.double()).T)
                sk, ut_z, tau_s_t = _krylov_non_tf_spikes(gram_full, ntf_idx, tf_t, act_all, n_obs, device)
                tau2 = float(tau_s_t.item()) ** 2
                del gram_full
            del z_ntf

        del z_dev
        k_max = min(96, gn // 2, max(1, n_obs // 10))
        ks_eff = min(int(sk.numel()), k_max)
        if ks_eff > 0:
            ek = (sk[:ks_eff] * sk[:ks_eff]).clamp_min(1e-12)
            ut_z = ut_z[:ks_eff]
            ut_tf = ut_z[:, tf_t]
            g_sym_t = 0.5 * (g_tt + g_tt.T)
            if device.type == "cuda" and int(g_sym_t.shape[0]) > 256:
                ev_f, v_f = torch.linalg.eigh(g_sym_t.float())
                ev_rt, v_rt = ev_f.double(), v_f.double()
                del ev_f, v_f
            else:
                ev_rt, v_rt = _fast_eigh(g_sym_t)
            inv_rt = torch.where(ev_rt > 1e-6, 1.0 / ev_rt.clamp_min(1e-6), 0.0)
            r2_tf = (((ut_tf @ v_rt).square()) * inv_rt[None, :]).sum(dim=1).clamp(0.0, 1.0)
            psi = (1.0 - r2_tf).square()
            sh = ((ek - tau2).clamp_min(0.0) / ek).clamp(0.0, 0.98) * psi
            df_conf = float(sh.sum().item())

            g_tt_dec = g_tt - (ut_tf.T * sh[None, :]) @ ut_tf
            c_tg_dec = c_tg - (ut_tf.T * sh[None, :]) @ ut_z
            d_all_dec = (d_all - (sh[:, None] * ut_z.square()).sum(dim=0)).clamp_min(1e-8)
            p_d, df_tf1 = _masked_tf_partial_from_blocks(g_tt_dec, c_tg_dec, d_all_dec, n_obs, tf_t, included_np)
            np.minimum(p_unm, np.abs(p_d).astype(dt_unm, copy=False), out=p_unm)
            same_d = (p_tf * p_d) > 0.0
            p_dec = np.where(same_d, np.sign(p_tf) * np.minimum(np.abs(p_tf), np.abs(p_d)), 0.0)
            df_tf = max(df_tf0, df_tf1)
        del ut_z

        # Intersect with Schur CATE-RR partial correlation (removes dense latent confounders even when r2_tf -> 1):
        rep_tag = ("primal_gram", obj_cpu) if is_gram else ("dual_factor", obj_cpu)
        p_cate_t, kc_cate = schur_cate_partial_from_rep(rep_tag, act_all, tf_t, n_obs, device, included_np=included_np, protect_local_modules=True, e_tf_bar=e_tf_bar, e_rel=e_rel)
        if kc_cate > 0:
            pc_np = np.where(included_np, np.clip(p_cate_t.cpu().numpy(), -0.999999, 0.999999), 0.0)
            np.minimum(p_unm, np.abs(pc_np).astype(dt_unm, copy=False), out=p_unm)
            same_c = (p_dec * pc_np) > 0.0
            p_dec = np.where(same_c, np.sign(p_dec) * np.minimum(np.abs(p_dec), np.abs(pc_np)), 0.0)
            df_conf = max(df_conf, float(kc_cate))
        del p_cate_t
        if device.type == "cuda" and gn > 2000:
            torch.cuda.empty_cache()
    else:
        del z_dev

    return p_dec, p_unm, df_tf, df_conf


def conditional_ranks(
    fdr_bundle: Optional[tuple],
    n_obs: int,
    tf: np.ndarray,
    included: np.ndarray,
    device: torch.device,
    weights_ref: Optional[np.ndarray] = None,
    e_tf_bar: float = 1.0,
    e_rel: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Deterministic multi-parent IRLS-declosed, Schur-CATE-deconfounded, Huber-White calibrated e-values."""
    t_len, g = included.shape
    if not included.size or not np.any(included) or n_obs < 12 or t_len == 0 or fdr_bundle is None:
        return np.zeros_like(included, dtype=np.float64)

    is_list_fb = isinstance(fdr_bundle, list)
    _, obj_sq_cpu, obj_ln_cpu, obj_lg_cpu, v_white_sq, v_white_rt, proj_rank, is_gram = fdr_bundle[:8]
    fb_meta = fdr_bundle[8] if (len(fdr_bundle) > 8 and isinstance(fdr_bundle[8], dict)) else None
    n_eff_contrast = int(fb_meta["n_eff_contrast"]) if (fb_meta is not None and "n_eff_contrast" in fb_meta) else int(n_obs)
    n_eff_ln = int(fb_meta["n_eff_ln"]) if (fb_meta is not None and "n_eff_ln" in fb_meta) else int(n_obs)
    proj_df = float(fb_meta["proj_df"]) if (fb_meta is not None and "proj_df" in fb_meta) else float(proj_rank)
    tf_t = torch.as_tensor(tf, dtype=torch.long, device=device)
    big_fdr = (t_len * g) > 8_000_000
    dt_np = np.float32 if big_fdr else np.float64

    if callable(obj_sq_cpu):
        obj_sq_cpu = obj_sq_cpu()
    p_sq, punm_sq, df_tf1, df_c1 = _unified_whitened_pearl_channel(obj_sq_cpu, is_gram, n_eff_contrast, tf_t, included, device, e_tf_bar=e_tf_bar, e_rel=e_rel)
    if is_list_fb:
        fdr_bundle[1] = None
    del obj_sq_cpu
    if big_fdr:
        p_sq = p_sq.astype(np.float32, copy=False)

    sgn_ref = np.sign(p_sq)
    if weights_ref is not None:
        sgn_ref = np.where((p_sq * weights_ref) > 0.0, sgn_ref, 0)
    np.abs(p_sq, out=p_sq)
    p_min = p_sq
    del p_sq

    if callable(obj_ln_cpu):
        obj_ln_cpu = obj_ln_cpu()
    p_ln, punm_ln, df_tf2, df_c2 = _unified_whitened_pearl_channel(obj_ln_cpu, is_gram, n_eff_ln, tf_t, included, device, e_tf_bar=e_tf_bar, e_rel=e_rel)
    if is_list_fb:
        fdr_bundle[2] = None
    del obj_ln_cpu
    if big_fdr:
        p_ln = p_ln.astype(np.float32, copy=False)
    punm_sq += punm_ln
    del punm_ln
    sgn_ref = np.where((sgn_ref * p_ln) > 0.0, sgn_ref, 0)
    np.abs(p_ln, out=p_ln)
    np.minimum(p_min, p_ln, out=p_min)
    del p_ln

    if callable(obj_lg_cpu):
        obj_lg_cpu = obj_lg_cpu()
    p_lg, punm_lg, df_tf3, df_c3 = _unified_whitened_pearl_channel(obj_lg_cpu, is_gram, n_eff_contrast, tf_t, included, device, e_tf_bar=e_tf_bar, e_rel=e_rel)
    if is_list_fb:
        fdr_bundle[3] = None
    del obj_lg_cpu
    if big_fdr:
        p_lg = p_lg.astype(np.float32, copy=False)
    punm_sq += punm_lg
    del punm_lg
    sgn_ref = np.where((sgn_ref * p_lg) > 0.0, sgn_ref, 0)
    np.abs(p_lg, out=p_lg)
    np.minimum(p_min, p_lg, out=p_min)
    del p_lg
    p_min[sgn_ref == 0] = dt_np(0.0)
    del sgn_ref
    punm_sq *= dt_np(1.0 / 3.0)
    np.clip(punm_sq, dt_np(0.0), dt_np(0.999999), out=punm_sq)
    p_unmasked = punm_sq
    df_tf = max(df_tf1, df_tf2, df_tf3)
    df_conf = max(df_c1, df_c2, df_c3)

    nu_hom = max(float(n_obs) - proj_df - df_tf - df_conf - 3.0, 4.0)
    vw_max = np.maximum(v_white_sq.astype(dt_np, copy=False), v_white_rt.astype(dt_np, copy=False))
    if is_list_fb:
        fdr_bundle[4] = None
        fdr_bundle[5] = None
    del v_white_sq, v_white_rt
    np.maximum(vw_max, dt_np(1.0 / nu_hom), out=vw_max)
    nu_pair = np.clip(dt_np(1.0) / vw_max - dt_np(3.0), dt_np(0.0), dt_np(nu_hom))
    del vw_max

    use_gpu_q = (device.type == "cuda") and ((t_len * g) > 250_000)
    if use_gpu_q:
        sn_g = torch.as_tensor(nu_pair, dtype=torch.float32, device=device).sqrt_()
        sqrt_nu = sn_g.cpu().numpy().astype(dt_np, copy=False)
        del nu_pair
        pm_g = torch.as_tensor(p_min, dtype=torch.float32, device=device).clamp_(0.0, 0.999999)
        pm_g.atanh_().mul_(sn_g)
        z_full = pm_g.cpu().numpy().astype(dt_np, copy=False)
        del pm_g
        pu_g = torch.as_tensor(p_unmasked, dtype=torch.float32, device=device).clamp_(0.0, 0.999999)
        pu_g.atanh_().mul_(sn_g)
        z_unm = pu_g.cpu().numpy().astype(dt_np, copy=False)
        del pu_g, sn_g
        torch.cuda.empty_cache()
    else:
        sqrt_nu = np.sqrt(nu_pair)
        del nu_pair
        np.clip(p_min, dt_np(0.0), dt_np(0.999999), out=p_min)
        np.arctanh(p_min, out=p_min)
        p_min *= sqrt_nu
        z_full = p_min

        np.arctanh(p_unmasked, out=p_unmasked)
        p_unmasked *= sqrt_nu
        z_unm = p_unmasked

    z_unm_inc = z_unm[included]
    if z_unm_inc.size == 0:
        return np.zeros((t_len, g), dtype=np.float64)

    q50_hn = float(ndtri(0.75))
    q75_hn = float(ndtri(0.875))
    if use_gpu_q:
        zu_g = torch.as_tensor(z_unm_inc, dtype=torch.float32, device=device)
        qs_g = torch.quantile(zu_g, torch.tensor([0.50, 0.75], dtype=torch.float32, device=device))
        sig0 = max(1.0, float(qs_g[0].item()) / q50_hn, float(qs_g[1].item()) / q75_hn)
        del zu_g, qs_g
    else:
        sig0 = max(
            1.0,
            float(np.quantile(z_unm_inc, 0.50)) / q50_hn,
            float(np.quantile(z_unm_inc, 0.75)) / q75_hn,
        )
    del z_unm_inc
    z_sc = z_unm
    z_sc[~included] = dt_np(np.nan)
    n_row_valid = included.sum(axis=1, keepdims=True).astype(np.float64)
    n_col_valid = included.sum(axis=0, keepdims=True).astype(np.float64)
    w_row = n_row_valid / (n_row_valid + 16.0)
    w_col = n_col_valid / (n_col_valid + 16.0)

    med_r = np.full((t_len, 1), sig0, dtype=np.float64)
    has_r = n_row_valid[:, 0] > 0
    med_c = np.full((1, g), sig0, dtype=np.float64)
    has_c = n_col_valid[0, :] > 0
    q_row = max(0.75, 1.0 - 5.0 / max(math.sqrt(float(g)), 10.0))
    dn_qrow = float(ndtri(0.5 + 0.5 * q_row))
    q_col = max(0.50, 1.0 - 2.5 / max(float(t_len), 4.0))
    dn_qcol = float(ndtri(0.5 + 0.5 * q_col))
    if use_gpu_q:
        z_g = torch.as_tensor(z_sc, dtype=torch.float32, device=device)
        if np.any(has_r):
            zr_g = z_g[torch.as_tensor(has_r, device=device)]
            rq_g = torch.nanquantile(zr_g, torch.tensor([0.50, q_row], dtype=torch.float32, device=device), dim=1)
            med_r[has_r, 0] = np.maximum(
                rq_g[0].double().cpu().numpy() / q50_hn,
                rq_g[1].double().cpu().numpy() / dn_qrow,
            )
            del zr_g, rq_g
        if np.any(has_c):
            hc_idx = np.where(has_c)[0]
            qt_c = torch.tensor([0.50, q_col], dtype=torch.float32, device=device)
            c_out = np.empty(hc_idx.size, dtype=np.float64)
            for c0 in range(0, hc_idx.size, 8192):
                c1 = min(hc_idx.size, c0 + 8192)
                zc_g = z_g[:, torch.as_tensor(hc_idx[c0:c1], dtype=torch.long, device=device)]
                cq_g = torch.nanquantile(zc_g, qt_c, dim=0)
                c_out[c0:c1] = np.maximum(
                    cq_g[0].double().cpu().numpy() / q50_hn,
                    cq_g[1].double().cpu().numpy() / dn_qcol,
                )
                del zc_g, cq_g
            med_c[0, has_c] = c_out
        del z_g, z_sc
        torch.cuda.empty_cache()
    else:
        if np.any(has_r):
            r_q50 = np.nanquantile(z_sc[has_r], 0.50, axis=1) / q50_hn
            r_qhi = np.nanquantile(z_sc[has_r], q_row, axis=1) / dn_qrow
            med_r[has_r, 0] = np.maximum(r_q50, r_qhi)
        if np.any(has_c):
            c_q50 = np.nanquantile(z_sc[:, has_c], 0.50, axis=0) / q50_hn
            c_qhi = np.nanquantile(z_sc[:, has_c], q_col, axis=0) / dn_qcol
            med_c[0, has_c] = np.maximum(c_q50, c_qhi)
        del z_sc
    med_r = np.where(np.isfinite(med_r), np.maximum(med_r, sig0), sig0)
    med_c = np.where(np.isfinite(med_c), np.maximum(med_c, sig0), sig0)
    sr = ((1.0 - w_row) * sig0 + w_row * med_r).astype(dt_np)
    sc_col = ((1.0 - w_col) * sig0 + w_col * med_c).astype(dt_np)
    sig_mat = np.maximum(np.maximum(sr, sc_col), (sr * sc_col) / dt_np(max(sig0, 1.0)))

    z_full /= sig_mat
    del sig_mat

    w_disc = max(0.0, min(1.0, 1.0 - float(e_tf_bar) * float(e_tf_bar)))
    if weights_ref is not None and w_disc > 1e-3:
        w_abs = np.where(included, np.abs(weights_ref).astype(dt_np, copy=False), dt_np(0.0))
        col_max = np.maximum(w_abs.max(axis=0, keepdims=True), dt_np(1e-12))
        w_abs *= dt_np(2.5)
        w_abs /= col_max
        np.clip(w_abs, dt_np(0.0), dt_np(1.0), out=w_abs)
        w_abs *= dt_np(w_disc)
        w_abs += dt_np(1.0 - w_disc)
        z_full *= w_abs
        del w_abs

    z_cal = z_full[included].astype(np.float64, copy=False)
    del z_full
    r_scale = sqrt_nu[included].astype(np.float64, copy=False)
    del sqrt_nu
    e_inc = np.zeros(z_cal.shape, dtype=np.float64)
    pos_nu = r_scale > 1e-8
    if np.any(pos_nu):
        z_p = z_cal[pos_nu]
        r_p = r_scale[pos_nu]
        if device.type == "cuda" and int(z_p.size) > 250_000:
            zp_t = torch.as_tensor(z_p, dtype=torch.float64, device=device)
            rp_t = torch.as_tensor(r_p, dtype=torch.float64, device=device)
            la_t = torch.special.log_ndtr(rp_t - zp_t)
            lb_t = torch.special.log_ndtr(-zp_t)
            lt_t = la_t + torch.log1p(-torch.exp((lb_t - la_t).clamp_max(-1e-15)))
            le_t = 0.5 * zp_t.square() + lt_t + 0.5 * math.log(2.0 * math.pi) - rp_t.log() - math.log(2.0)
            e_inc[pos_nu] = torch.exp(le_t.clamp_max(600.0)).cpu().numpy()
            del zp_t, rp_t, la_t, lb_t, lt_t, le_t
        else:
            la = log_ndtr(r_p - z_p)
            lb = log_ndtr(-z_p)
            log_tail = la + np.log1p(-np.exp(np.minimum(lb - la, -1e-15)))
            log_e_p = 0.5 * (z_p * z_p) + log_tail + 0.5 * math.log(2.0 * math.pi) - np.log(r_p) - math.log(2.0)
            e_inc[pos_nu] = np.exp(np.minimum(log_e_p, 600.0))
    e_out = np.zeros((t_len, g), dtype=np.float64)
    e_out[included] = e_inc
    return e_out


def _fast_col_median(arr: np.ndarray) -> np.ndarray:
    """Exact O(N) order-statistic column median (uses GPU kthvalue when available for large matrices)."""
    n, g = arr.shape
    if n <= 64 or g == 0:
        return np.median(arr, axis=0) if g > 0 else np.empty(0, dtype=np.float64)
    if n * g >= 200_000 and torch.cuda.is_available():
        t_g = torch.as_tensor(np.ascontiguousarray(arr.T), dtype=torch.float64, device="cuda")
        u_s = torch.sort(t_g, dim=1).values
        hi = n // 2
        res_g = u_s[:, hi] if (n % 2 == 1) else (0.5 * (u_s[:, hi - 1] + u_s[:, hi]))
        return res_g.cpu().numpy()
    hi = n // 2
    if n % 2 == 1:
        return np.partition(arr, hi, axis=0)[hi]
    part = np.partition(arr, (hi - 1, hi), axis=0)
    return 0.5 * (part[hi - 1] + part[hi])


_HOEFFDING_THETAS = np.array(
    [-4.0, -2.2, -1.25, -0.70, -0.35, -0.15, 0.15, 0.35, 0.70, 1.25, 2.2, 4.0],
    dtype=np.float64,
)
_HOEFFDING_EXP_THETAS = np.exp(_HOEFFDING_THETAS)


def _signed_depth_score(pa_loo: np.ndarray, pz_loo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pooled, permutation-invariant 4-channel SNR-fused depth proxy for signed matrices.

    Combines (A) column tied-floor cloglog detection, (B) inverse-variance weighted column-centered
    log(-X) on non-floor negatives (Pearson residuals at high UMI depth), (C) 50%-breakdown
    column-standardized row median (dense shifted matrices), and (D) row-minimum tie-fraction cloglog
    (CLR, row-centered log1p, per-cell z-score).
    """
    na = int(pa_loo.shape[0])
    nz = int(pz_loo.shape[0])
    if pa_loo.shape[1] == 0 or (na + nz) <= 2:
        return np.zeros(na, dtype=np.float64), np.zeros(nz, dtype=np.float64)
    all_l = np.concatenate((pa_loo, pz_loo), axis=0)
    ntot = int(all_l.shape[0])

    # Channel A: pooled tied-floor complementary log-log detection
    c_min = all_l.min(axis=0)
    c_span = np.maximum(all_l.max(axis=0) - c_min, 1e-12)
    at_min = all_l <= (c_min[None, :] + 1e-3 * c_span[None, :])
    f_min = at_min.mean(axis=0)
    w_floor_j = (f_min * f_min) / (f_min * f_min + 0.01 * 0.01)
    above_floor = (~at_min).astype(np.float64)
    w_fl_sum = float(w_floor_j.sum())
    snr_fl = 0.0
    a_fl = np.zeros(ntot, dtype=np.float64)
    if w_fl_sum >= 2.0:
        det_fl = above_floor @ w_floor_j
        f_fl = np.clip(det_fl / w_fl_sum, 1e-6, 1.0 - 1e-6)
        s_fl = np.log(-np.log(1.0 - f_fl))
        p_fl = above_floor.mean(axis=0)
        var_bin_fl = float(np.sum((w_floor_j ** 2) * p_fl * (1.0 - p_fl)))
        snr_fl = max(float(np.var(det_fl)) / max(var_bin_fl, 1e-12) - 1.0, 0.0)
        a_fl = s_fl - float(s_fl.mean())

    # Row-minimum ties (symmetric partner of column-minimum floor ties: drives Channel D and downweights tied zero-floors in Channel B)
    r_min = all_l.min(axis=1, keepdims=True)
    r_span = np.maximum(all_l.max(axis=1, keepdims=True) - r_min, 1e-12)
    at_rmin = all_l <= (r_min + 1e-3 * r_span)
    f_rmin = at_rmin.mean(axis=1)
    p_rm = at_rmin.mean(axis=0)
    w_rfloor_j = (p_rm * p_rm) / (p_rm * p_rm + 0.01 * 0.01)

    # Channel B: inverse-variance weighted column-centered log(-X) on non-floor negatives
    w_nonfl = (1.0 - w_floor_j) * (1.0 - w_rfloor_j)
    neg_m = all_l < 0.0
    n_neg_j = neg_m.sum(axis=0)
    ok_j = (n_neg_j >= 2) & (w_nonfl > 1e-4)
    snr_ivw = 0.0
    a_iv = np.zeros(ntot, dtype=np.float64)
    if np.any(ok_j):
        ln_neg = np.where(neg_m, np.log(np.maximum(-all_l, 1e-12)), 0.0)
        cnt_j = np.maximum(n_neg_j, 1).astype(np.float64)
        col_mu = ln_neg.sum(axis=0) / cnt_j
        d_ln = np.where(neg_m, ln_neg - col_mu[None, :], 0.0)
        col_var = (d_ln * d_ln).sum(axis=0) / cnt_j
        w_j = np.where(ok_j, w_nonfl * col_var / ((col_var + 0.005) ** 3), 0.0)
        den = (neg_m * w_j[None, :]).sum(axis=1)
        s_ivw = np.where(den > 1e-12, (d_ln * w_j[None, :]).sum(axis=1) / np.maximum(den, 1e-12), 0.0)
        sd_i = float(s_ivw.std())
        if sd_i > 1e-6:
            res_sq = np.where(neg_m, (d_ln - s_ivw[:, None]) ** 2, 0.0)
            noise_var_row = (res_sq * (w_j[None, :] ** 2)).sum(axis=1) / np.maximum(den * den, 1e-12)
            snr_ivw = max(float(np.var(s_ivw)) / max(float(np.mean(noise_var_row)), 1e-12) - 1.0, 0.0)
            a_iv = 2.0 * (s_ivw - float(s_ivw.mean()))

    # Channel C: 50%-breakdown column-standardized row median
    c_mu = all_l.mean(axis=0)
    c_sd = all_l.std(axis=0)
    ok_c = c_sd > 1e-12
    snr_med = 0.0
    a_med = np.zeros(ntot, dtype=np.float64)
    if np.any(ok_c):
        z_l = (all_l[:, ok_c] - c_mu[None, ok_c]) / c_sd[None, ok_c]
        r_med = np.median(z_l, axis=1)
        m_c = int(ok_c.sum())
        null_var_med = (math.pi / 2.0) / max(float(m_c), 1.0)
        var_rm = float(np.var(r_med))
        snr_med = max(var_rm / null_var_med - 1.0, 0.0)
        if snr_med > 1e-6:
            sd_m = max(math.sqrt(var_rm), 1e-12)
            a_med = (r_med - float(r_med.mean())) * (0.35 / sd_m)

    # Channel D: row-minimum tie-fraction cloglog with exact per-gene Poisson-binomial null variance
    var_bin_rm = float(np.sum(p_rm * (1.0 - p_rm))) / max(float(all_l.shape[1] ** 2), 1.0)
    snr_rm = max(float(np.var(f_rmin)) / max(var_bin_rm, 1e-12) - 1.0, 0.0)
    a_rm = np.zeros(ntot, dtype=np.float64)
    if snr_rm > 1e-6:
        s_rm = np.log(-np.log(np.clip(f_rmin, 1e-6, 1.0 - 1e-6)))
        a_rm = s_rm - float(s_rm.mean())
        rm_c = -(r_min[:, 0] - float(r_min[:, 0].mean()))
        sd_rm_v = float(rm_c.std())
        sd_a = float(a_rm.std())
        if sd_rm_v > 1e-10 and sd_a > 1e-10:
            c_rm = float(np.mean(a_rm * rm_c)) / (sd_a * sd_rm_v)
            if c_rm > 0.0:
                w_c = c_rm * c_rm
                a_rm = (1.0 - w_c) * a_rm + w_c * (rm_c * (sd_a / sd_rm_v))

    # Smooth SNR-weighted fusion aligned to highest-SNR anchor channel
    chans = ((snr_fl, a_fl), (snr_ivw, a_iv), (snr_med, a_med), (snr_rm, a_rm))
    best_snr, best_v = max(chans, key=lambda x: x[0])
    if best_snr > 1e-6:
        b_sd = max(float(best_v.std()), 1e-12)
        num = best_snr * best_v
        den_w = best_snr
        for s_k, v_k in chans:
            if v_k is best_v or s_k <= 1e-6:
                continue
            v_sd = float(v_k.std())
            if v_sd <= 1e-12:
                continue
            corr = float(np.mean(best_v * v_k)) / (b_sd * v_sd)
            w_k = s_k * abs(corr)
            sgn = 1.0 if corr >= 0.0 else -1.0
            num = num + w_k * sgn * (v_k * (b_sd / v_sd))
            den_w = den_w + w_k
        sc = num / den_w
    else:
        det0 = np.log1p((all_l > 0.0).sum(axis=1).astype(np.float64))
        sd0 = float(det0.std())
        sc = (det0 - float(det0.mean())) / sd0 if sd0 > 1e-12 else np.zeros(ntot, dtype=np.float64)
    return sc[:na], sc[na:]


def _continuous_depth_score(
    tot_loo_a: np.ndarray,
    tot_loo_z: np.ndarray,
    det_loo_a: np.ndarray,
    det_loo_z: np.ndarray,
    tot_inc_a: np.ndarray,
    det_inc_a: np.ndarray,
    g_cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth, tie-free leave-source-out exposure proxy surviving CP10k, log1p, TPM, SD-scaling, ambient correction, and jitter.

    Blends log leave-source-out detected gene count (strictly invariant to per-gene and per-cell positive rescaling)
    with log leave-source-out row sum (for fully dense raw counts) using control-only variance weights (zero hard cutoffs).
    """
    ld_ctrl_inc = np.log(det_inc_a + 1.0)
    v_det = float(np.var(ld_ctrl_inc)) if ld_ctrl_inc.size > 1 else 0.0
    pos_t = tot_inc_a[tot_inc_a > 0.0]
    v_tot = float(np.var(np.log(pos_t))) if pos_t.size > 1 else 0.0
    w_det = v_det / (v_det + 1e-4)
    w_tot = v_tot / (v_tot + 1e-3)
    f_det = float(np.mean(det_inc_a)) / float(max(g_cols, 1)) if det_inc_a.size > 0 else 0.0
    sc_d = max(1.0 - f_det, 0.25)

    ld_a = np.log(det_loo_a + 1.0)
    ld_z = np.log(det_loo_z + 1.0)
    mu_d = float(np.mean(ld_a)) if ld_a.size > 0 else 0.0

    lt_a = np.log(np.maximum(tot_loo_a, 1e-12))
    lt_z = np.log(np.maximum(tot_loo_z, 1e-12))
    mu_t = float(np.mean(lt_a)) if lt_a.size > 0 else 0.0

    s_a = w_det * ((ld_a - mu_d) / sc_d) + (1.0 - w_det) * w_tot * (lt_a - mu_t)
    s_z = w_det * ((ld_z - mu_d) / sc_d) + (1.0 - w_det) * w_tot * (lt_z - mu_t)
    return s_a, s_z


def _build_depth_strata(log_la: np.ndarray, log_lz: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Assign controls and treated cells to matched depth bin IDs (-1 = outside overlap or unmatched).

    Returns (bin_a, bin_z, n_active_bins, na_per_bin, nz_per_bin), strictly row-permutation invariant,
    targeting within-bin depth span <= 0.05 (capped at 64 uniform plus 32 quantile bins) with na_s >= 1, nz_s >= 1 in every active bin.
    """
    na, nz = int(log_la.size), int(log_lz.size)
    bin_a = np.full(na, -1, dtype=np.int32)
    bin_z = np.full(nz, -1, dtype=np.int32)
    if na == 0 or nz == 0:
        return bin_a, bin_z, 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    la = np.round(log_la, 10)
    lz = np.round(log_lz, 10)
    lo_all = min(float(la.min()), float(lz.min()))
    hi_all = max(float(la.max()), float(lz.max()))
    if (hi_all - lo_all) <= 1e-6:
        bin_a[:] = 0
        bin_z[:] = 0
        return bin_a, bin_z, 1, np.array([na], dtype=np.int64), np.array([nz], dtype=np.int64)

    lo = max(float(la.min()), float(lz.min()))
    hi = min(float(la.max()), float(lz.max()))
    if hi < lo - 1e-12:
        return bin_a, bin_z, 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    ka = np.where((la >= lo - 1e-12) & (la <= hi + 1e-12))[0]
    kz = np.where((lz >= lo - 1e-12) & (lz <= hi + 1e-12))[0]
    if ka.size == 0 or kz.size == 0:
        return bin_a, bin_z, 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if (hi - lo) <= 1e-6 or min(int(ka.size), int(kz.size)) < 4:
        bin_a[ka] = 0
        bin_z[kz] = 0
        return bin_a, bin_z, 1, np.array([ka.size], dtype=np.int64), np.array([kz.size], dtype=np.int64)

    n_q = max(1, min(int(kz.size) // 6, int(ka.size) // 6, 32))
    ref_vals = lz[kz] if kz.size <= ka.size else la[ka]
    q_edges = np.quantile(ref_vals, np.linspace(0.0, 1.0, n_q + 1))
    n_u = min(64, max(1, int(math.ceil((hi - lo) / 0.05))))
    u_edges = np.linspace(lo, hi, n_u + 1)
    edges = np.unique(np.round(np.concatenate([q_edges, u_edges]), 10))
    if edges.size <= 2:
        bin_a[ka] = 0
        bin_z[kz] = 0
        return bin_a, bin_z, 1, np.array([ka.size], dtype=np.int64), np.array([kz.size], dtype=np.int64)

    inner = edges[1:-1]
    ba_raw = np.searchsorted(inner, la[ka], side="right")
    bz_raw = np.searchsorted(inner, lz[kz], side="right")
    n_raw = int(inner.size) + 1
    ca = np.bincount(ba_raw, minlength=n_raw)
    cz = np.bincount(bz_raw, minlength=n_raw)
    active = (ca > 0) & (cz > 0)
    n_act = int(active.sum())
    if n_act == 0:
        return bin_a, bin_z, 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    remap = np.full(n_raw, -1, dtype=np.int32)
    remap[active] = np.arange(n_act, dtype=np.int32)
    bin_a[ka] = remap[ba_raw]
    bin_z[kz] = remap[bz_raw]
    return bin_a, bin_z, n_act, ca[active].astype(np.int64), cz[active].astype(np.int64)


class _HoeffdingMGFState:
    """Running exact Hoeffding (1963) Theorem 4 stratified MGF e-value accumulator across disjoint strata."""

    def __init__(self, n_cols: int):
        n_th = int(_HOEFFDING_THETAS.size)
        self.log_gt = np.zeros((n_th, n_cols), dtype=np.float64)
        self.log_lt = np.zeros((n_th, n_cols), dtype=np.float64)

    def add_batch_matrix(self, n_tot_s: np.ndarray, n_z_s: np.ndarray, k_gt: np.ndarray, y_gt: np.ndarray, mask: np.ndarray, cols=None) -> None:
        """Vectorized accumulation of zero-median (one-sided gt) counts across all S strata at once."""
        if not np.any(mask):
            return
        p_gt = np.where(mask, k_gt / np.maximum(n_tot_s[:, None], 1.0), 0.0)
        y_m = np.where(mask, y_gt, 0.0)
        nz_m = np.where(mask, n_z_s[:, None], 0.0)
        y_sum = y_m.sum(axis=0)  # (C,)
        # Accumulate sum_s n_z_s * log(1 - p_s + p_s * exp(theta)) cleanly per theta (only 12 thetas -> tiny memory!):
        for t_i in range(_HOEFFDING_THETAS.size):
            th = float(_HOEFFDING_THETAS[t_i])
            eth = float(_HOEFFDING_EXP_THETAS[t_i])
            mgf_term = np.sum(nz_m * np.log(np.maximum(1.0 - p_gt + p_gt * eth, 1e-300)), axis=0)
            delta = th * y_sum - mgf_term
            if cols is None:
                self.log_gt[t_i] += delta
            else:
                self.log_gt[t_i, cols] += delta

    def add_counts(self, n_tot: int, n_z: int, k_gt: np.ndarray, y_gt: np.ndarray, k_lt: np.ndarray, y_lt: np.ndarray, cols=None) -> None:
        if n_tot <= 1 or n_z <= 0:
            return
        inv_n = 1.0 / float(n_tot)
        th = _HOEFFDING_THETAS[:, None]
        eth = _HOEFFDING_EXP_THETAS[:, None]
        p_gt = k_gt * inv_n
        d_gt = th * y_gt[None, :] - float(n_z) * np.log(np.maximum(1.0 - p_gt[None, :] + p_gt[None, :] * eth, 1e-300))
        if cols is None:
            self.log_gt += d_gt
            if np.any(k_lt):
                p_lt = k_lt * inv_n
                self.log_lt += th * y_lt[None, :] - float(n_z) * np.log(np.maximum(1.0 - p_lt[None, :] + p_lt[None, :] * eth, 1e-300))
        else:
            self.log_gt[:, cols] += d_gt
            if np.any(k_lt):
                p_lt = k_lt * inv_n
                self.log_lt[:, cols] += th * y_lt[None, :] - float(n_z) * np.log(np.maximum(1.0 - p_lt[None, :] + p_lt[None, :] * eth, 1e-300))

    def finalize_log_e(self, max_log: float) -> np.ndarray:
        lg_gt = np.clip(self.log_gt, -700.0, max_log)
        lg_lt = np.clip(self.log_lt, -700.0, max_log)
        m_gt = lg_gt.max(axis=0)
        lse_gt = m_gt + np.log(np.mean(np.exp(lg_gt - m_gt[None, :]), axis=0))
        m_lt = lg_lt.max(axis=0)
        lse_lt = m_lt + np.log(np.mean(np.exp(lg_lt - m_lt[None, :]), axis=0))
        m_both = np.maximum(lse_gt, lse_lt)
        return np.clip(m_both + np.log(0.5 * (np.exp(lse_gt - m_both) + np.exp(lse_lt - m_both))), -700.0, max_log)


def _bin_indicator_csr(bin_ids: np.ndarray, n_bins: int, mask_extra: np.ndarray | None = None):
    """Build (n_bins, n_rows) CSR binary indicator matrix for O(nnz) vectorized stratum sums."""
    n_r = int(bin_ids.size)
    ok = bin_ids >= 0 if mask_extra is None else ((bin_ids >= 0) & mask_extra)
    rows = bin_ids[ok]
    cols = np.where(ok)[0]
    data = np.ones(rows.size, dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_bins, n_r))


def _accumulate_depth_stratified_nonneg(
    acc_inc: _HoeffdingMGFState,
    acc_loo: _HoeffdingMGFState,
    acc_inv: _HoeffdingMGFState,
    pa_mat,
    pz_mat,
    is_sp: bool,
    pa_pos_bin,
    pz_pos_bin,
    bin_a: np.ndarray,
    bin_z: np.ndarray,
    n_bins: int,
    na_s: np.ndarray,
    nz_s: np.ndarray,
    inv_inc_a: np.ndarray,
    inv_inc_z: np.ndarray,
    inv_la: np.ndarray,
    inv_lz: np.ndarray,
    inv_da: np.ndarray,
    inv_dz: np.ndarray,
    has_inv: bool,
    pos_inc_a: np.ndarray,
    pos_inc_z: np.ndarray,
) -> None:
    """Vectorized O(nnz) zero-median + selective positive-median stratified Hoeffding-MGF accumulation."""
    if n_bins == 0:
        return
    ntot_s = (na_s + nz_s).astype(np.float64)
    nz_sf = nz_s.astype(np.float64)

    # Step 1: O(nnz) vectorized nonzero counts per (stratum, gene) across ALL S strata at once!
    Ba = _bin_indicator_csr(bin_a, n_bins)
    Bz = _bin_indicator_csr(bin_z, n_bins)
    if is_sp:
        nnz_a_all = np.asarray((Ba @ pa_pos_bin).toarray(), dtype=np.float64)
        nnz_z_all = np.asarray((Bz @ pz_pos_bin).toarray(), dtype=np.float64)
        if np.all(pos_inc_a[bin_a >= 0]):
            nnz_a_inc = nnz_a_all
        else:
            nnz_a_inc = np.asarray((_bin_indicator_csr(bin_a, n_bins, pos_inc_a) @ pa_pos_bin).toarray(), dtype=np.float64)
        if np.all(pos_inc_z[bin_z >= 0]):
            nnz_z_inc = nnz_z_all
        else:
            nnz_z_inc = np.asarray((_bin_indicator_csr(bin_z, n_bins, pos_inc_z) @ pz_pos_bin).toarray(), dtype=np.float64)
    else:
        nnz_a_all = np.asarray(Ba @ pa_pos_bin, dtype=np.float64)
        nnz_z_all = np.asarray(Bz @ pz_pos_bin, dtype=np.float64)
        nnz_a_inc = nnz_a_all if np.all(pos_inc_a[bin_a >= 0]) else np.asarray(_bin_indicator_csr(bin_a, n_bins, pos_inc_a) @ pa_pos_bin, dtype=np.float64)
        nnz_z_inc = nnz_z_all if np.all(pos_inc_z[bin_z >= 0]) else np.asarray(_bin_indicator_csr(bin_z, n_bins, pos_inc_z) @ pz_pos_bin, dtype=np.float64)

    is_zmed = (2.0 * (nnz_a_all + nnz_z_all)) < ntot_s[:, None]
    if np.any(is_zmed):
        acc_inc.add_batch_matrix(ntot_s, nz_sf, nnz_a_inc + nnz_z_inc, nnz_z_inc, is_zmed)
        k_loo = nnz_a_all + nnz_z_all
        acc_loo.add_batch_matrix(ntot_s, nz_sf, k_loo, nnz_z_all, is_zmed)
        acc_inv.add_batch_matrix(ntot_s, nz_sf, k_loo, nnz_z_all, is_zmed)

    # Step 2: Only extract columns that have a positive median in at least one stratum!
    pcols_any = np.where(np.any(~is_zmed, axis=0))[0]
    if pcols_any.size == 0:
        return

    pa_p_all = _extract_csr_cols_dense(pa_mat, pcols_any) if is_sp else np.asarray(pa_mat[:, pcols_any], dtype=np.float64)
    pz_p_all = _extract_csr_cols_dense(pz_mat, pcols_any) if is_sp else np.asarray(pz_mat[:, pcols_any], dtype=np.float64)

    # Pre-group row indices per active bin in O(na + nz)
    ka = np.where(bin_a >= 0)[0]
    kz = np.where(bin_z >= 0)[0]
    oa = np.argsort(bin_a[ka], kind="mergesort")
    oz = np.argsort(bin_z[kz], kind="mergesort")
    sa_i = ka[oa]
    sz_i = kz[oz]
    pa_ptr = np.searchsorted(bin_a[sa_i], np.arange(n_bins + 1))
    pz_ptr = np.searchsorted(bin_z[sz_i], np.arange(n_bins + 1))

    is_pmed = ~is_zmed[:, pcols_any]
    for s_i in range(n_bins):
        loc_c = np.where(is_pmed[s_i])[0]
        if loc_c.size == 0:
            continue
        a_loc = sa_i[pa_ptr[s_i] : pa_ptr[s_i + 1]]
        z_loc = sz_i[pz_ptr[s_i] : pz_ptr[s_i + 1]]
        g_cols = pcols_any[loc_c]
        pa_s = pa_p_all[a_loc][:, loc_c]
        pz_s = pz_p_all[z_loc][:, loc_c]
        nt_s = int(a_loc.size + z_loc.size)
        nz_cur = int(z_loc.size)
        for acc_t, ia, iz in (
            (acc_inc, inv_inc_a[a_loc], inv_inc_z[z_loc]),
            (acc_loo, inv_la[a_loc], inv_lz[z_loc]),
            (acc_inv, inv_da[a_loc], inv_dz[z_loc]) if has_inv else (None, None, None),
        ):
            if acc_t is None:
                continue
            u_s = pa_s * ia[:, None]
            v_s = pz_s * iz[:, None]
            c_s = _fast_col_median(np.concatenate((u_s, v_s), axis=0))
            xg = (u_s > c_s).sum(axis=0)
            yg = (v_s > c_s).sum(axis=0)
            xl = (u_s < c_s).sum(axis=0)
            yl = (v_s < c_s).sum(axis=0)
            acc_t.add_counts(nt_s, nz_cur, xg + yg, yg, xl + yl, yl, cols=g_cols)
            if (not has_inv) and (acc_t is acc_loo):
                acc_inv.add_counts(nt_s, nz_cur, xg + yg, yg, xl + yl, yl, cols=g_cols)


def _extract_csr_cols_dense(mat_csr, cols: np.ndarray) -> np.ndarray:
    """Extract selected columns of a CSR matrix into dense float64 in O(nnz) without full-matrix tocsc()."""
    n_r = int(mat_csr.shape[0])
    k_c = int(cols.size)
    out = np.zeros((n_r, k_c), dtype=np.float64)
    if k_c == 0 or mat_csr.nnz == 0:
        return out
    cmap = np.full(int(mat_csr.shape[1]), -1, dtype=np.int32)
    cmap[cols] = np.arange(k_c, dtype=np.int32)
    for r0 in range(0, n_r, 16384):
        r1 = min(n_r, r0 + 16384)
        p0, p1 = int(mat_csr.indptr[r0]), int(mat_csr.indptr[r1])
        if p1 <= p0:
            continue
        mc = cmap[mat_csr.indices[p0:p1]]
        keep = mc >= 0
        if np.any(keep):
            r_ids = np.repeat(np.arange(r0, r1, dtype=np.int32), np.diff(mat_csr.indptr[r0 : r1 + 1]))[keep]
            out[r_ids, mc[keep]] += mat_csr.data[p0:p1][keep]
    return out


def _csr_left_vec(vec: np.ndarray, mat_csr, g_cols: int, sq_data: bool = False) -> np.ndarray:
    """Compute vec @ mat_csr (or vec @ (mat_csr^2)) in O(nnz) via bincount with zero CSC transpose."""
    if mat_csr.nnz == 0:
        return np.zeros(g_cols, dtype=np.float64)
    rw = np.repeat(vec, np.diff(mat_csr.indptr))
    vals = (mat_csr.data * mat_csr.data) if sq_data else mat_csr.data
    return np.bincount(mat_csr.indices, weights=rw * vals, minlength=g_cols).astype(np.float64, copy=False)


def randomized_response(
    profile,
    strata: np.ndarray,
    control: np.ndarray,
    condition: np.ndarray,
    tf: np.ndarray,
    names: list[str],
    alpha: float,
    compute_fdr: bool = True,
):
    """Depth- and batch-stratified exact Hoeffding-MGF randomization test for sparse and dense matrices."""
    n_rows_all, g = int(profile.shape[0]), int(profile.shape[1])
    m = len(tf)
    e = np.zeros((m, g), dtype=np.float64)
    effect = np.zeros((m, g), dtype=np.float64)
    available = np.zeros(m, dtype=bool)
    if m == 0 or g == 0 or n_rows_all == 0:
        return e, np.zeros(m, dtype=np.float64), e, available
    max_log = -math.log(np.finfo(float).tiny)
    has_cuda = torch.cuda.is_available()

    is_sp = sparse.issparse(profile)
    col_nonneg = np.ones(g, dtype=bool)
    if is_sp:
        prof_csr = profile.tocsr() if not sparse.isspmatrix_csr(profile) else profile
        prof_csr.eliminate_zeros()
        is_nonneg = bool(prof_csr.nnz == 0 or float(prof_csr.data.min()) >= 0.0)
        if is_nonneg:
            tot_inc = np.asarray(np.abs(prof_csr).sum(axis=1), dtype=np.float64).ravel()
            det_inc = np.diff(prof_csr.indptr).astype(np.float64)
            inv_tot_all = 1.0 / np.where(tot_inc > 0.0, tot_inc, 1.0)
        else:
            neg_cols = np.unique(prof_csr.indices[prof_csr.data < 0.0])
            col_nonneg[neg_cols] = False
            pos_csr = prof_csr.copy()
            pos_csr.data = np.maximum(pos_csr.data, 0.0)
            pos_csr.eliminate_zeros()
            tot_inc = np.asarray(pos_csr.sum(axis=1), dtype=np.float64).ravel()
            det_inc = np.diff(pos_csr.indptr).astype(np.float64)
            del pos_csr
            inv_tot_all = None
        prof_np = None
    else:
        prof_np = np.asarray(profile)
        if prof_np.dtype not in (np.float32, np.float64):
            prof_np = prof_np.astype(np.float64)
        is_nonneg = True
        tot_inc = np.zeros(n_rows_all, dtype=np.float64)
        det_inc = np.zeros(n_rows_all, dtype=np.float64)
        for r0 in range(0, n_rows_all, 8192):
            r1 = min(n_rows_all, r0 + 8192)
            blk = prof_np[r0:r1]
            blk_has_neg = bool(blk.size > 0 and float(blk.min()) < 0.0)
            if blk_has_neg:
                is_nonneg = False
                col_nonneg &= (blk.min(axis=0) >= 0.0)
                tot_inc[r0:r1] = np.maximum(blk, 0.0).sum(axis=1, dtype=np.float64)
            else:
                tot_inc[r0:r1] = blk.sum(axis=1, dtype=np.float64)
            det_inc[r0:r1] = np.count_nonzero(blk > 0.0, axis=1)
        inv_tot_all = (1.0 / np.where(tot_inc > 0.0, tot_inc, 1.0)) if is_nonneg else None
        prof_csr = None

    prof_all_gpu = (
        torch.as_tensor(np.ascontiguousarray(prof_np), dtype=(torch.float32 if (n_rows_all * g) > 40_000_000 else torch.float64), device="cuda")
        if (has_cuda and (not is_sp) and (n_rows_all * g) <= 25_000_000 and is_nonneg)
        else None
    )

    tf_arr = np.asarray(tf, dtype=np.int64)
    prof_tf_all = (
        _extract_csr_cols_dense(prof_csr, tf_arr)
        if is_sp
        else np.asarray(prof_np[:, tf_arr], dtype=np.float64)
    )

    non_ctrl_idx = np.where(~control)[0]
    cond_to_rows = {}
    prof_nc_sorted = None
    prof_nc_pos_bin = None
    if non_ctrl_idx.size > 0:
        nc_cond = condition[non_ctrl_idx]
        nc_strat = strata[non_ctrl_idx]
        u_cond, inv_cond = np.unique(nc_cond, return_inverse=True)
        u_st, inv_st = np.unique(nc_strat, return_inverse=True)
        pair_key = inv_cond.astype(np.int64) * max(len(u_st), 1) + inv_st.astype(np.int64)
        order_c = np.argsort(pair_key, kind="mergesort")
        sorted_pk = pair_key[order_c]
        sorted_rows = non_ctrl_idx[order_c]
        if is_sp:
            prof_nc_sorted = prof_csr[sorted_rows]
            if is_nonneg and compute_fdr:
                prof_nc_pos_bin = sparse.csr_matrix(
                    ((prof_nc_sorted.data > 0.0).astype(np.float64), prof_nc_sorted.indices, prof_nc_sorted.indptr),
                    shape=prof_nc_sorted.shape,
                )
        splits = np.flatnonzero(np.diff(sorted_pk)) + 1
        for s0, s1 in zip(np.concatenate(([0], splits)), np.concatenate((splits, [sorted_rows.size]))):
            pk = int(sorted_pk[s0])
            cid = pk // max(len(u_st), 1)
            sid = pk % max(len(u_st), 1)
            cname = u_cond[cid]
            bval = u_st[sid]
            cond_to_rows.setdefault(cname, []).append((bval, sorted_rows[s0:s1], s0, s1))

    ctrl_strata = {}
    for b in np.unique(strata[control]):
        a_mask = control & (strata == b)
        na = int(a_mask.sum())
        if na == 0:
            continue
        a_rows = np.where(a_mask)[0]
        if is_nonneg and na > 2000:
            tot_a = tot_inc[a_rows]
            if is_sp:
                pa_csr = prof_csr[a_rows]
                pa_pos_bin = (
                    sparse.csr_matrix(((pa_csr.data > 0.0).astype(np.float64), pa_csr.indices, pa_csr.indptr), shape=pa_csr.shape)
                    if compute_fdr
                    else None
                )
                pa_csc = pa_csr.tocsc()
                pa_T_csr = sparse.csr_matrix((pa_csc.data, pa_csc.indices, pa_csc.indptr), shape=(g, na))
                pa_sq_T_csr = sparse.csr_matrix((pa_csc.data * pa_csc.data, pa_csc.indices, pa_csc.indptr), shape=(g, na))
                if has_cuda and pa_csr.nnz <= 80_000_000:
                    import warnings as _w_sp
                    _w_sp.filterwarnings("ignore", category=UserWarning, message=".*Sparse.*")
                    pa_g_csr = torch.sparse_csr_tensor(torch.as_tensor(pa_csr.indptr, dtype=torch.int32, device="cuda"), torch.as_tensor(pa_csr.indices, dtype=torch.int32, device="cuda"), torch.as_tensor(pa_csr.data, dtype=torch.float64, device="cuda"), size=(na, g), device="cuda")
                    ip_t = torch.as_tensor(pa_csc.indptr, dtype=torch.int32, device="cuda")
                    ic_t = torch.as_tensor(pa_csc.indices, dtype=torch.int32, device="cuda")
                    dt_t = torch.as_tensor(pa_csc.data, dtype=torch.float64, device="cuda")
                    pa_T_g = torch.sparse_csr_tensor(ip_t, ic_t, dt_t, size=(g, na), device="cuda")
                    pa_sq_T_g = torch.sparse_csr_tensor(ip_t, ic_t, dt_t * dt_t, size=(g, na), device="cuda")
                    pa_sq_csr = (pa_T_csr, pa_sq_T_csr, pa_g_csr, pa_T_g, pa_sq_T_g)
                else:
                    pa_sq_csr = (pa_T_csr, pa_sq_T_csr, None, None, None)
                pa_gpu = None
                pa_dense = None
            else:
                pa_sub = prof_np[a_rows]
                pa_csr, pa_sq_csr = None, None
                pa_dense = np.asarray(pa_sub, dtype=np.float64)
                pa_pos_bin = (pa_dense > 0.0).astype(np.float64) if compute_fdr else None
                if has_cuda:
                    gpu_dt = torch.float32 if (na * g) > 40_000_000 else torch.float64
                    pa_gpu = prof_all_gpu[torch.as_tensor(a_rows, dtype=torch.long, device="cuda")] if prof_all_gpu is not None else torch.as_tensor(np.ascontiguousarray(pa_sub), dtype=gpu_dt, device="cuda")
                    pa_sq_csr = pa_gpu * pa_gpu
                else:
                    pa_gpu = None
            ctrl_strata[b] = ("large_nonneg", na, a_rows, pa_csr, pa_pos_bin, pa_sq_csr, pa_gpu, pa_dense, tot_a)
        else:
            pa = prof_csr[a_rows].toarray().astype(np.float64) if is_sp else np.asarray(prof_np[a_rows], dtype=np.float64)
            pa_pos_bin = (pa > 0.0).astype(np.float64) if (is_nonneg and compute_fdr) else None
            tot_a = tot_inc[a_rows]
            ctrl_strata[b] = ("dense", na, a_rows, pa, pa_pos_bin, tot_a)

    for r, (idx, name) in enumerate(zip(tf, names)):
        b_list = cond_to_rows.get(name)
        if not b_list:
            continue
        src_i = int(idx)
        n_ecols = g if compute_fdr else 1
        acc_inc = _HoeffdingMGFState(n_ecols)
        acc_loo = _HoeffdingMGFState(n_ecols)
        acc_inv = _HoeffdingMGFState(n_ecols)
        total_prec = 0.0

        for b, z_rows, nc_s0, nc_s1 in b_list:
            if b not in ctrl_strata:
                continue
            nz = int(z_rows.size)
            if nz == 0:
                continue
            entry = ctrl_strata[b]

            if entry[0] == "large_nonneg":
                _, na, a_rows, pa_csr, pa_pos_bin, pa_sq_csr, pa_gpu, pa_dense, tot_a = entry
                ntot = na + nz
                tot_z = tot_inc[z_rows]
                inv_inc_a = inv_tot_all[a_rows]
                inv_inc_z = inv_tot_all[z_rows]
                pa_src = prof_tf_all[a_rows, r]
                pz_src = prof_tf_all[z_rows, r]
                tot_loo_a = np.maximum(tot_a - np.abs(pa_src), 0.0)
                tot_loo_z = np.maximum(tot_z - np.abs(pz_src), 0.0)
                inv_la = 1.0 / np.where(tot_loo_a > 0.0, tot_loo_a, 1.0)
                inv_lz = 1.0 / np.where(tot_loo_z > 0.0, tot_loo_z, 1.0)

                if is_sp:
                    pa_T_csr, pa_sq_T_csr, pa_g_csr, pa_T_g, pa_sq_T_g = pa_sq_csr
                    pz_csr = prof_nc_sorted[nc_s0:nc_s1]
                    m_a = ((pa_T_g @ torch.as_tensor(inv_la, dtype=torch.float64, device="cuda")).cpu().numpy() if pa_T_g is not None else np.asarray(pa_T_csr @ inv_la, dtype=np.float64).ravel()) / float(na)
                    m_z = _csr_left_vec(inv_lz, pz_csr, g, sq_data=False) / float(nz)
                elif pa_gpu is not None:
                    g_dt = pa_gpu.dtype
                    pz_gpu = prof_all_gpu[torch.as_tensor(z_rows, dtype=torch.long, device="cuda")] if prof_all_gpu is not None else torch.as_tensor(np.ascontiguousarray(prof_np[z_rows]), dtype=g_dt, device="cuda")
                    inv_la_g = torch.as_tensor(inv_la, dtype=g_dt, device="cuda")
                    inv_lz_g = torch.as_tensor(inv_lz, dtype=g_dt, device="cuda")
                    m_a = (inv_la_g @ pa_gpu).double().cpu().numpy() / float(na)
                    m_z = (inv_lz_g @ pz_gpu).double().cpu().numpy() / float(nz)
                else:
                    pz_sub_d = np.asarray(prof_np[z_rows], dtype=np.float64)
                    m_a = np.asarray(inv_la @ pa_dense, dtype=np.float64) / float(na)
                    m_z = np.asarray(inv_lz @ pz_sub_d, dtype=np.float64) / float(nz)

                both_pos = (m_a > 0.0) & (m_z > 0.0)
                both_pos[src_i] = False
                has_inv = int(both_pos.sum()) >= 3
                if has_inv:
                    lfc = np.log(m_z[both_pos] / m_a[both_pos])
                    med_lfc = float(np.median(lfc))
                    mad_lfc = float((1.0 / float(ndtri(0.75))) * np.median(np.abs(lfc - med_lfc)))
                    scale_lfc = max(mad_lfc, math.sqrt(1.0 / float(na) + 1.0 / float(nz)), 1e-4)
                    w_inv = np.zeros(g, dtype=np.float64)
                    u_lfc = (lfc - med_lfc) / scale_lfc
                    w_inv[both_pos] = 1.0 / (1.0 + (u_lfc * u_lfc) ** 2)
                    if is_sp:
                        den_a = (pa_g_csr @ torch.as_tensor(w_inv, dtype=torch.float64, device="cuda")).cpu().numpy() if pa_g_csr is not None else np.asarray(pa_csr @ w_inv, dtype=np.float64).ravel()
                        den_z = np.asarray(pz_csr @ w_inv, dtype=np.float64).ravel()
                    elif pa_gpu is not None:
                        w_inv_g = torch.as_tensor(w_inv, dtype=pa_gpu.dtype, device="cuda")
                        den_a = (pa_gpu @ w_inv_g).double().cpu().numpy()
                        den_z = (pz_gpu @ w_inv_g).double().cpu().numpy()
                    else:
                        den_a = np.asarray(pa_dense @ w_inv, dtype=np.float64)
                        den_z = np.asarray(pz_sub_d @ w_inv, dtype=np.float64)
                    inv_da = 1.0 / np.where(den_a > 0.0, den_a, np.maximum(tot_loo_a, 1e-12))
                    inv_dz = 1.0 / np.where(den_z > 0.0, den_z, np.maximum(tot_loo_z, 1e-12))
                else:
                    inv_da, inv_dz = inv_la, inv_lz

                det_inc_a = det_inc[a_rows]
                det_loo_a = np.maximum(det_inc_a - (pa_src > 0.0).astype(np.float64), 0.0)
                det_loo_z = np.maximum(det_inc[z_rows] - (pz_src > 0.0).astype(np.float64), 0.0)
                log_la, log_lz = _continuous_depth_score(tot_loo_a, tot_loo_z, det_loo_a, det_loo_z, tot_a, det_inc_a, g)
                bin_a, bin_z, n_bins, na_s, nz_s = _build_depth_strata(log_la, log_lz)
                pos_inc_a_all = tot_a > 0.0
                pos_inc_z_all = tot_z > 0.0

                if compute_fdr:
                    if is_sp:
                        pz_pos_bin = prof_nc_pos_bin[nc_s0:nc_s1]
                        _accumulate_depth_stratified_nonneg(
                            acc_inc, acc_loo, acc_inv, pa_csr, pz_csr, True, pa_pos_bin, pz_pos_bin,
                            bin_a, bin_z, n_bins, na_s, nz_s,
                            inv_inc_a, inv_inc_z, inv_la, inv_lz, inv_da, inv_dz, has_inv,
                            pos_inc_a_all, pos_inc_z_all,
                        )
                    else:
                        pz_d = np.asarray(prof_np[z_rows], dtype=np.float64)
                        _accumulate_depth_stratified_nonneg(
                            acc_inc, acc_loo, acc_inv, pa_dense, pz_d, False, pa_pos_bin, (pz_d > 0.0).astype(np.float64),
                            bin_a, bin_z, n_bins, na_s, nz_s,
                            inv_inc_a, inv_inc_z, inv_la, inv_lz, inv_da, inv_dz, has_inv,
                            pos_inc_a_all, pos_inc_z_all,
                        )
                else:
                    pa_s1 = pa_src[:, None]
                    pz_s1 = pz_src[:, None]
                    _accumulate_depth_stratified_nonneg(
                        acc_inc, acc_loo, acc_inv, pa_s1, pz_s1, False, (pa_s1 > 0.0).astype(np.float64), (pz_s1 > 0.0).astype(np.float64),
                        bin_a, bin_z, n_bins, na_s, nz_s,
                        inv_inc_a, inv_inc_z, inv_la, inv_lz, inv_da, inv_dz, has_inv,
                        pos_inc_a_all, pos_inc_z_all,
                    )

                if is_sp:
                    inv_da_t = torch.as_tensor(inv_da, dtype=torch.float64, device="cuda") if pa_T_g is not None else None
                    mu_u = ((pa_T_g @ inv_da_t).cpu().numpy() if pa_T_g is not None else np.asarray(pa_T_csr @ inv_da, dtype=np.float64).ravel()) / float(na)
                    mu_v = _csr_left_vec(inv_dz, pz_csr, g, sq_data=False) / float(nz)
                    eu2 = ((pa_sq_T_g @ (inv_da_t * inv_da_t)).cpu().numpy() if pa_sq_T_g is not None else np.asarray(pa_sq_T_csr @ (inv_da * inv_da), dtype=np.float64).ravel()) / float(na)
                    ev2 = _csr_left_vec(inv_dz * inv_dz, pz_csr, g, sq_data=True) / float(nz)
                elif pa_gpu is not None:
                    inv_da_g = torch.as_tensor(inv_da, dtype=pa_gpu.dtype, device="cuda")
                    inv_dz_g = torch.as_tensor(inv_dz, dtype=pa_gpu.dtype, device="cuda")
                    mu_u = (inv_da_g @ pa_gpu).double().cpu().numpy() / float(na)
                    mu_v = (inv_dz_g @ pz_gpu).double().cpu().numpy() / float(nz)
                    eu2 = ((inv_da_g * inv_da_g) @ pa_sq_csr).double().cpu().numpy() / float(na)
                    ev2 = ((inv_dz_g * inv_dz_g) @ (pz_gpu * pz_gpu)).double().cpu().numpy() / float(nz)
                    del pz_gpu
                else:
                    mu_u = np.asarray(inv_da @ pa_dense, dtype=np.float64) / float(na)
                    mu_v = np.asarray(inv_dz @ pz_sub_d, dtype=np.float64) / float(nz)
                    eu2 = np.asarray((inv_da * inv_da) @ (pa_dense * pa_dense), dtype=np.float64) / float(na)
                    ev2 = np.asarray((inv_dz * inv_dz) @ (pz_sub_d * pz_sub_d), dtype=np.float64) / float(nz)

                var_u = np.maximum(eu2 - mu_u * mu_u, 0.0)
                var_v = np.maximum(ev2 - mu_v * mu_v, 0.0)
                p_u = na / float(ntot)
                p_v = nz / float(ntot)
                var_pool = p_u * var_u + p_v * var_v + p_u * p_v * ((mu_u - mu_v) ** 2)
                std = np.sqrt(np.maximum(var_pool, 0.0))
                precision = (na * nz) / float(ntot)
                total_prec += precision
                effect[r] += precision * np.divide(mu_v - mu_u, std, out=np.zeros(g, dtype=np.float64), where=std > 0)
                continue

            _, na, a_rows, pa, pa_pos_bin, tot_a = entry
            pz = prof_nc_sorted[nc_s0:nc_s1].toarray().astype(np.float64) if is_sp else np.asarray(prof_np[z_rows], dtype=np.float64)
            ntot = na + nz

            if is_nonneg and tot_a is not None:
                tot_z = tot_inc[z_rows]
                inv_inc_a = inv_tot_all[a_rows]
                inv_inc_z = inv_tot_all[z_rows]
                tot_loo_a = np.maximum(tot_a - np.abs(pa[:, src_i]), 0.0)
                tot_loo_z = np.maximum(tot_z - np.abs(pz[:, src_i]), 0.0)
                inv_la = 1.0 / np.where(tot_loo_a > 0.0, tot_loo_a, 1.0)
                inv_lz = 1.0 / np.where(tot_loo_z > 0.0, tot_loo_z, 1.0)
                m_a = (inv_la @ pa) / float(na)
                m_z = (inv_lz @ pz) / float(nz)

                both_pos = (m_a > 0.0) & (m_z > 0.0)
                both_pos[src_i] = False
                has_inv = int(both_pos.sum()) >= 3
                if has_inv:
                    lfc = np.log(m_z[both_pos] / m_a[both_pos])
                    med_lfc = float(np.median(lfc))
                    mad_lfc = float((1.0 / float(ndtri(0.75))) * np.median(np.abs(lfc - med_lfc)))
                    scale_lfc = max(mad_lfc, math.sqrt(1.0 / float(na) + 1.0 / float(nz)), 1e-4)
                    w_inv = np.zeros(g, dtype=np.float64)
                    u_lfc = (lfc - med_lfc) / scale_lfc
                    w_inv[both_pos] = 1.0 / (1.0 + (u_lfc * u_lfc) ** 2)
                    den_a = pa @ w_inv
                    den_z = pz @ w_inv
                    inv_da = 1.0 / np.where(den_a > 0.0, den_a, np.maximum(tot_loo_a, 1e-12))
                    inv_dz = 1.0 / np.where(den_z > 0.0, den_z, np.maximum(tot_loo_z, 1e-12))
                else:
                    inv_da, inv_dz = inv_la, inv_lz

                det_inc_a = det_inc[a_rows]
                det_loo_a = np.maximum(det_inc_a - (pa[:, src_i] > 0.0).astype(np.float64), 0.0)
                det_loo_z = np.maximum(det_inc[z_rows] - (pz[:, src_i] > 0.0).astype(np.float64), 0.0)
                log_la, log_lz = _continuous_depth_score(tot_loo_a, tot_loo_z, det_loo_a, det_loo_z, tot_a, det_inc_a, g)
                bin_a, bin_z, n_bins, na_s, nz_s = _build_depth_strata(log_la, log_lz)
                pos_inc_a_all = tot_a > 0.0
                pos_inc_z_all = tot_z > 0.0
                if compute_fdr:
                    _accumulate_depth_stratified_nonneg(
                        acc_inc, acc_loo, acc_inv, pa, pz, False, pa_pos_bin, (pz > 0.0).astype(np.float64),
                        bin_a, bin_z, n_bins, na_s, nz_s,
                        inv_inc_a, inv_inc_z, inv_la, inv_lz, inv_da, inv_dz, has_inv,
                        pos_inc_a_all, pos_inc_z_all,
                    )
                else:
                    pa_s1 = pa[:, src_i : src_i + 1]
                    pz_s1 = pz[:, src_i : src_i + 1]
                    _accumulate_depth_stratified_nonneg(
                        acc_inc, acc_loo, acc_inv, pa_s1, pz_s1, False, (pa_s1 > 0.0).astype(np.float64), (pz_s1 > 0.0).astype(np.float64),
                        bin_a, bin_z, n_bins, na_s, nz_s,
                        inv_inc_a, inv_inc_z, inv_la, inv_lz, inv_da, inv_dz, has_inv,
                        pos_inc_a_all, pos_inc_z_all,
                    )
                u_inv = pa * inv_da[:, None]
                v_inv = pz * inv_dz[:, None]
            else:
                tot_z = tot_inc[z_rows]
                tot_loo_a = np.maximum(tot_a - np.maximum(pa[:, src_i], 0.0), 0.0)
                tot_loo_z = np.maximum(tot_z - np.maximum(pz[:, src_i], 0.0), 0.0)
                pa_loo = np.delete(pa, src_i, axis=1)
                pz_loo = np.delete(pz, src_i, axis=1)
                log_la, log_lz = _signed_depth_score(pa_loo, pz_loo)
                bin_a, bin_z, n_bins, na_s, nz_s = _build_depth_strata(log_la, log_lz)
                u_in = pa if compute_fdr else pa[:, src_i : src_i + 1]
                v_in = pz if compute_fdr else pz[:, src_i : src_i + 1]
                has_nn_cols = bool(col_nonneg.any())
                inv_la_nn = inv_lz_nn = inv_da_nn = inv_dz_nn = None
                has_inv_nn = False
                if has_nn_cols and float(tot_a.max()) > 0.0:
                    inv_la_nn = 1.0 / np.where(tot_loo_a > 0.0, tot_loo_a, 1.0)
                    inv_lz_nn = 1.0 / np.where(tot_loo_z > 0.0, tot_loo_z, 1.0)
                    pa_pos = np.maximum(pa, 0.0)
                    pz_pos = np.maximum(pz, 0.0)
                    m_a = (inv_la_nn @ pa_pos) / float(na)
                    m_z = (inv_lz_nn @ pz_pos) / float(nz)
                    both_pos = col_nonneg & (m_a > 0.0) & (m_z > 0.0)
                    both_pos[src_i] = False
                    has_inv_nn = int(both_pos.sum()) >= 3
                    if has_inv_nn:
                        lfc = np.log(m_z[both_pos] / m_a[both_pos])
                        med_lfc = float(np.median(lfc))
                        mad_lfc = float((1.0 / float(ndtri(0.75))) * np.median(np.abs(lfc - med_lfc)))
                        scale_lfc = max(mad_lfc, math.sqrt(1.0 / float(na) + 1.0 / float(nz)), 1e-4)
                        w_inv = np.zeros(g, dtype=np.float64)
                        u_lfc = (lfc - med_lfc) / scale_lfc
                        w_inv[both_pos] = 1.0 / (1.0 + (u_lfc * u_lfc) ** 2)
                        den_a = pa_pos @ w_inv
                        den_z = pz_pos @ w_inv
                        inv_da_nn = 1.0 / np.where(den_a > 0.0, den_a, np.maximum(tot_loo_a, 1e-12))
                        inv_dz_nn = 1.0 / np.where(den_z > 0.0, den_z, np.maximum(tot_loo_z, 1e-12))
                    else:
                        inv_da_nn, inv_dz_nn = inv_la_nn, inv_lz_nn
                    del pa_pos, pz_pos

                if n_bins > 0:
                    ma = bin_a >= 0
                    mz = bin_z >= 0
                    ia_all = np.where(ma)[0]
                    iz_all = np.where(mz)[0]
                    sa_ord = np.argsort(bin_a[ia_all], kind="mergesort")
                    sz_ord = np.argsort(bin_z[iz_all], kind="mergesort")
                    sa_i = ia_all[sa_ord]
                    sz_i = iz_all[sz_ord]
                    pa_ptr = np.zeros(n_bins + 1, dtype=np.int64)
                    pz_ptr = np.zeros(n_bins + 1, dtype=np.int64)
                    np.cumsum(na_s, out=pa_ptr[1:])
                    np.cumsum(nz_s, out=pz_ptr[1:])
                    nn_mask = col_nonneg if compute_fdr else np.array([bool(col_nonneg[src_i])], dtype=bool)
                    inv_inc_a_nn = 1.0 / np.where(tot_a > 0.0, tot_a, 1.0)
                    inv_inc_z_nn = 1.0 / np.where(tot_z > 0.0, tot_z, 1.0)
                    for s_i in range(n_bins):
                        ra_s = sa_i[pa_ptr[s_i] : pa_ptr[s_i + 1]]
                        rz_s = sz_i[pz_ptr[s_i] : pz_ptr[s_i + 1]]
                        u_s = u_in[ra_s]
                        v_s = v_in[rz_s]
                        nt_s = int(u_s.shape[0]) + int(v_s.shape[0])
                        nz_cur = int(v_s.shape[0])
                        c_s = _fast_col_median(np.concatenate((u_s, v_s), axis=0))
                        xg = (u_s > c_s).sum(axis=0)
                        yg = (v_s > c_s).sum(axis=0)
                        xl = (u_s < c_s).sum(axis=0)
                        yl = (v_s < c_s).sum(axis=0)
                        if inv_la_nn is not None and bool(nn_mask.any()):
                            # Non-negative columns use exact same compositional-closure normalized splits (zero cliff for 1 negative entry!)
                            u_i_s = np.where(nn_mask[None, :], u_s * inv_inc_a_nn[ra_s, None], u_s)
                            v_i_s = np.where(nn_mask[None, :], v_s * inv_inc_z_nn[rz_s, None], v_s)
                            c_i = _fast_col_median(np.concatenate((u_i_s, v_i_s), axis=0))
                            xgi, ygi = (u_i_s > c_i).sum(axis=0), (v_i_s > c_i).sum(axis=0)
                            xli, yli = (u_i_s < c_i).sum(axis=0), (v_i_s < c_i).sum(axis=0)
                            acc_inc.add_counts(nt_s, nz_cur, xgi + ygi, ygi, xli + yli, yli)
                            u_l_s = np.where(nn_mask[None, :], u_s * inv_la_nn[ra_s, None], u_s)
                            v_l_s = np.where(nn_mask[None, :], v_s * inv_lz_nn[rz_s, None], v_s)
                            c_l = _fast_col_median(np.concatenate((u_l_s, v_l_s), axis=0))
                            xgl, ygl = (u_l_s > c_l).sum(axis=0), (v_l_s > c_l).sum(axis=0)
                            xll, yll = (u_l_s < c_l).sum(axis=0), (v_l_s < c_l).sum(axis=0)
                            acc_loo.add_counts(nt_s, nz_cur, xgl + ygl, ygl, xll + yll, yll)
                            if has_inv_nn:
                                u_d_s = np.where(nn_mask[None, :], u_s * inv_da_nn[ra_s, None], u_s)
                                v_d_s = np.where(nn_mask[None, :], v_s * inv_dz_nn[rz_s, None], v_s)
                                c_d = _fast_col_median(np.concatenate((u_d_s, v_d_s), axis=0))
                                xgd, ygd = (u_d_s > c_d).sum(axis=0), (v_d_s > c_d).sum(axis=0)
                                xld, yld = (u_d_s < c_d).sum(axis=0), (v_d_s < c_d).sum(axis=0)
                                acc_inv.add_counts(nt_s, nz_cur, xgd + ygd, ygd, xld + yld, yld)
                            else:
                                acc_inv.add_counts(nt_s, nz_cur, xgl + ygl, ygl, xll + yll, yll)
                        else:
                            acc_inc.add_counts(nt_s, nz_cur, xg + yg, yg, xl + yl, yl)
                            acc_loo.add_counts(nt_s, nz_cur, xg + yg, yg, xl + yl, yl)
                            acc_inv.add_counts(nt_s, nz_cur, xg + yg, yg, xl + yl, yl)
                if inv_da_nn is not None and has_nn_cols:
                    u_inv = np.where(col_nonneg[None, :], pa * inv_da_nn[:, None], pa)
                    v_inv = np.where(col_nonneg[None, :], pz * inv_dz_nn[:, None], pz)
                else:
                    u_inv, v_inv = pa, pz

            p_u = na / float(ntot)
            p_v = nz / float(ntot)
            mu_u, mu_v = u_inv.mean(axis=0), v_inv.mean(axis=0)
            var_pool = p_u * u_inv.var(axis=0) + p_v * v_inv.var(axis=0) + p_u * p_v * ((mu_u - mu_v) ** 2)
            std = np.sqrt(np.maximum(var_pool, 0.0))
            precision = (na * nz) / float(ntot)
            total_prec += precision
            effect[r] += precision * np.divide(mu_v - mu_u, std, out=np.zeros(g, dtype=np.float64), where=std > 0)

        if total_prec > 0.0:
            available[r] = True
            effect[r] /= total_prec
            e_inc_r = np.exp(np.clip(acc_inc.finalize_log_e(max_log), -700.0, max_log))
            if compute_fdr:
                e_loo_r = np.exp(np.clip(acc_loo.finalize_log_e(max_log), -700.0, max_log))
                e_inv_r = np.exp(np.clip(acc_inv.finalize_log_e(max_log), -700.0, max_log))
                e_row = np.minimum(np.minimum(e_inc_r, e_loo_r), e_inv_r)
                e_row[src_i] = e_inc_r[src_i]
                e[r] = e_row
            else:
                e[r, src_i] = float(e_inc_r[0])

    del ctrl_strata, prof_all_gpu
    if has_cuda:
        torch.cuda.empty_cache()

    self_e = e[np.arange(m), tf]
    delivery_q = qvalues(self_e, available)
    self_change = effect[np.arange(m), tf]
    response = np.divide(effect, self_change[:, None], out=np.zeros_like(effect), where=self_change[:, None] != 0)
    reliability = np.maximum(0.0, 1.0 - delivery_q / float(alpha)) * (self_change != 0)
    return response, reliability, np.minimum(e, self_e[:, None]), available
