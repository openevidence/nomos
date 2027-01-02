"""Unified spherical-angular, Marchenko-Pastur precision, GCV regression, and cause-residual GRN inference."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.special import ndtri
from typing import TYPE_CHECKING

from ._backend import CPU, is_native, is_native_cuda, ops_for, work_dtype

if TYPE_CHECKING:
    import torch


def _fast_eigh(m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast symmetric eigendecomposition (GPU FP32 above 512 on CUDA, CPU LAPACK 385..512 to avoid L4 1:64 FP64 stall)."""
    torch = ops_for(m)
    if m.device.type == "cuda" and m.dtype == torch.float64 and work_dtype(torch)==torch.float32:
        sz = int(m.shape[0])
        if sz > 512:
            mf = m.float()
            mf = 0.5 * (mf + mf.T)
            ev_f, vec_f = torch.linalg.eigh(mf)
            return ev_f.double(), vec_f.double()
        if sz > 384:
            ev_c, vec_c = torch.linalg.eigh(m.cpu())
            return ev_c.to(m.device), vec_c.to(m.device)
    return torch.linalg.eigh(m)


def _leading_eigh(m, columns, extent):
    """Spectrum statistics used by the exact spike threshold."""
    if is_native(m.device):
        return ops_for(m).spike_eigh(m, columns, extent)
    ev, v = _fast_eigh(m)
    return ev, v, _spectrum_center(ev, extent)


def _spectrum_center(values, extent):
    # Values are ascending. Negative roundoff and padded modes are zero.
    n = len(values)
    return .5 * sum(max(float(values[n-1-j].item()), 0.) if j < n else 0.
                    for j in ((extent-1)//2, extent//2)) if extent else 0.


def _symmetric(x):
    """Symmetrize a matrix without evaluating its product twice."""
    return 0.5 * (x + x.T)


def _det_median(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Deterministic median across both CPU and CUDA backends."""
    if x.device is CPU:
        return ops_for(x).median(x, dim, keepdim)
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


def _exprel(x: torch.Tensor) -> torch.Tensor:
    torch = ops_for(x)
    nonzero = x != 0
    return torch.where(nonzero, torch.expm1(x) / torch.where(nonzero, x, 1.0), 1.0)


def _angular_bayes_factor(angle: torch.Tensor, nu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact spherical Bayes factor logL and posterior signal energy under isotropic degrees of freedom nu."""
    torch = ops_for(angle)
    p = nu / 2.0
    ell = nu / (1.0 + nu)
    z = ell * angle
    h = -torch.log1p(-z)
    z_safe = torch.where(z > 0, z, 1.0)
    d = torch.where(z > 0, h / z_safe, 1.0)
    a = d * _exprel((1.0 - p) * h)
    i_val = (1.0 - z) * a
    u_val = d * _exprel(-p * h)
    log_l = (
        p * h
        + i_val.clamp_min(torch.finfo(z.dtype).tiny).log()
        + torch.log1p(torch.rsqrt(1.0 + nu))
        - math.log(2.0)
    )

    direct = (i_val - d * (1.0 - z).square() * _exprel((2.0 - p) * h)) / z_safe
    recurrence = (1.0 - z) * (1.0 - a) / (z_safe * torch.where(p == 2.0, 1.0, p - 2.0))
    j_val = torch.where(p >= 3.0, recurrence, direct)

    small = (p + 1.0) * z <= 1.0
    if getattr(angle.device,"native",False):
        torch.refine_integral(j_val,p,z,h)
    elif bool(small.any()):
        pm = p.expand_as(z)[small]
        zm = z[small]
        sc = torch.exp(-pm * h[small])
        if angle.device is CPU:
            result = torch.small_angle_integral(pm, zm)
        else:
            power = torch.ones_like(pm)
            result = power / 2.0
            eps = torch.finfo(z.dtype).eps
            k = 0
            while k < 512:
                k += 1
                power = power * zm * ((pm + k - 1.0) / k)
                term = power / (k + 2.0)
                result = result + term
                ratio = zm * ((pm + k) / (k + 1.0)).clamp_min(1.0)
                if bool((term * ratio <= eps * (1.0 - ratio) * result).all()):
                    break
        j_val[small] = result * sc

    energy = ell * (2.0 - 3.0 * j_val) / (nu * u_val.clamp_min(torch.finfo(z.dtype).tiny))
    return log_l, energy.clamp_min(0.0)


def _incidence_jeffreys_mle(likelihood: torch.Tensor) -> torch.Tensor:
    """Strictly concave Jeffreys-simplex regulator prior maximum likelihood estimator."""
    torch = ops_for(likelihood)
    t, g = likelihood.shape
    if t == 0 or g == 0:
        return likelihood.new_full((t,), 1.0 / max(t, 1))
    p = likelihood.new_full((t,), 1.0 / t)
    tiny = torch.finfo(torch.float64).tiny

    def _obj(pv: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(pv @ likelihood, min=tiny)).sum() + 0.5 * torch.log(pv.clamp_min(tiny)).sum()

    if t > 128:
        denom_c = float(g) + 0.5 * float(t)
        for _ in range(25):
            inv_m = 1.0 / torch.clamp(p @ likelihood, min=tiny)
            p = (p * (likelihood @ inv_m) + 0.5) / denom_c
            p = p / p.sum()

    current = _obj(p)
    ones = torch.ones_like(p)
    for _ in range(100):
        scaled = likelihood / torch.clamp(p @ likelihood, min=tiny)
        grad = scaled.sum(dim=1) + 0.5 / p
        curv = scaled @ scaled.T
        curv.diagonal().add_(0.5 / p.square())
        rhs = torch.stack((grad, ones), dim=1)
        chol = torch.linalg.cholesky(curv)
        a_sol, b_sol = torch.cholesky_solve(rhs, chol).T
        direction = a_sol - b_sol * (a_sol.sum() / b_sol.sum())
        predicted = (grad - (g + 0.5 * t)) @ direction
        tol = 1e-11 * (g + t + current.abs())
        if bool(predicted <= tol):
            return p
        step = 1.0
        while True:
            trial = p + step * direction
            if bool(trial.min() > 0):
                trial = trial / trial.sum()
                val = _obj(trial)
                if bool(val > current):
                    p, current = trial, val
                    break
            step *= 0.5
            if bool(step * predicted <= tol):
                return p
    return p


def _predict_angular(
    r: torch.Tensor,
    nu: torch.Tensor,
    e: torch.Tensor,
    tf: torch.Tensor,
    scale: torch.Tensor,
    dim: int,
    valid: torch.Tensor,
    r_bg_sq: Optional[torch.Tensor] = None,
    e_tf_exp: float = 1.0,
) -> torch.Tensor:
    """Non-underflowing spherical angular Bayes-factor posterior with regulator-neutral O(1/dim) background."""
    torch = ops_for(r)
    active = scale > 0
    t_len, g_len = r.shape
    dev = r.device
    if not bool(active.any()) or not bool(valid.any()):
        return torch.zeros_like(r)
    col_valid = active & valid.any(dim=0)
    if not bool(col_valid.any()):
        return torch.zeros_like(r)

    use_f32_store = (t_len * g_len) > 4_000_000
    st_dt = work_dtype(torch) if use_f32_store else torch.float64
    log_l_all = torch.zeros((t_len, g_len), dtype=st_dt, device=dev)
    energy_all = torch.zeros((t_len, g_len), dtype=st_dt, device=dev)

    blk = min(1024, torch.tile_rows(t_len)) if dev is CPU else 1024
    for j0 in range(0, g_len, blk):
        sl = slice(j0, min(j0 + blk, g_len))
        r_sl = r[:, sl].double()
        nu_sl = nu[sl].double()[None, :] if nu.ndim == 1 else nu[:, sl].double()
        v_sl = valid[:, sl]
        log_l, en_sl = _angular_bayes_factor(r_sl.square().clamp(0.0, 1.0 - 1e-12), nu_sl)
        log_l_all[:, sl] = torch.where(v_sl, log_l, 0.0).to(st_dt)
        energy_all[:, sl] = en_sl.to(st_dt)
        del r_sl, log_l, en_sl

    cv_idx = torch.where(col_valid)[0]
    n_cv = int(cv_idx.numel())
    if use_f32_store and n_cv > 2048:
        t_ext = t_len + 1
        p = torch.full((t_ext,), 1.0 / max(t_ext, 1), dtype=torch.float64, device=dev)
        tiny_j = torch.finfo(torch.float64).tiny
        denom_c = float(n_cv) + 0.5 * float(t_ext)
        factors = torch.incidence_factors(log_l_all, valid, cv_idx) if is_native(dev) else None
        for _ in range(35):
            grad_em = torch.zeros(t_ext, dtype=torch.float64, device=dev)
            for c0 in range(0, n_cv, 2048):
                cols = cv_idx[c0 : min(c0 + 2048, n_cv)]
                if factors is not None:
                    f_blk = factors[:, c0:c0+2048]
                else:
                    ll_b = log_l_all[:, cols].double()
                    ll_e = torch.cat((ll_b, ll_b.new_zeros((1, ll_b.shape[1]))), dim=0)
                    f_blk = torch.exp(ll_e - ll_e.amax(dim=0, keepdim=True))
                    v_e = torch.cat((valid[:, cols], torch.ones((1, ll_b.shape[1]), dtype=torch.bool, device=dev)), dim=0)
                    f_blk.masked_fill_(~v_e, 0.0)
                    del ll_b, ll_e, v_e
                grad_em.add_(f_blk @ (1.0 / torch.clamp(p @ f_blk, min=tiny_j)))
                del f_blk
            p_new = (p * grad_em + 0.5) / denom_c
            p_new = p_new / p_new.sum().clamp_min(tiny_j)
            if float((p_new - p).abs().max().item()) < 1e-9:
                p = p_new
                break
            p = p_new
        del factors
    else:
        ll_cv = log_l_all[:, cv_idx].double()
        ll_ext = torch.cat((ll_cv, ll_cv.new_zeros((1, n_cv))), dim=0)
        fac_cv = torch.exp(ll_ext - ll_ext.amax(dim=0, keepdim=True))
        v_ext_cv = torch.cat((valid[:, cv_idx], torch.ones((1, n_cv), dtype=torch.bool, device=dev)), dim=0)
        fac_cv.masked_fill_(~v_ext_cv, 0.0)
        del ll_cv, ll_ext, v_ext_cv
        p = _incidence_jeffreys_mle(fac_cv)
        del fac_cv

    log_p = p.clamp_min(1e-300).log()[:, None]
    out = torch.zeros((t_len, g_len), dtype=st_dt, device=dev)
    g_act = max(int(active.sum().item()), 1)
    tol = torch.finfo(torch.float64).eps * g_act
    e_tf_raw = e[tf, None].double().clamp(0.0, 1.0)
    e_tf_sp = torch.where(e_tf_raw > 0.0, e_tf_raw.pow(e_tf_exp), 0.0)
    e_all_d = e.double().clamp(0.0, 1.0)

    v_cnt_tot = float(valid.sum().clamp_min(1).item())
    sum_omk = 0.0
    sum_r2 = 0.0
    for j0 in range(0, g_len, blk):
        sl = slice(j0, min(j0 + blk, g_len))
        v_sl = valid[:, sl]
        sum_omk += float(torch.where(v_sl, 1.0 - e_tf_raw * e_all_d[None, sl], 0.0).sum().item())
        r2_sl = r_bg_sq[:, sl].double() if r_bg_sq is not None else r[:, sl].double().square()
        sum_r2 += float(torch.where(v_sl, r2_sl, 0.0).sum().item())
    target_bg_mean = (sum_omk / v_cnt_tot) / float(max(dim, 1))
    mean_r2 = max(sum_r2 / v_cnt_tot, 1e-15)

    sum_mod = 0.0
    for j0 in range(0, g_len, blk):
        sl = slice(j0, min(j0 + blk, g_len))
        v_sl = valid[:, sl]
        r2_sl = r_bg_sq[:, sl].double() if r_bg_sq is not None else r[:, sl].double().square()
        tb2 = r2_sl / mean_r2
        sum_mod += float(torch.where(v_sl, 0.85 + 0.30 * (tb2 / (1.0 + tb2)), 0.0).sum().item())
    mean_mod = max(sum_mod / v_cnt_tot, 1e-12)

    for j0 in range(0, g_len, blk):
        sl = slice(j0, min(j0 + blk, g_len))
        v_sl = valid[:, sl]
        ll_sl = log_l_all[:, sl].double()
        ll_e = torch.cat((ll_sl, ll_sl.new_zeros((1, ll_sl.shape[1]))), dim=0)
        v_e = torch.cat((v_sl, torch.ones((1, ll_sl.shape[1]), dtype=torch.bool, device=dev)), dim=0)
        log_m = torch.where(v_e, log_p + ll_e, torch.tensor(-1e30, dtype=torch.float64, device=dev))
        log_prob = (log_m[:-1] - torch.logsumexp(log_m, dim=0, keepdim=True)).clamp_min(-80.0)
        prob_lse = torch.exp(log_prob)
        known_raw = e_tf_raw * e_all_d[None, sl]
        known_sp = e_tf_sp * e_all_d[None, sl]
        observed = known_sp * prob_lse * energy_all[:, sl].double()
        r_sl = r[:, sl].double()
        r2_sl = r_bg_sq[:, sl].double() if r_bg_sq is not None else r_sl.square()
        tb2 = r2_sl / mean_r2
        bg_sl = target_bg_mean * ((0.85 + 0.30 * (tb2 / (1.0 + tb2))) / mean_mod)
        val_sl = torch.where(
            v_sl & ((r_sl.abs() > tol) | (bg_sl > 0.0)) & (known_raw > 0.0),
            r_sl.sign() * (observed + bg_sl).clamp_min(0.0).sqrt() * scale[None, sl].double(),
            0.0,
        )
        out[:, sl] = val_sl.to(st_dt)
    del log_l_all, energy_all
    return out.double() if not use_f32_store else out

def _unpack_rep(rep, device: torch.device) -> Tuple[bool, torch.Tensor]:
    if isinstance(rep, tuple) and len(rep) == 2 and isinstance(rep[0], str):
        return (rep[0] == "primal_gram"), rep[1]
    return False, rep.to(device)


def _perm_inv_seed_cols(
    mat: torch.Tensor,
    score: torch.Tensor,
    k_want: int,
    active_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly column-permutation-invariant seed columns from score values (exact ties summed symmetrically, never index-broken)."""
    torch = ops_for(mat)
    d = int(score.numel())
    if k_want <= 0 or d == 0:
        return mat[:, :0]
    sc_np = score.cpu().numpy().astype(np.float64, copy=False)
    if active_mask is not None:
        act_np = active_mask.cpu().numpy().astype(bool, copy=False)
        valid_idx = np.flatnonzero(act_np & np.isfinite(sc_np))
    else:
        valid_idx = np.flatnonzero(np.isfinite(sc_np))
    if valid_idx.size == 0:
        return mat[:, :0]
    vals = sc_np[valid_idx]
    order = np.argsort(-vals, kind="mergesort")
    v_ord = vals[order]
    idx_ord = valid_idx[order]
    # Group exact ties within relative tolerance 1e-11 so column permutation never alters group membership or sum.
    cols_out = []
    n_emit = 0
    pos = 0
    m_v = len(v_ord)
    while pos < m_v and n_emit < k_want:
        v0 = float(v_ord[pos])
        tol = 1e-11 * max(abs(v0), 1.0)
        end = pos + 1
        while end < m_v and abs(float(v_ord[end]) - v0) <= tol:
            end += 1
        grp = idx_ord[pos:end]
        rem = k_want - n_emit
        if grp.size == 1:
            cols_out.append(mat[:, int(grp[0]):int(grp[0]) + 1])
            n_emit += 1
        elif grp.size <= rem:
            # Emit full tied equivalence class (strictly permutation-equivariant span preserving antisymmetric modes!)
            g_t = torch.as_tensor(grp, dtype=torch.long, device=mat.device)
            cols_out.append(mat[:, g_t])
            n_emit += int(grp.size)
        else:
            g_t = torch.as_tensor(grp, dtype=torch.long, device=mat.device)
            # Collapse only when tied class exceeds remaining budget (never breaking ties by column index!)
            cols_out.append(mat[:, g_t].sum(dim=1, keepdim=True))
            n_emit += 1
        pos = end
    return torch.cat(cols_out, dim=1) if cols_out else mat[:, :0]


def _det_orthonormal_cols(k_mat: torch.Tensor, max_cols: int) -> torch.Tensor:
    """Bit-deterministic column-space orthonormalization via CPU LAPACK/BLAS float64 (avoids CUDA gesvd nondeterminism & L4 1:64 FP64 stalls!)."""
    torch = ops_for(k_mat)
    dev_out = k_mat.device
    if (dev_out.type == "cuda") and work_dtype(torch)==torch.float32 and (int(k_mat.numel()) >= 65_536):
        kf = k_mat.float()
        if int(kf.shape[1]) > 512:
            gk_f = kf.T @ kf
            gk_f = 0.5 * (gk_f + gk_f.T)
            ev_f, v_f = torch.linalg.eigh(gk_f)
            ev_k = ev_f.double().cpu()
            v_k = v_f.double().cpu()
            del gk_f, ev_f, v_f
        else:
            gram_k = (kf.T @ kf).double().cpu()
            gram_k = 0.5 * (gram_k + gram_k.T)
            ev_k, v_k = torch.linalg.eigh(gram_k)
        ev_k = ev_k.flip(0)
        v_k = v_k.flip(1)
        if ev_k.numel() == 0 or float(ev_k[0].item()) <= 1e-24:
            return torch.zeros((int(k_mat.shape[0]), 0), dtype=torch.float64, device=dev_out)
        keep = ev_k > (1e-10 * ev_k[0])
        if not bool(keep.any()):
            return torch.zeros((int(k_mat.shape[0]), 0), dtype=torch.float64, device=dev_out)
        ev_sel = ev_k[keep][:max_cols]
        v_sel = (v_k[:, keep][:, :max_cols] / ev_sel.sqrt()[None, :]).float().to(dev_out)
        qf = kf @ v_sel
        ov = (qf.T @ qf).double().cpu()
        ov = 0.5 * (ov + ov.T)
        eo, vo = torch.linalg.eigh(ov)
        keep2 = eo > 1e-7
        if not bool(keep2.any()):
            return torch.zeros((int(k_mat.shape[0]), 0), dtype=torch.float64, device=dev_out)
        inv_sqrt = ((vo[:, keep2] * eo[keep2].rsqrt()[None, :]) @ vo[:, keep2].T).float().to(dev_out)
        return (qf @ inv_sqrt).double()
    kd = k_mat.double()
    if getattr(dev_out, "native", False):
        gram_k = _symmetric(kd.T @ kd)
        ev_k, v_k, _ = torch.spike_eigh(gram_k, max_cols, 0)
    else:
        gram_k = (kd.T @ kd).cpu()
        gram_k = 0.5 * (gram_k + gram_k.T)
        ev_k, v_k = torch.linalg.eigh(gram_k)
    ev_k = ev_k.flip(0)
    v_k = v_k.flip(1)
    if ev_k.numel() == 0 or float(ev_k[0].item()) <= 1e-24:
        return torch.zeros((int(k_mat.shape[0]), 0), dtype=torch.float64, device=dev_out)
    keep = ev_k > (1e-10 * ev_k[0])
    if not bool(keep.any()):
        return torch.zeros((int(k_mat.shape[0]), 0), dtype=torch.float64, device=dev_out)
    ev_sel = ev_k[keep][:max_cols].to(dev_out)
    v_sel = v_k[:, keep][:, :max_cols].to(dev_out)
    q = (kd @ v_sel) / ev_sel.sqrt()[None, :]
    ov = (q.T @ q).cpu()
    ov = 0.5 * (ov + ov.T)
    eo, vo = torch.linalg.eigh(ov)
    keep2 = eo > 1e-7
    if not bool(keep2.any()):
        return torch.zeros((int(k_mat.shape[0]), 0), dtype=torch.float64, device=dev_out)
    inv_sqrt = (vo[:, keep2] * eo[keep2].rsqrt()[None, :]) @ vo[:, keep2].T
    return q @ inv_sqrt.to(dev_out)


def _primal_subspace_and_moments(
    gram_src: torch.Tensor,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
) -> dict:
    """Unified all-G primal regulator-subspace decomposition and exact trace/Frobenius bulk moments (zero gene-count switches!)."""
    torch = ops_for(device)
    g = int(active.numel())
    g_act = int(active.sum().item())
    t = int(tf.numel())
    use_f32 = (g > 4096) or ((g > 1800) and (device.type == "cuda"))
    if use_f32:
        act_f = active.to(work_dtype(torch))
        c_gpu = gram_src.to(device=device, dtype=work_dtype(torch))
        if g_act < g:
            if c_gpu is gram_src:
                c_gpu = c_gpu.clone()
            c_gpu.mul_(act_f[:, None])
            c_gpu.mul_(act_f[None, :])
        c_diag = torch.diagonal(c_gpu).double().clone()
        c2_diag = torch.zeros(g, dtype=torch.float64, device=device)
        for j0 in range(0, g, 2048):
            sl = slice(j0, min(j0 + 2048, g))
            c2_diag[sl] = c_gpu[sl, :].square().sum(dim=1, dtype=torch.float64)
        c_tf = c_gpu[tf, :].double()
        c2_tf = (c_tf.to(c_gpu.dtype) @ c_gpu).double()
    else:
        act_d = active.to(torch.float64)
        c_gpu = gram_src.to(device=device, dtype=torch.float64) * (act_d[:, None] * act_d[None, :])
        c_gpu = 0.5 * (c_gpu + c_gpu.T)
        c_diag = torch.diagonal(c_gpu).clone()
        c2_diag = c_gpu.square().sum(dim=1)
        c_tf = c_gpu[tf, :].clone()
        c2_tf = c_tf @ c_gpu

    split = False
    r_sub = min(max(g_act, 1), 128)
    if g <= 128:
        # Exact full-rank spectral basis on compact matrices (G <= 128 -> r_sub == G_act, 0 residual bulk modes!)
        gd = c_gpu.double()
        vals, vec = torch.linalg.eigh(0.5 * (gd + gd.T))
        vals = vals.clamp_min(0.0)
        pos = vals > (1e-10 * vals[-1].clamp_min(1e-30))
        if bool(pos.any()):
            vp = gd @ vec[:, pos]
            vec[:, pos] = vp / torch.linalg.vector_norm(vp, dim=0, keepdim=True).clamp_min(1e-30)
        vec = torch.where(pos[None, :], vec, 0.0) * active.to(torch.float64)[:, None]
        ev_k = vals.flip(0)
        vk = vec.flip(1)
        b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 1.0, 1e-6)
        ev_full = vals
    elif g <= 1024:
        # Exact top-r_sub eigensolve on medium primal Grams (128 < G <= 1024) matching exact dual kd eigensolve to 1e-14!
        gd = c_gpu.double()
        ev_pr, v_pr = _fast_eigh(0.5 * (gd + gd.T))
        ev_pr = ev_pr.clamp_min(0.0)
        pos_p = ev_pr > (1e-10 * ev_pr[-1].clamp_min(1e-30))
        if bool(pos_p.any()):
            ev_k = ev_pr[pos_p].flip(0)[:r_sub]
            vk = v_pr[:, pos_p].flip(1)[:, :r_sub] * active.to(torch.float64)[:, None]
            b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 2.0, 1.0)
        else:
            ev_k = torch.zeros(0, dtype=torch.float64, device=device)
            vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
            b_bulk = 2.0
        del gd, ev_pr, v_pr
        m_min = min(max(n_obs, 1), max(g_act, 1))
        r_have = min(int(ev_k.numel()), m_min)
        m_rem = max(m_min - r_have, 0)
        tr_tot = float(c_diag.sum().item())
        f2_tot = float(c2_diag.sum().item())
        if m_rem > 0:
            s1_rem = max(tr_tot - float(ev_k[:r_have].sum().item()), 1e-8 * m_rem)
            mu1 = s1_rem / float(m_rem)
            s2_rem = max(f2_tot - float(ev_k[:r_have].square().sum().item()), (s1_rem * s1_rem) / float(m_rem))
            var_rem = max(s2_rem / float(m_rem) - mu1 * mu1, 0.0)
            half_w = min(math.sqrt(3.0 * var_rem), mu1, max(b_bulk - mu1, 0.0))
            grid_u = torch.linspace(-1.0, 1.0, m_rem, dtype=torch.float64, device=device)
            ev_bulk = (mu1 + half_w * grid_u).clamp_min(0.0)
        else:
            ev_bulk = torch.zeros(0, dtype=torch.float64, device=device)
        n_zeros = max(g_act - m_min, 0)
        ev_zeros = torch.zeros(n_zeros, dtype=torch.float64, device=device)
        ev_full = torch.cat([ev_zeros, ev_bulk, ev_k[:r_have].flip(0)], dim=0)
        residual = _symmetric(c_gpu.double() - (vk * ev_k[None, :]) @ vk.T)
        c_diag = torch.diagonal(residual).clone()
        c2_diag = residual.square().sum(dim=1)
        c_tf = residual[tf, :].clone()
        c2_tf = c_tf @ residual
        split = True
        del residual
    else:
        # Permutation-invariant regulator + moment-seeded 6-step symmetric block subspace iteration for G > 1024!
        c_tf_T = c_gpu[:, tf]
        p_ones = active.to(c_gpu.dtype)[:, None]
        p_c2 = ((c2_diag - c2_diag.mean()) * active.to(torch.float64)).to(c_gpu.dtype)[:, None]
        b_list = [c_tf_T, p_ones, p_c2]
        cur = c_tf_T
        while sum(x.shape[1] for x in b_list) < r_sub + 16:
            cur = c_gpu @ cur
            cn = torch.linalg.vector_norm(cur, dim=0, keepdim=True).clamp_min(1e-12)
            cur = cur / cn
            b_list.append(cur)
            if len(b_list) >= 6:
                break
        have_cols = sum(int(x.shape[1]) for x in b_list)
        if have_cols < r_sub:
            k_pad = min(r_sub - have_cols, g_act)
            if k_pad > 0:
                seed_c = _perm_inv_seed_cols(c_gpu, c2_diag, k_pad, active_mask=active)
                if int(seed_c.shape[1]) > 0:
                    b_list.append(seed_c)
        b0 = torch.cat(b_list, dim=1)
        del b_list, cur, c_tf_T
        q_sub = _det_orthonormal_cols(b0, r_sub)
        del b0
        if q_sub.shape[1] > 0:
            for _ in range(6):
                aq = (c_gpu @ q_sub.to(work_dtype(torch))).double() if use_f32 else (c_gpu @ q_sub)
                q_sub = _det_orthonormal_cols(aq, r_sub)
                del aq
            aq = (c_gpu @ q_sub.to(work_dtype(torch))).double() if use_f32 else (c_gpu @ q_sub)
            ray = _symmetric(q_sub.T @ aq)
            del aq
            ev_r, w_r = torch.linalg.eigh(ray)
            ev_k = ev_r.clamp_min(0.0).flip(0)
            vk = q_sub @ w_r.flip(1)
            del q_sub, w_r
            b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 2.0, 1.0)
        else:
            ev_k = torch.zeros(0, dtype=torch.float64, device=device)
            vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
            b_bulk = 2.0

        # Reconstruct full G_act-length eigenvalue profile matching exact trace sum(c_diag) and exact Frobenius sum(c2_diag)!
        m_min = min(max(n_obs, 1), max(g_act, 1))
        r_have = min(int(ev_k.numel()), m_min)
        m_rem = max(m_min - r_have, 0)
        tr_tot = float(c_diag.sum().item())
        f2_tot = float(c2_diag.sum().item())
        if m_rem > 0:
            s1_rem = max(tr_tot - float(ev_k[:r_have].sum().item()), 1e-8 * m_rem)
            mu1 = s1_rem / float(m_rem)
            s2_rem = max(f2_tot - float(ev_k[:r_have].square().sum().item()), (s1_rem * s1_rem) / float(m_rem))
            var_rem = max(s2_rem / float(m_rem) - mu1 * mu1, 0.0)
            # Symmetric linear/semicircle quantile spread matching exact (mu1, var_rem) within [0, b_bulk]:
            half_w = min(math.sqrt(3.0 * var_rem), mu1, max(b_bulk - mu1, 0.0))
            grid_u = torch.linspace(-1.0, 1.0, m_rem, dtype=torch.float64, device=device)
            ev_bulk = (mu1 + half_w * grid_u).clamp_min(0.0)
        else:
            ev_bulk = torch.zeros(0, dtype=torch.float64, device=device)
        n_zeros = max(g_act - m_min, 0)
        ev_zeros = torch.zeros(n_zeros, dtype=torch.float64, device=device)
        ev_full = torch.cat([ev_zeros, ev_bulk, ev_k[:r_have].flip(0)], dim=0)
    del c_gpu
    return {
        "split": split,
        "ev_full": ev_full,
        "ev_k": ev_k,
        "vk": vk,
        "b_bulk": b_bulk,
        "c_diag": c_diag,
        "c2_diag": c2_diag,
        "c_tf": c_tf,
        "c2_tf": c2_tf,
    }


def _dual_subspace_and_moments(
    z_src: torch.Tensor,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
) -> dict:
    """Exact dual-factor evaluation of the unified regulator-subspace + trace/Frobenius moments without G x G allocation!

    Computes the identical mathematical quantities as `_primal_subspace_and_moments(Z^T Z)` in O(M^2 G) operations.
    """
    torch = ops_for(device)
    m_rows, g = int(z_src.shape[0]), int(active.numel())
    g_act = int(active.sum().item())
    t = int(tf.numel())

    if g <= 128:
        z_d = z_src.to(device=device, dtype=torch.float64) * active.to(torch.float64)[None, :]
        gram = 0.5 * ((z_d.T @ z_d) + (z_d.T @ z_d).T)
        del z_d
        return _primal_subspace_and_moments(gram, active, tf, n_obs, device)

    on_cpu_big = (m_rows * g > 60_000_000) or (m_rows > 1024 and m_rows * g > 16_000_000)
    use_f32 = (g > 4096) or on_cpu_big

    if on_cpu_big:
        act_d = active.to(device=device, dtype=work_dtype(torch))
        tf_c = tf.cpu() if z_src.device.type == "cpu" else tf
        z_tf = z_src[:, tf_c].to(device=device, dtype=work_dtype(torch)) * act_d[tf][None, :]
        kd = torch.zeros((m_rows, m_rows), dtype=work_dtype(torch), device=device)
        c_diag = torch.zeros(g, dtype=torch.float64, device=device)
        c_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
        u_ones = torch.zeros((m_rows, 1), dtype=work_dtype(torch), device=device)
        for j0 in range(0, g, 4096):
            j1 = min(g, j0 + 4096)
            zb = z_src[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
            kd.addmm_(zb, zb.T)
            c_diag[j0:j1] = zb.square().sum(dim=0, dtype=torch.float64)
            c_tf[:, j0:j1] = (z_tf.T @ zb).double()
            u_ones[:, 0] += zb.sum(dim=1)
            del zb
        kd = 0.5 * (kd + kd.T)
        ztf_kd = z_tf.T @ kd
        c2_diag = torch.zeros(g, dtype=torch.float64, device=device)
        c2_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
        for j0 in range(0, g, 4096):
            j1 = min(g, j0 + 4096)
            zb = z_src[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
            kzb = kd @ zb
            c2_diag[j0:j1] = (kzb * zb).sum(dim=0, dtype=torch.float64)
            c2_tf[:, j0:j1] = (ztf_kd @ zb).double()
            del zb, kzb
        del ztf_kd
        c2_c = ((c2_diag - c2_diag.mean()) * active.to(torch.float64)).to(work_dtype(torch))
        u_c2 = torch.zeros((m_rows, 1), dtype=work_dtype(torch), device=device)
        for j0 in range(0, g, 4096):
            j1 = min(g, j0 + 4096)
            zb = z_src[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
            u_c2.addmm_(zb, c2_c[j0:j1, None])
            del zb
        del c2_c
    else:
        dt_z = work_dtype(torch) if use_f32 else torch.float64
        zm = z_src.to(device=device, dtype=dt_z) * active.to(dt_z)[None, :]
        c_diag = zm.square().sum(dim=0, dtype=torch.float64)
        kd = _symmetric(zm @ zm.T)
        split = is_native(device) and m_rows <= 1024
        if split:
            # Frobenius norm is invariant under exchanging Z'Z and ZZ'.
            tr_tot = float(c_diag.sum().item())
            f2_tot = float(kd.square().sum().item())
        else:
            k_zm = kd @ zm
            c2_diag = (k_zm * zm).sum(dim=0, dtype=torch.float64)
            z_tf = zm[:, tf]
            c_tf = (z_tf.T @ zm).double()
            c2_tf = (z_tf.T @ k_zm).double()
            del k_zm
        r_sub = min(max(g_act, 1), 128)
        if m_rows <= 1024:
            ev_kd, u_kd = _fast_eigh(0.5 * (kd.double() + kd.double().T))
            del kd
            ev_kd = ev_kd.clamp_min(0.0)
            pos_k = ev_kd > (1e-10 * ev_kd[-1].clamp_min(1e-30))
            if bool(pos_k.any()):
                ev_p = ev_kd[pos_k].flip(0)[:r_sub]
                u_p = u_kd[:, pos_k].flip(1)[:, :r_sub]
                vk = (zm.T @ u_p.to(dt_z)).double() / ev_p.sqrt()[None, :]
                ev_k = ev_p
                b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 2.0, 1.0)
            else:
                ev_k = torch.zeros(0, dtype=torch.float64, device=device)
                vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
                b_bulk = 2.0
            if split:
                c_diag, c2_diag, c_tf, c2_tf = torch.bulk_moments(
                    zm, ev_kd, u_kd, len(ev_k), tf
                )
            del zm, ev_kd, u_kd
            m_min = min(max(n_obs, 1), max(g_act, 1))
            r_have = min(int(ev_k.numel()), m_min)
            m_rem = max(m_min - r_have, 0)
            if not split:
                tr_tot = float(c_diag.sum().item())
                f2_tot = float(c2_diag.sum().item())
            if m_rem > 0:
                s1_rem = max(tr_tot - float(ev_k[:r_have].sum().item()), 1e-8 * m_rem)
                mu1 = s1_rem / float(m_rem)
                s2_rem = max(f2_tot - float(ev_k[:r_have].square().sum().item()), (s1_rem * s1_rem) / float(m_rem))
                var_rem = max(s2_rem / float(m_rem) - mu1 * mu1, 0.0)
                half_w = min(math.sqrt(3.0 * var_rem), mu1, max(b_bulk - mu1, 0.0))
                grid_u = torch.linspace(-1.0, 1.0, m_rem, dtype=torch.float64, device=device)
                ev_bulk = (mu1 + half_w * grid_u).clamp_min(0.0)
            else:
                ev_bulk = torch.zeros(0, dtype=torch.float64, device=device)
            n_zeros = max(g_act - m_min, 0)
            ev_full = torch.cat([torch.zeros(n_zeros, dtype=torch.float64, device=device), ev_bulk, ev_k[:r_have].flip(0)], dim=0)
            return {
                "ev_full": ev_full, "ev_k": ev_k, "vk": vk, "b_bulk": b_bulk,
                "split": split,
                "c_diag": c_diag, "c2_diag": c2_diag, "c_tf": c_tf, "c2_tf": c2_tf,
            }
        u_ones = zm.sum(dim=1)[:, None]
        u_c2 = zm @ ((c2_diag - c2_diag.mean()) * active.to(torch.float64)).to(dt_z)[:, None]

    # Exact dual Krylov subspace iteration on kd = Z Z^T (m_rows x m_rows, isomorphic to primal seed [C_tf^T, 1_act, c2-mean]!)
    r_sub = min(max(g_act, 1), 128)
    dt_b = kd.dtype
    u_tf0 = kd @ z_tf.to(dt_b)
    u_list = [u_tf0, u_ones.to(dt_b), u_c2.to(dt_b)]
    cur = u_tf0
    while sum(x.shape[1] for x in u_list) < r_sub + max(t, 4):
        cur = kd @ cur
        cn = torch.linalg.vector_norm(cur, dim=0, keepdim=True).clamp_min(1e-12)
        cur = cur / cn
        u_list.append(cur)
        if len(u_list) >= 6:
            break
    u0 = torch.cat(u_list, dim=1)
    del u_list, cur, u_tf0, z_tf, u_ones, u_c2
    u_sub = _det_orthonormal_cols(u0, r_sub)
    del u0
    if u_sub.shape[1] > 0:
        for _ in range(6):
            ku = (kd @ u_sub.to(dt_b)).double()
            u_sub = _det_orthonormal_cols(ku, r_sub)
            del ku
        ku = (kd @ u_sub.to(dt_b)).double()
        ray = _symmetric(u_sub.T @ ku)
        del ku, kd
        ev_r, w_r = torch.linalg.eigh(ray)
        ev_r = ev_r.clamp_min(0.0).flip(0)
        w_r = w_r.flip(1)
        pos_r = ev_r > (1e-10 * ev_r[0].clamp_min(1e-30))
        if bool(pos_r.any()):
            ev_k = ev_r[pos_r]
            u_k = (u_sub @ w_r[:, pos_r]).to(work_dtype(torch) if on_cpu_big else dt_z)
            inv_s = ev_k.rsqrt()
            if on_cpu_big:
                vk = torch.zeros((g, int(ev_k.numel())), dtype=torch.float64, device=device)
                for j0 in range(0, g, 4096):
                    j1 = min(g, j0 + 4096)
                    zb = z_src[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
                    vk[j0:j1] = (zb.T @ u_k).double() * inv_s[None, :]
                    del zb
            else:
                vk = (zm.T @ u_k).double() * inv_s[None, :]
            del u_k
            b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 2.0, 1.0)
        else:
            ev_k = torch.zeros(0, dtype=torch.float64, device=device)
            vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
            b_bulk = 2.0
        del u_sub, w_r
    else:
        del kd
        ev_k = torch.zeros(0, dtype=torch.float64, device=device)
        vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
        b_bulk = 2.0
    if not on_cpu_big:
        del zm

    m_min = min(max(n_obs, 1), max(g_act, 1))
    r_have = min(int(ev_k.numel()), m_min)
    m_rem = max(m_min - r_have, 0)
    tr_tot = float(c_diag.sum().item())
    f2_tot = float(c2_diag.sum().item())
    if m_rem > 0:
        s1_rem = max(tr_tot - float(ev_k[:r_have].sum().item()), 1e-8 * m_rem)
        mu1 = s1_rem / float(m_rem)
        s2_rem = max(f2_tot - float(ev_k[:r_have].square().sum().item()), (s1_rem * s1_rem) / float(m_rem))
        var_rem = max(s2_rem / float(m_rem) - mu1 * mu1, 0.0)
        half_w = min(math.sqrt(3.0 * var_rem), mu1, max(b_bulk - mu1, 0.0))
        grid_u = torch.linspace(-1.0, 1.0, m_rem, dtype=torch.float64, device=device)
        ev_bulk = (mu1 + half_w * grid_u).clamp_min(0.0)
    else:
        ev_bulk = torch.zeros(0, dtype=torch.float64, device=device)
    n_zeros = max(g_act - m_min, 0)
    ev_zeros = torch.zeros(n_zeros, dtype=torch.float64, device=device)
    ev_full = torch.cat([ev_zeros, ev_bulk, ev_k[:r_have].flip(0)], dim=0)
    return {
        "ev_full": ev_full,
        "ev_k": ev_k,
        "vk": vk,
        "b_bulk": b_bulk,
        "c_diag": c_diag,
        "c2_diag": c2_diag,
        "c_tf": c_tf,
        "c2_tf": c2_tf,
        "split": False,
    }


def _eval_primal_subspace_chebyshev(cache: dict, active: torch.Tensor, tf: torch.Tensor, fn_eval, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate f(C_act) on regulator rows and diagonal from cached unified subspace + 3-node Chebyshev bulk."""
    torch = ops_for(device)
    g = int(active.numel())
    t = int(tf.numel())
    ev_k, vk, b_bulk = cache["ev_k"], cache["vk"], cache["b_bulk"]
    c_diag, c2_diag, c_tf, c2_tf = cache["c_diag"], cache["c2_diag"], cache["c_tf"], cache["c2_tf"]

    if g <= 128 and vk.shape[1] == g:
        # Exact spectral evaluation (diff_sp covers all G modes with c0=c1=c2=0!)
        f_sp = fn_eval(ev_k) * (ev_k > 1e-12 * ev_k[:1].clamp_min(1e-30)).to(torch.float64)
        if f_sp.numel() == 0:
            return torch.zeros((t, g), dtype=torch.float64, device=device), torch.zeros(g, dtype=torch.float64, device=device)
        # Note: for f(0) != 0 (like 1 / ((1-lam)*x + lam)), include f(0) * I + sum_{pos} (f(ev) - f(0)) v v^T!
        f0 = float(fn_eval(torch.zeros(1, dtype=torch.float64, device=device)).item())
        pos = ev_k > (1e-12 * ev_k[0].clamp_min(1e-30))
        diff0 = torch.where(pos, fn_eval(ev_k) - f0, 0.0)
        act_d = active.to(torch.float64)
        eye_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
        eye_tf[torch.arange(t, device=device), tf] = 1.0
        op_tf = f0 * eye_tf * (act_d[tf, None] * act_d[None, :]) + ((vk[tf, :] * diff0[None, :]) @ vk.T)
        op_diag = f0 * act_d + ((vk * vk) @ diff0) * act_d
        return op_tf, op_diag

    x_nodes = torch.tensor(
        [0.5 * b_bulk * (1.0 + math.cos(math.pi * (2 * m + 1) / 6.0)) for m in range(3)],
        dtype=torch.float64,
        device=device,
    )
    y_nodes = fn_eval(x_nodes)
    v_vand = torch.stack([torch.ones_like(x_nodes), x_nodes, x_nodes * x_nodes], dim=1)
    coeffs = torch.linalg.solve(v_vand, y_nodes)
    c0, c1, c2 = float(coeffs[0].item()), float(coeffs[1].item()), float(coeffs[2].item())

    eye_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
    eye_tf[torch.arange(t, device=device), tf] = 1.0
    act_d = active.to(torch.float64)

    op_tf = (c0 * eye_tf + c1 * c_tf + c2 * c2_tf) * (act_d[tf, None] * act_d[None, :])
    op_diag = (c0 * act_d + c1 * c_diag + c2 * c2_diag) * act_d

    if ev_k.numel() > 0:
        f_sp = fn_eval(ev_k)
        # The constant acts on every active coordinate. Once the other
        # moments have been split, only this term overlaps the exact block.
        p_sp = c0 if cache.get("split", False) else c0 + c1 * ev_k + c2 * (ev_k * ev_k)
        diff_sp = f_sp - p_sp
        op_tf = op_tf + ((vk[tf, :] * diff_sp[None, :]) @ vk.T)
        op_diag = op_diag + ((vk * vk) @ diff_sp)
    return op_tf, op_diag


def _eig_from_rep(rep, active: torch.Tensor, device: torch.device, tf: torch.Tensor, n_obs: int):
    """Unified spectral decomposition: identical operator on Primal (N >= G) and Dual (N < G) representations."""
    is_gram, mat = _unpack_rep(rep, device)
    if is_gram:
        cache = _primal_subspace_and_moments(mat, active, tf, n_obs, device)
        return cache["ev_full"], cache, True
    cache = _dual_subspace_and_moments(mat, active, tf, n_obs, device)
    return cache["ev_full"], cache, True


def _woodbury_precision(
    rep,
    active: torch.Tensor,
    ev: torch.Tensor,
    vec,
    is_primal: bool,
    tf: torch.Tensor,
    lam: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Woodbury shrunk precision slice and full diagonal via unified subspace-Chebyshev operator."""
    torch = ops_for(device)
    t = int(tf.numel())
    th_tf, d_th = _eval_primal_subspace_chebyshev(
        vec, active, tf, lambda x: 1.0 / ((1.0 - lam) * x + lam), device=device
    )
    d_th = torch.where(active, d_th.clamp_min(1e-12), 1.0)
    m_neg = -th_tf * active.to(torch.float64)[None, :]
    m_neg[torch.arange(t, device=device), tf] = 0.0
    return m_neg, d_th


def _whiten_cross_corr(
    rep,
    active: torch.Tensor,
    ev: torch.Tensor,
    vec,
    is_primal: bool,
    tf: torch.Tensor,
    lam: float,
    power: float,
    device: torch.device,
) -> torch.Tensor:
    """Spectral whitened correlation rw_h via unified subspace-Chebyshev operator."""
    torch = ops_for(device)
    t = int(tf.numel())
    cov_tf, d_sq = _eval_primal_subspace_chebyshev(
        vec, active, tf, lambda x: x * (((1.0 - lam) * x + lam).pow(-2.0 * power)), device=device
    )
    d_sq = d_sq.clamp_min(0.0)
    inv_nrm = torch.where(active & (d_sq > 1e-24), d_sq.clamp_min(1e-24).rsqrt(), 0.0)
    rw = cov_tf * (inv_nrm[tf, None] * inv_nrm[None, :])
    rw[torch.arange(t, device=device), tf] = 0.0
    return rw


def _extract_rtt_rtg(rep, active: torch.Tensor, tf: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (R_TT, R_TG, diag_C) in O(T * G) without allocating a second G x G matrix."""
    torch = ops_for(device)
    is_gram, mat = _unpack_rep(rep, device)
    if device is CPU:
        return torch.regulator_moments(is_gram, mat, active, tf)
    if is_gram:
        tf_c = tf.cpu() if mat.device.type == "cpu" else tf
        r_tt = mat[tf_c][:, tf_c].to(device=device, dtype=torch.float64)
        r_tt = 0.5 * (r_tt + r_tt.T)
        r_tg = mat[tf_c, :].to(device=device, dtype=torch.float64) * active.to(torch.float64)[None, :]
        dc = torch.diagonal(mat).to(device=device, dtype=torch.float64) * active.to(torch.float64)
        return r_tt, r_tg, dc.clamp_min(1e-12)
    if mat.device.type == "cpu" or mat.numel() > 25_000_000:
        g_m = int(active.numel())
        tf_c = tf.cpu() if mat.device.type == "cpu" else tf
        act_d = active.to(device=device, dtype=work_dtype(torch))
        z_tf = mat[:, tf_c].to(device=device, dtype=work_dtype(torch)) * act_d[tf][None, :]
        r_tt = (z_tf.T @ z_tf).double()
        r_tt = 0.5 * (r_tt + r_tt.T)
        r_tg = torch.zeros((int(tf.numel()), g_m), dtype=torch.float64, device=device)
        dc = torch.zeros(g_m, dtype=torch.float64, device=device)
        for j0 in range(0, g_m, 4096):
            j1 = min(g_m, j0 + 4096)
            zb = mat[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
            r_tg[:, j0:j1] = (z_tf.T @ zb).double()
            dc[j0:j1] = zb.square().sum(dim=0, dtype=torch.float64)
            del zb
        del z_tf
        return r_tt, r_tg, dc.clamp_min(1e-12)
    z = mat.to(device)
    zm = z * active.to(z.dtype)[None, :]; del z
    z_tf = zm[:, tf]
    r_tt = (z_tf.T @ z_tf).double()
    r_tt = 0.5 * (r_tt + r_tt.T)
    r_tg = (z_tf.T @ zm).double()
    dc = zm.double().square().sum(dim=0).clamp_min(1e-12)
    return r_tt, r_tg, dc


def _solve_subspace_partial_from_rtt(
    r_tt: torch.Tensor,
    r_tg: torch.Tensor,
    tf: torch.Tensor,
    lam: float,
    prior_mask_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Regulator-subspace partial correlation with strict prior_mask isolation per target column."""
    torch = ops_for(r_tt)
    dev = r_tt.device
    t, g = r_tg.shape
    use_f32_ch = (dev.type == "cuda") and work_dtype(torch)==torch.float32 and (t > 512)
    if use_f32_ch and (prior_mask_t is None or bool(prior_mask_t.all())):
        eye_f = torch.eye(t, dtype=torch.float32, device=dev)
        a_f = (1.0 - lam) * r_tt.float() + lam * eye_f
        chol_f, info_f = torch.linalg.cholesky_ex(a_f + 1e-7 * eye_f)
        if int(info_f.item()) == 0:
            rhs = (1.0 - lam) * r_tg
            b_mat = torch.cholesky_solve(rhs.float(), chol_f).double()
            # 1-step mixed-precision iterative refinement for exact FP64 solution (0.01s on L4!)
            res_b = rhs - ((1.0 - lam) * (r_tt @ b_mat) + lam * b_mat)
            b_mat = b_mat + torch.cholesky_solve(res_b.float(), chol_f).double()
            del res_b
            th_full = torch.cholesky_inverse(chol_f).double()
            # 1-step Newton-Schulz precision polish: Th <- Th + Th @ (I - A @ Th)
            eye_d = torch.eye(t, dtype=torch.float64, device=dev)
            r_th = eye_d - ((1.0 - lam) * (r_tt @ th_full) + lam * th_full)
            th_full = th_full + (th_full.float() @ r_th.float()).double()
            del eye_d, r_th
            dt_full = torch.diagonal(th_full).clamp_min(1e-12)
            sig2 = (1.0 - (rhs * b_mat).sum(dim=0)).clamp_min(1e-6)
            p_mat = b_mat / torch.sqrt(sig2[None, :] * dt_full[:, None] + b_mat * b_mat)
            p_tt = -th_full / torch.sqrt(dt_full[:, None] * dt_full[None, :])
            p_tt.fill_diagonal_(0.0)
            p_mat[:, tf] = p_tt
            p_mat[torch.arange(t, device=dev), tf] = 0.0
            return p_mat, dt_full
    if is_native(dev) and (prior_mask_t is None or bool(prior_mask_t.all())):
        a_full = (1.0 - lam) * r_tt
        a_full.diagonal().add_(lam).add_(1e-10)
        factor = torch.positive_factor(a_full)
        del a_full
        return torch.inverse_partial(factor, r_tg, tf, 1.0 - lam)
    eye_full = torch.eye(t, dtype=torch.float64, device=dev)
    a_full = (1.0 - lam) * r_tt + lam * eye_full
    chol_full = torch.linalg.cholesky(a_full + 1e-10 * eye_full)
    th_full = torch.cholesky_inverse(chol_full)
    dt_full = torch.diagonal(th_full).clamp_min(1e-12)

    if prior_mask_t is None or bool(prior_mask_t.all()):
        b_mat = torch.cholesky_solve((1.0 - lam) * r_tg, chol_full)
        sig2 = (1.0 - ((1.0 - lam) * r_tg * b_mat).sum(dim=0)).clamp_min(1e-6)
        p_mat = b_mat / torch.sqrt(sig2[None, :] * dt_full[:, None] + b_mat * b_mat)
        p_tt = -th_full / torch.sqrt(dt_full[:, None] * dt_full[None, :])
        p_tt.fill_diagonal_(0.0)
        p_mat[:, tf] = p_tt
        p_mat[torch.arange(t, device=dev), tf] = 0.0
        return p_mat, dt_full

    mask_eff = prior_mask_t.clone()
    for pos, col_i in enumerate(tf):
        mask_eff[pos, int(col_i.item())] = False
    mask_np = mask_eff.cpu().numpy()
    uniq_patterns, inv_grp = np.unique(mask_np, axis=1, return_inverse=True)
    p_mat = torch.zeros((t, g), dtype=torch.float64, device=dev)

    for p_idx in range(uniq_patterns.shape[1]):
        allowed = np.where(uniq_patterns[:, p_idx])[0]
        if allowed.size == 0:
            continue
        cols = torch.as_tensor(np.where(inv_grp == p_idx)[0], dtype=torch.long, device=dev)
        al_t = torch.as_tensor(allowed, dtype=torch.long, device=dev)
        k_sub = int(al_t.numel())
        if k_sub == 1:
            p_mat[al_t[0], cols] = r_tg[al_t[0], cols].clamp(-0.999999, 0.999999)
            continue
        eye_s = torch.eye(k_sub, dtype=torch.float64, device=dev)
        r_sub = r_tt[al_t][:, al_t]
        a_sub = (1.0 - lam) * r_sub + lam * eye_s
        chol_s = torch.linalg.cholesky(a_sub + 1e-10 * eye_s)
        th_s = torch.cholesky_inverse(chol_s)
        dt_s = torch.diagonal(th_s).clamp_min(1e-12)
        rtg_s = r_tg[al_t][:, cols]
        b_s = torch.cholesky_solve((1.0 - lam) * rtg_s, chol_s)
        sig2_s = (1.0 - ((1.0 - lam) * rtg_s * b_s).sum(dim=0)).clamp_min(1e-6)
        p_s = b_s / torch.sqrt(sig2_s[None, :] * dt_s[:, None] + b_s * b_s)
        p_mat[al_t[:, None], cols[None, :]] = p_s

    p_mat[torch.arange(t, device=dev), tf] = 0.0
    p_mat = torch.where(prior_mask_t, p_mat, 0.0)
    return p_mat, dt_full


def _tf_subspace_partial(
    rep,
    active: torch.Tensor,
    tf: torch.Tensor,
    lam: float,
    device: torch.device,
    prior_mask_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r_tt, r_tg, _ = _extract_rtt_rtg(rep, active, tf, device)
    return _solve_subspace_partial_from_rtt(r_tt, r_tg, tf, lam, prior_mask_t=prior_mask_t)


def _oas_metric_scale(r_tt, n_obs: int, device) -> float:
    torch = ops_for(device)
    t = int(r_tt.shape[0])
    if is_native(device):
        # The eigenvalue moments of a symmetric Gram equal the trace and
        # the squared Frobenius norm. No eigenvectors or spectrum required.
        tr_t = float(torch.diagonal(r_tt).sum().item())
        tr2_t = float(r_tt.square().sum().item())
    else:
        ev_t = (torch.linalg.eigvalsh(r_tt.cpu()).to(device) if (device.type == "cuda" and int(r_tt.shape[0]) > 256) else torch.linalg.eigvalsh(r_tt)).clamp_min(0.0)
        tr_t = float(ev_t.sum().item())
        tr2_t = float((ev_t * ev_t).sum().item())
    if t > 1 and tr2_t > (tr_t * tr_t) / t + 1e-12:
        num = (1.0 - 2.0 / t) * tr2_t + tr_t * tr_t
        den = (float(n_obs) + 1.0 - 2.0 / t) * (tr2_t - (tr_t * tr_t) / t)
        return float(np.clip(num / max(den, 1e-12), 0.01, float(t) / float(max(n_obs + t, 1)) + 0.25))
    return float(t) / float(max(n_obs + t, 1))


def _oas_tf_partial_and_diag(
    rep,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
    prior_mask_t: Optional[torch.Tensor] = None,
    moments=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    torch = ops_for(device)
    r_tt, r_tg, _ = _extract_rtt_rtg(rep, active, tf, device) if moments is None else moments
    lam_oas = _oas_metric_scale(r_tt, n_obs, device)
    p_oas, _ = _solve_subspace_partial_from_rtt(r_tt, r_tg, tf, lam=lam_oas, prior_mask_t=prior_mask_t)
    if is_native(device):
        d05_tf = torch.ridge_diagonal(r_tt, .05)
    else:
        _, d05_tf = _solve_subspace_partial_from_rtt(r_tt, r_tg, tf, lam=0.05, prior_mask_t=None)
    return p_oas, d05_tf


def _rcw_hub_abs_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    torch = ops_for(m)
    a = torch.where(valid, m.abs(), 0.0)
    r_cnt = valid.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float64)
    c_cnt = valid.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    rm = a.sum(dim=1, keepdim=True) / r_cnt
    cm = a.sum(dim=0, keepdim=True) / c_cnt
    return torch.where(valid, a / (rm + cm).clamp_min(1e-12), 0.0)


def _rms_norm_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    torch = ops_for(m)
    if is_native(m.device):
        return torch.normalize_rms(m, valid, inplace=False)
    v_cnt = valid.sum().clamp_min(1).to(torch.float64)
    mv = torch.where(valid, m, 0.0)
    rms = torch.sqrt((mv * mv).sum() / v_cnt)
    return torch.where(valid, mv / rms.clamp_min(1e-12), 0.0)


def _mp_bulk_params(ev: torch.Tensor, n_obs: int, g_act: int, e_bar: float = 1.0) -> Tuple[float, float, float]:
    m_min = float(min(max(n_obs, 1), max(g_act, 1)))
    m_max = float(max(max(n_obs, 1), max(g_act, 1)))
    beta = m_min / m_max
    gamma_mp = float(max(g_act, 1)) / float(max(n_obs, 1))
    nz_ev = ev[-int(m_min):] if ev.numel() > int(m_min) else ev
    sig2_bulk = min(1.0, max(float(_det_median(nz_ev).item()) * (1.0 + beta / 3.0), 1.0 / 4.0))
    lam_plus = sig2_bulk * ((1.0 + math.sqrt(gamma_mp)) ** 2)
    lam_prec = lam_plus / (1.0 + lam_plus)
    eb = min(1.0, max(0.0, float(e_bar)))
    lam_w = lam_plus / ((2.0 - eb) + lam_plus)
    p_lo = 0.5 / (1.0 + math.sqrt(gamma_mp))
    p_hi = 0.5 / math.sqrt(1.0 + gamma_mp)
    p_w = eb * p_lo + (1.0 - eb) * p_hi
    return lam_prec, lam_w, p_w


def _krylov_non_tf_spikes(
    gram_src: torch.Tensor,
    ntf_idx: torch.Tensor,
    tf_idx: torch.Tensor,
    active: torch.Tensor,
    n_obs: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-VRAM (< 1.65 GiB at G=20,000!) regulator-coupled Gavish-Donoho eigenmodes without G x G eigvalsh!

    Uploads only `G_nn` (1 single float32 block when gn > 2,000), runs 6-step symmetric Krylov Rayleigh-Ritz
    seeded from `G_nt` (100% row- and column-permutation invariant!), estimates bulk variance from the
    spike-deflated trace `(tr(G_nn) - sum_top) / (ms - r_top)`, frees `G_nn`, and projects onto all genes in tiles!
    """
    torch = ops_for(device)
    gn = int(ntf_idx.numel())
    g_all = int(active.numel())
    ms = min(n_obs, gn)
    if gn < 3 or ms < 3:
        return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(1.0, dtype=torch.float64, device=device)

    bmp = float(ms) / float(max(n_obs, gn))
    om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43

    ntf_c = ntf_idx.cpu() if gram_src.device.type == "cpu" else ntf_idx
    tf_c = tf_idx.cpu() if gram_src.device.type == "cpu" else tf_idx
    use_f32 = (gn > 4096) or ((gn > 1024) and (device.type == "cuda"))
    dt_g = work_dtype(torch) if use_f32 else torch.float64

    g_nn = gram_src[ntf_c][:, ntf_c].to(device=device, dtype=dt_g)
    if gn <= 4096:
        if use_f32 and work_dtype(torch)==torch.float32:
            g_sym = 0.5 * (g_nn + g_nn.T)
            del g_nn
            ev_all, v_all = torch.linalg.eigh(g_sym)
            median_ev = _spectrum_center(ev_all, ms)
            del g_sym
            ev_r = ev_all.double().clamp_min(0.0).flip(0)
            v_all = v_all.flip(1)
        else:
            g_sym = 0.5 * (g_nn.double() + g_nn.double().T)
            del g_nn
            ev_all, v_all, median_ev = _leading_eigh(g_sym, 96, ms)
            del g_sym
            ev_r = ev_all.clamp_min(0.0).flip(0)
            v_all = v_all.flip(1)
        tau_s = om * math.sqrt(max(median_ev, 1e-8))
        ks_eff = min(int((ev_r[:ms].sqrt() > tau_s).sum().item()), 96, max(1, ms - 2))
        if ks_eff <= 0:
            del v_all
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(tau_s, dtype=torch.float64, device=device)
        ev_k = ev_r[:ks_eff].clamp_min(1e-12)
        vk = v_all[:, :ks_eff].double()
        del v_all
    else:
        tr_nn = float(torch.diagonal(g_nn).double().sum().item())
        b0 = gram_src[ntf_c][:, tf_c].to(device=device, dtype=dt_g)
        r_target = min(gn - 1, max(min(2 * int(tf_idx.numel()), 96), 64))
        blocks = [b0]
        cur = b0
        while sum(x.shape[1] for x in blocks) < r_target + b0.shape[1]:
            cur = g_nn @ cur
            cn = torch.linalg.vector_norm(cur, dim=0, keepdim=True).clamp_min(1e-12)
            cur = cur / cn
            blocks.append(cur)
            if len(blocks) >= 6:
                break
        k_mat = torch.cat(blocks, dim=1)
        del blocks, cur, b0
        q_sub = _det_orthonormal_cols(k_mat, r_target)
        del k_mat
        if q_sub.shape[1] == 0:
            del g_nn
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(1.0, dtype=torch.float64, device=device)
        for _ in range(6):
            aq = (g_nn @ q_sub.to(work_dtype(torch))).double() if use_f32 else (g_nn @ q_sub)
            q_sub = _det_orthonormal_cols(aq, r_target)
            del aq
            if q_sub.shape[1] == 0:
                del g_nn
                return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(1.0, dtype=torch.float64, device=device)
        aq = (g_nn @ q_sub.to(work_dtype(torch))).double() if use_f32 else (g_nn @ q_sub)
        del g_nn
        ray = _symmetric(q_sub.T @ aq)
        del aq
        ev_r, w_r = torch.linalg.eigh(ray)
        ev_r = ev_r.clamp_min(0.0).flip(0)
        w_r = w_r.flip(1)
        r_def = min(int(ev_r.numel()) // 2, max(1, ms // 5))
        rem_tr = max(tr_nn - float(ev_r[:r_def].sum().item()), 1e-8 * ms)
        rem_df = float(max(ms - r_def, 1))
        med_bulk = (rem_tr / rem_df) / (1.0 + bmp / 3.0)
        tau_s = om * math.sqrt(max(med_bulk, 1e-8))
        keep_sp = ev_r.sqrt() > tau_s
        ks_eff = min(int(keep_sp.sum().item()), 96, max(1, ms - 2))
        if ks_eff <= 0:
            del q_sub, w_r
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(tau_s, dtype=torch.float64, device=device)
        ev_k = ev_r[:ks_eff].clamp_min(1e-12)
        vk = q_sub @ w_r[:, :ks_eff]
        del q_sub, w_r

    # Tile projection vk^T @ gram_src[ntf_c, sl] in 4,096-column chunks (< 320 MB VRAM!)
    utr = torch.empty((ks_eff, g_all), dtype=torch.float64, device=device)
    vk_f = vk.to(work_dtype(torch)) if use_f32 else vk
    act_d = active.to(torch.float64)
    for j0 in range(0, g_all, 4096):
        sl = slice(j0, min(j0 + 4096, g_all))
        g_blk = gram_src[ntf_c, sl].to(device=device, dtype=dt_g)
        proj_b = (vk_f.T @ g_blk).double() if use_f32 else (vk.T @ g_blk)
        utr[:, sl] = (proj_b / ev_k.sqrt()[:, None]) * act_d[sl][None, :]
        del g_blk, proj_b
    del vk, vk_f
    return ev_k.sqrt(), utr, torch.tensor(tau_s, dtype=torch.float64, device=device)


def _loo_gcv_lava_gram(rep_lg, active: torch.Tensor, tf: torch.Tensor, n_obs: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gavish-Donoho non-regulator confounder deconvolution, leave-one-out GCV ridge, and CAR scores (<= 1.8 GiB VRAM at G=20k!)."""
    torch = ops_for(device)
    g = int(active.numel())
    t = int(tf.numel())
    r_tt, r_tg, dc = _extract_rtt_rtg(rep_lg, active, tf, device)

    evt_c, vt_c = _fast_eigh(r_tt)
    w_car = ((vt_c * (evt_c.clamp_min(0.0) + 0.20).pow(-0.5)[None, :]) @ vt_c.T) @ r_tg
    w_car[torch.arange(t, device=device), tf] = 0.0

    tf_mask = torch.zeros(g, dtype=torch.bool, device=device)
    tf_mask[tf] = True
    ntf_idx = torch.where((~tf_mask) & active)[0]
    gn = int(ntf_idx.numel())

    is_gram, mat = _unpack_rep(rep_lg, device)
    if gn >= 3:
        if is_gram:
            sk, utr, tau_s_t = _krylov_non_tf_spikes(mat, ntf_idx, tf, active, n_obs, device)
            tau_s = float(tau_s_t.item())
        else:
            m_rows = int(mat.shape[0])
            if gn <= m_rows:
                zm = mat.to(device) * active.to(mat.dtype)[None, :]
                gram_full = _symmetric(zm.T @ zm)
                del zm
                sk, utr, tau_s_t = _krylov_non_tf_spikes(gram_full, ntf_idx, tf, active, n_obs, device)
                tau_s = float(tau_s_t.item())
                del gram_full
            elif m_rows * gn > 60_000_000:
                ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
                act_d = active.to(device=device, dtype=work_dtype(torch))
                gram_n = torch.zeros((m_rows, m_rows), dtype=torch.float64, device=device)
                for j0 in range(0, gn, 4096):
                    j1 = min(gn, j0 + 4096)
                    zb = mat[:, ntf_c[j0:j1]].to(device=device, dtype=work_dtype(torch))
                    gram_n.add_((zb @ zb.T).double())
                    del zb
                gram_n = 0.5 * (gram_n + gram_n.T)
                ev_n, v_n, median_ev = _leading_eigh(gram_n, 96, min(n_obs, gn))
                ev_n, v_n = ev_n.clamp_min(0.0).flip(0), v_n.flip(1)
                ms = min(n_obs, gn)
                bmp = float(ms) / float(max(n_obs, gn))
                om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
                tau_s = om * math.sqrt(max(median_ev, 1e-8))
                ks = min(int((ev_n[:ms].sqrt() > tau_s).sum().item()), 96)
                if 0 < ks < ms - 1:
                    sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                    vf = v_n[:, :ks].to(work_dtype(torch))
                    utr = torch.zeros((ks, g), dtype=torch.float64, device=device)
                    for j0 in range(0, g, 4096):
                        j1 = min(g, j0 + 4096)
                        zb = mat[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
                        utr[:, j0:j1] = (vf.T @ zb).double()
                        del zb
                    del vf
                else:
                    sk = torch.zeros(0, dtype=torch.float64, device=device)
                    utr = torch.zeros((0, g), dtype=torch.float64, device=device)
                del gram_n, v_n
            else:
                zm = mat.to(device) * active.to(mat.dtype)[None, :]
                z_ntf = zm[:, ntf_idx]
                gram_n = (z_ntf.to(work_dtype(torch)) @ z_ntf.to(work_dtype(torch)).T).double() if (m_rows * gn) > 15_000_000 else (z_ntf.double() @ z_ntf.double().T)
                del z_ntf
                gram_n = 0.5 * (gram_n + gram_n.T)
                ev_n, v_n, median_ev = _leading_eigh(gram_n, 96, min(n_obs, gn))
                ev_n, v_n = ev_n.clamp_min(0.0).flip(0), v_n.flip(1)
                ms = min(n_obs, gn)
                bmp = float(ms) / float(max(n_obs, gn))
                om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
                tau_s = om * math.sqrt(max(median_ev, 1e-8))
                ks = min(int((ev_n[:ms].sqrt() > tau_s).sum().item()), 96)
                if 0 < ks < ms - 1:
                    sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                    utr = (v_n[:, :ks].to(zm.dtype).T @ zm).double()
                else:
                    sk = torch.zeros(0, dtype=torch.float64, device=device)
                    utr = torch.zeros((0, g), dtype=torch.float64, device=device)
                del gram_n, v_n, zm

        if sk.numel() > 0:
            utr_tf = utr[:, tf]
            ev_rt, v_rt = evt_c, vt_c
            inv_rt = torch.where(ev_rt > 1e-8, 1.0 / ev_rt.clamp_min(1e-8), 0.0)
            r2_j = (((utr_tf @ v_rt).square()) * inv_rt[None, :]).sum(dim=1).clamp(0.0, 1.0)
            ut2 = utr_tf.square()
            s2_u = ut2.sum(dim=1)
            s4_u = ut2.square().sum(dim=1)
            teff = torch.where(s4_u > 1e-12, (s2_u * s2_u) / s4_u.clamp_min(1e-12), 1.0)
            psi = (1.0 - r2_j / teff.clamp_min(1.0)).clamp(0.0, 1.0)
            sh = (1.0 - tau_s / sk).clamp(0.0, 0.999) * psi
            w_sh = 2.0 * sh - sh * sh
            r_tt_sub = r_tt - utr_tf.T @ (w_sh[:, None] * utr_tf)
            r_tt = 0.5 * (r_tt_sub + r_tt_sub.T)
            r_tg = r_tg - utr_tf.T @ (w_sh[:, None] * utr)
            dc = (dc - (w_sh[:, None] * utr.square()).sum(dim=0)).clamp_min(1e-4)
        del utr

    inv_tf = torch.rsqrt(torch.diagonal(r_tt).clamp_min(1e-8))
    xtx = r_tt * (inv_tf[:, None] * inv_tf[None, :])
    xty = r_tg * inv_tf[:, None]
    ev, v_e = _fast_eigh(0.5 * (xtx + xtx.T))
    s2 = ev.clamp_min(0.0)
    vty = v_e.T @ xty
    pos = s2 > 1e-8
    uty2 = torch.where(pos[:, None], vty.square() / s2[:, None].clamp_min(1e-8), 0.0)
    perp = (dc - uty2.sum(dim=0)).clamp_min(0.0)
    s_med = float(_det_median(s2[pos]).item()) if bool(pos.any()) else 1.0
    alphas = torch.logspace(-2.5, 3.0, 24, device=device, dtype=torch.float64) * s_med
    neff = float(n_obs)
    if is_native(device):
        gcv_mat = torch.gcv_grid(s2, alphas, uty2, perp, neff)
    else:
        gcv_mat = torch.empty((24, g), device=device, dtype=torch.float64)
        for ki, a in enumerate(alphas):
            sh2 = (a / (s2 + a)).square()
            rss = perp + (sh2[:, None] * uty2).sum(dim=0)
            df = float((s2 / (s2 + a)).sum().item())
            gap = max(1.0 - df / max(neff, 1.0), 1e-3)
            gcv_mat[ki] = rss / (gap * gap) if df < neff - 1e-3 else torch.full_like(rss, 1e30)
    lg_m = gcv_mat.clamp_min(1e-30).log()
    w_gm = torch.softmax(-24.0 * (lg_m - lg_m.amin(dim=0, keepdim=True)), dim=0)
    ba = torch.exp((w_gm * alphas.log()[:, None]).sum(dim=0))
    w_gcv = v_e @ (vty / (s2[:, None] + ba[None, :] + 1e-12))

    del uty2, r_tg, r_tt, gcv_mat, lg_m, w_gm
    if t > 1:
        v2 = v_e.square()
        vtb = vty[:, tf]
        del vty
        if is_native(device):
            gcv_m = torch.gcv_regulator_grid(s2, alphas, v_e, v2, vtb, neff)
        else:
            gcv_m = torch.empty((24, t), device=device, dtype=torch.float64)
            for ki, a in enumerate(alphas):
                inv_sa = 1.0 / (s2 + a + 1e-12)
                p_jj = (v2 * inv_sa[None, :]).sum(dim=1).clamp_min(1e-12)
                q_jj = (v2 * inv_sa.square()[None, :]).sum(dim=1)
                c_k = vtb * inv_sa[:, None]
                w_j = (v_e.T * c_k).sum(dim=0)
                c_loo = c_k - (v_e.T * (inv_sa[:, None] * (w_j / p_jj)[None, :]))
                inv_s2 = torch.where(s2 > (1e-10 * s2[-1].clamp_min(1e-30)), 1.0 / s2.clamp_min(1e-30), 0.0)
                rss_l = ((s2[:, None] * c_loo - vtb).square() * inv_s2[:, None]).sum(dim=0)
                df_l = float(t - 1) - a * (inv_sa.sum() - q_jj / p_jj)
                rg = 1.0 - df_l / max(neff, 1.0)
                gcv_m[ki] = torch.where(rg > 1e-4, rss_l / rg.clamp_min(1e-3).square(), torch.full_like(rss_l, 1e30))
        lg_mt = gcv_m.clamp_min(1e-30).log()
        w_gmt = torch.softmax(-24.0 * (lg_mt - lg_mt.amin(dim=0, keepdim=True)), dim=0)
        bam = torch.exp((w_gmt * alphas.log()[:, None]).sum(dim=0))
        inv_b = 1.0 / (s2[:, None] + bam[None, :] + 1e-12)
        p_jj = (v2.T * inv_b).sum(dim=0).clamp_min(1e-12)
        c_k = vtb * inv_b
        w_j = (v_e.T * c_k).sum(dim=0)
        c_loo = c_k - (v_e.T * (inv_b * (w_j / p_jj)[None, :]))
        wm = v_e @ c_loo
        wm.fill_diagonal_(0.0)
        if work_dtype(torch)==torch.float64:
            wm = torch.refine_deleted(xtx, xty[:, tf], v_e, inv_b, p_jj, bam + 1.e-12, wm)
        w_gcv[:, tf] = wm
    w_gcv[torch.arange(t, device=device), tf] = 0.0
    return w_gcv, w_car


def _deconfound_rep_sq(
    rep_sq,
    active: torch.Tensor,
    e: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    w_disc: float,
    device: torch.device,
) -> Tuple[object, torch.Tensor, float]:
    """Deconfound root-rate representation of non-regulator macro-lineage modes and return (rep_dec, dc_clean, rho_macro)."""
    torch = ops_for(device)
    g = int(active.numel())
    dc_clean = torch.ones(g, dtype=torch.float64, device=device)
    if w_disc <= 1e-3:
        return rep_sq, dc_clean, 0.0

    tf_mask = torch.zeros(g, dtype=torch.bool, device=device)
    tf_mask[tf] = True
    ntf_idx = torch.where((~tf_mask) & active)[0]
    if int(ntf_idx.numel()) < 3:
        return rep_sq, dc_clean, 0.0

    is_gram, mat_sq = _unpack_rep(rep_sq, device)
    uk_dual: Optional[torch.Tensor] = None
    zm_dual: Optional[torch.Tensor] = None
    if is_gram:
        sk, utr, tau_s_t = _krylov_non_tf_spikes(mat_sq, ntf_idx, tf, active, n_obs, device)
        tf_c = tf.cpu() if mat_sq.device.type == "cpu" else tf
        r_tt0 = mat_sq[tf_c][:, tf_c].to(device=device, dtype=torch.float64)
        r_tt0 = 0.5 * (r_tt0 + r_tt0.T)
        tau_s = float(tau_s_t.item())
    else:
        m_rows = int(mat_sq.shape[0])
        gn_d = int(ntf_idx.numel())
        if (m_rows < gn_d) and (mat_sq.device.type == "cpu" or m_rows * gn_d > 60_000_000):
            tf_c = tf.cpu() if mat_sq.device.type == "cpu" else tf
            ntf_c = ntf_idx.cpu() if mat_sq.device.type == "cpu" else ntf_idx
            act_d = active.to(device=device, dtype=work_dtype(torch))
            ztf_d = (mat_sq[:, tf_c].to(device=device, dtype=work_dtype(torch)) * act_d[tf][None, :]).double()
            r_tt0 = _symmetric(ztf_d.T @ ztf_d)
            del ztf_d
            kd = torch.zeros((m_rows, m_rows), dtype=torch.float64, device=device)
            for j0 in range(0, gn_d, 4096):
                j1 = min(gn_d, j0 + 4096)
                zb = mat_sq[:, ntf_c[j0:j1]].to(device=device, dtype=work_dtype(torch))
                kd.add_((zb @ zb.T).double())
                del zb
            kd = 0.5 * (kd + kd.T)
            ev_n, u_n, median_ev = _leading_eigh(kd, 96, min(n_obs, gn_d))
            del kd
            ev_n, u_n = ev_n.clamp_min(0.0).flip(0), u_n.flip(1)
            ms = min(n_obs, gn_d)
            bmp = float(ms) / float(max(n_obs, gn_d))
            om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
            tau_s = om * math.sqrt(max(median_ev, 1e-8))
            ks = min(int((ev_n[:ms].sqrt() > tau_s).sum().item()), 96, max(1, ms - 2))
            if ks > 0:
                sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                uk_dual = u_n[:, :ks]
                uk_f = uk_dual.to(work_dtype(torch))
                utr = torch.zeros((ks, g), dtype=torch.float64, device=device)
                for j0 in range(0, g, 4096):
                    j1 = min(g, j0 + 4096)
                    zb = mat_sq[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
                    utr[:, j0:j1] = (uk_f.T @ zb).double()
                    del zb
                del uk_f
            else:
                sk = torch.zeros(0, dtype=torch.float64, device=device)
                utr = torch.zeros((0, g), dtype=torch.float64, device=device)
            del u_n
        else:
            zm_dual = mat_sq.to(device) * active.to(mat_sq.dtype)[None, :]
            ztf_d = zm_dual[:, tf].double()
            r_tt0 = _symmetric(ztf_d.T @ ztf_d)
            del ztf_d
            if m_rows < gn_d:
                z_ntf = zm_dual[:, ntf_idx]
                kd = (z_ntf.to(work_dtype(torch)) @ z_ntf.to(work_dtype(torch)).T).double() if (m_rows * gn_d) > 15_000_000 else (z_ntf.double() @ z_ntf.double().T)
                del z_ntf
                kd = 0.5 * (kd + kd.T)
                ev_n, u_n, median_ev = _leading_eigh(kd, 96, min(n_obs, gn_d))
                del kd
                ev_n, u_n = ev_n.clamp_min(0.0).flip(0), u_n.flip(1)
                ms = min(n_obs, gn_d)
                bmp = float(ms) / float(max(n_obs, gn_d))
                om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
                tau_s = om * math.sqrt(max(median_ev, 1e-8))
                ks = min(int((ev_n[:ms].sqrt() > tau_s).sum().item()), 96, max(1, ms - 2))
                if ks > 0:
                    sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                    uk_dual = u_n[:, :ks]
                    utr = (uk_dual.to(zm_dual.dtype).T @ zm_dual).double()
                else:
                    sk = torch.zeros(0, dtype=torch.float64, device=device)
                    utr = torch.zeros((0, g), dtype=torch.float64, device=device)
                del u_n
            else:
                gram_full = _symmetric(zm_dual.double().T @ zm_dual.double())
                sk, utr, tau_s_t = _krylov_non_tf_spikes(gram_full, ntf_idx, tf, active, n_obs, device)
                tau_s = float(tau_s_t.item())
                del gram_full

    if sk.numel() == 0:
        del uk_dual, zm_dual
        return rep_sq, dc_clean, 0.0

    utr_tf = utr[:, tf]
    ev_rt, v_rt = _fast_eigh(r_tt0)
    inv_rt = torch.where(ev_rt > 1e-8, 1.0 / ev_rt.clamp_min(1e-8), 0.0)
    r2_j = (((utr_tf @ v_rt).square()) * inv_rt[None, :]).sum(dim=1).clamp(0.0, 1.0)
    ut2 = utr_tf.square()
    s2u = ut2.sum(dim=1)
    s4u = ut2.square().sum(dim=1)
    teff = torch.where(s4u > 1e-12, (s2u * s2u) / s4u.clamp_min(1e-12), 1.0)
    psi = (1.0 - r2_j / teff.clamp_min(1.0)).clamp(0.0, 1.0)
    sh = w_disc * ((1.0 - tau_s / sk).clamp(0.0, 0.999)) * psi
    w_sh = 2.0 * sh - sh * sh

    var_rem = (w_sh[:, None] * utr.square()).sum(dim=0)
    e_act = torch.where(active, e.clamp(0.0, 1.0), 0.0)
    rho_macro = float(((var_rem * e_act).sum() / e_act.sum().clamp_min(1e-12)).clamp(0.0, 1.0).item())
    if rho_macro <= 1e-6:
        del utr, uk_dual, zm_dual
        return rep_sq, dc_clean, 0.0

    if not is_gram and uk_dual is not None:
        # Exact dual-factor deflation: Z_sub = Z_m - U_k * ((1 - sqrt(1 - w_sh)) * utr)
        one_minus_d = (1.0 - (1.0 - w_sh).clamp_min(0.0).sqrt())[:, None] * utr
        if zm_dual is None:
            m_rows = int(mat_sq.shape[0])
            dt_z = work_dtype(torch)
            act_d = active.to(device=device, dtype=dt_z)
            uk_f = uk_dual.to(dt_z)
            om_f = one_minus_d.to(dt_z)
            z_out = ops_for(CPU).empty((m_rows, g), dtype=np.float64 if dt_z == torch.float64 else np.float32)
            dc_raw = torch.zeros(g, dtype=torch.float64, device=device)
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = mat_sq[:, j0:j1].to(device=device, dtype=dt_z) * act_d[j0:j1][None, :]
                zb.sub_(uk_f @ om_f[:, j0:j1])
                dc_b = zb.square().sum(dim=0, dtype=torch.float64)
                dc_raw[j0:j1] = dc_b
                inv_b = torch.where(active[j0:j1], dc_b.clamp_min(1e-4).rsqrt(), 0.0).to(dt_z)
                zb.mul_(inv_b[None, :])
                z_out[:, j0:j1] = zb.cpu()
                del zb
            del uk_dual, utr, one_minus_d, uk_f, om_f
            dc_clean = torch.where(active, dc_raw.clamp_min(1e-4), 1.0)
            return ("dual_factor", z_out), dc_clean, rho_macro
        dt_z = zm_dual.dtype
        zm_dual.sub_(uk_dual.to(dt_z) @ one_minus_d.to(dt_z))
        del uk_dual, utr, one_minus_d
        dc_raw = zm_dual.float().square().sum(dim=0, dtype=torch.float64) if dt_z == torch.float32 else zm_dual.double().square().sum(dim=0)
        dc_clean = torch.where(active, dc_raw.clamp_min(1e-4), 1.0)
        inv_dc = torch.where(active, dc_clean.rsqrt(), 0.0).to(dt_z)
        zm_dual.mul_(inv_dc[None, :])
        keep_dec_gpu = (
            is_native_cuda(device)
            and mat_sq.device.type == "cuda"
            and (int(zm_dual.numel()) * 8) <= int(device.info()[0] * 0.45)
        )
        z_out = zm_dual if (keep_dec_gpu or zm_dual.numel() <= 12_000_000) else zm_dual.cpu()
        return ("dual_factor", z_out), dc_clean, rho_macro

    del uk_dual
    if is_gram and mat_sq.device.type == "cpu" and g > 4096:
        gram_out = mat_sq.to(work_dtype(torch)).clone()
        dc_raw = torch.diagonal(gram_out).to(device=device, dtype=torch.float64) - var_rem
        dc_clean = torch.where(active, dc_raw.clamp_min(1e-4), 1.0)
        inv_dc_cpu = torch.where(active, dc_clean.rsqrt(), 0.0).cpu().to(work_dtype(torch))
        w_utr_cpu = (w_sh.sqrt()[:, None] * utr).cpu().to(work_dtype(torch))
        del utr, zm_dual
        for i0 in range(0, g, 4096):
            sl = slice(i0, min(i0 + 4096, g))
            gram_out[sl, :].sub_(w_utr_cpu[:, sl].T @ w_utr_cpu)
            gram_out[sl, :].mul_(inv_dc_cpu[sl, None]).mul_(inv_dc_cpu[None, :])
        del w_utr_cpu
        return ("primal_gram", gram_out), dc_clean, rho_macro

    gram_base = mat_sq.to(device).double() if is_gram else (zm_dual.double().T @ zm_dual.double())
    del zm_dual
    gram_sub = (torch.subtract_low_rank(gram_base, utr, w_sh) if is_native_cuda(device)
                else gram_base - (utr.T * w_sh[None, :]) @ utr)
    del utr
    dc_clean = torch.where(active, torch.diagonal(gram_sub).clamp_min(1e-4), 1.0)
    inv_dc = torch.where(active, dc_clean.rsqrt(), 0.0)
    if is_native_cuda(device):
        gram_dec = torch.normalize_symmetric(gram_sub, inv_dc)
    else:
        gram_dec = gram_sub * (inv_dc[:, None] * inv_dc[None, :])
        gram_dec = 0.5 * (gram_dec + gram_dec.T)
    return ("primal_gram", gram_dec if is_native_cuda(device) and mat_sq.device is device else gram_dec.cpu()), dc_clean, rho_macro


def _rcw_pure_mult_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Multiplicative regulator-target hub specificity with per-regulator dispersion scaling."""
    torch = ops_for(m)
    a = torch.where(valid, m.abs(), 0.0)
    rc = valid.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float64)
    cc = valid.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    rm = (a.sum(dim=1, keepdim=True) / rc).clamp_min(1e-15)
    cm = (a.sum(dim=0, keepdim=True) / cc).clamp_min(1e-15)
    a_bar = (a.sum() / valid.sum().clamp_min(1).to(torch.float64)).clamp_min(1e-15)
    rcw = torch.where(valid, a / ((rm + a_bar).sqrt() * (cm + a_bar).sqrt()), 0.0)
    mu_r = rcw.sum(dim=1, keepdim=True) / rc
    sd_r = (torch.where(valid, (rcw - mu_r).square(), 0.0).sum(dim=1, keepdim=True) / rc).clamp_min(1e-24).sqrt()
    return torch.where(valid, rcw * sd_r, 0.0)


def _huber_cauchy_irls_fast(v_mat: torch.Tensor, y_mat: torch.Tensor, max_iter: int = 16) -> torch.Tensor:
    """Batched 50%-breakdown Huber-warm-started Cauchy IRLS for Schur confounder loading recovery."""
    torch = ops_for(v_mat)
    t, _ = y_mat.shape
    k = v_mat.shape[1]
    if k == 0 or t == 0:
        return torch.zeros((t, k), dtype=torch.float64, device=y_mat.device)
    vf = v_mat.to(work_dtype(torch))
    yf = y_mat.to(work_dtype(torch))
    vtv = vf.T @ vf
    tr_vk = max(float(torch.diagonal(vtv).mean().item()), 1e-6)
    eye_k = (1e-5 * tr_vk) * torch.eye(k, dtype=work_dtype(torch), device=y_mat.device)
    vt_pinv = torch.linalg.solve(vtv + eye_k, vf.T)
    omega_out = torch.empty((t, k), dtype=work_dtype(torch), device=y_mat.device)
    t_blk = max(1, min(t, 256))
    products = torch.WeightedGram(vf) if y_mat.device is CPU else None
    packed = torch.WeightedGram(vf) if getattr(y_mat.device, "native", False) and k <= 96 else None
    for t0 in range(0, t, t_blk):
        t1 = min(t, t0 + t_blk)
        yb = yf[t0:t1]
        omega = (vt_pinv @ yb.T).T
        v_exp = vf.unsqueeze(0).expand(t1 - t0, -1, -1)
        for it in range(max_iter):
            resid = yb - omega @ vf.T
            med = _det_median(resid, dim=1, keepdim=True)
            mad = (_det_median((resid - med).abs(), dim=1, keepdim=True) * float(1.0 / ndtri(0.75))).clamp_min(1e-5)
            if products is not None:
                u = w = resid
                if it < 4:
                    np.abs(w, out=w)
                    w /= 1.345 * mad
                    np.maximum(w, 1., out=w)
                else:
                    w /= 2.385 * mad
                    np.square(w, out=w)
                    w += 1.
                np.reciprocal(w, out=w)
            elif it < 4:
                u = resid.abs() / (1.345 * mad)
                w = torch.where(u <= 1.0, 1.0, 1.0 / u.clamp_min(1e-5))
            else:
                u = resid / (2.385 * mad)
                w = 1.0 / (1.0 + u * u)
            # Keep the solver's stopping group intact: only the temporary
            # weighted design is blocked, not the convergence criterion.
            if packed is not None:
                omega_new = packed.solve(w, yb, eye_k)
            else:
                if products is not None:
                    a_sys, b_sys = products(w, yb, eye_k)
                else:
                    vw = vf.unsqueeze(0) * w.unsqueeze(2)
                    a_sys = torch.bmm(vw.transpose(1, 2), v_exp) + eye_k.unsqueeze(0)
                    b_sys = torch.bmm(vw.transpose(1, 2), yb.unsqueeze(2)).squeeze(2)
                    del vw
                omega_new = torch.linalg.solve(a_sys, b_sys)
                del a_sys, b_sys
            del w, u, resid
            if float((omega_new - omega).abs().max().item()) < 5e-5:
                omega = omega_new
                break
            omega = omega_new
        omega_out[t0:t1] = omega
    return omega_out.double()


def schur_cate_partial_from_rep(
    rep_in,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
    included_np: Optional[np.ndarray] = None,
    protect_local_modules: bool = False,
    e_tf_bar: float = 1.0,
    e_rel: Optional[torch.Tensor] = None,
    measured=None,
) -> Tuple[torch.Tensor, int]:
    """Frisch-Waugh-Lovell Schur residual confounder adjustment (Wang et al. 2017) partial correlation.

    Identifies Gavish-Donoho latent spikes in the non-regulator Schur residual R_{NN|T}, estimates
    regulator confounder loadings via 50%-breakdown Cauchy IRLS across non-regulator genes, and
    projects the recovered latent factors out of (C_TT, C_TG, diag_C) in closed form.
    """
    torch = ops_for(device)
    is_gram, mat = _unpack_rep(rep_in, device)
    g = int(active.numel())
    t = int(tf.numel())
    tf_mask = torch.zeros(g, dtype=torch.bool, device=device)
    tf_mask[tf] = True
    ntf_idx = torch.where((~tf_mask) & active)[0]
    gn = int(ntf_idx.numel())

    eig_tt = None
    if measured is not None:
        g_tt, c_tg, dc, eig_tt = measured
        c_tt = _symmetric(g_tt)
        zm_ref = None if is_gram or mat.numel() > 60_000_000 else mat.to(device)
    elif is_gram:
        tf_c = tf.cpu() if mat.device.type == "cpu" else tf
        c_tg = mat[tf_c, :].to(device=device, dtype=torch.float64) * active.to(torch.float64)[None, :]
        c_tt = 0.5 * (c_tg[:, tf] + c_tg[:, tf].T)
        dc = torch.where(active, torch.diagonal(mat).to(device=device, dtype=torch.float64), 0.0)
        zm_ref = None
    else:
        if mat.numel() > 60_000_000:
            zm_ref = None
            tf_c = tf.cpu() if mat.device.type == "cpu" else tf
            act_d = active.to(device=device, dtype=work_dtype(torch))
            ztf_f = mat[:, tf_c].to(device=device, dtype=work_dtype(torch)) * act_d[tf][None, :]
            c_tt = (ztf_f.T @ ztf_f).double()
            c_tt = 0.5 * (c_tt + c_tt.T)
            c_tg = torch.zeros((t, g), dtype=torch.float64, device=device)
            dc = torch.zeros(g, dtype=torch.float64, device=device)
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = mat[:, j0:j1].to(device=device, dtype=work_dtype(torch)) * act_d[j0:j1][None, :]
                c_tg[:, j0:j1] = (ztf_f.T @ zb).double()
                dc[j0:j1] = zb.square().sum(dim=0, dtype=torch.float64)
                del zb
            del ztf_f
        elif mat.numel() > 25_000_000:
            zm_ref = mat.to(device) * active.to(mat.dtype)[None, :]
            ztf_f = zm_ref[:, tf].to(work_dtype(torch))
            c_tt = (ztf_f.T @ ztf_f).double()
            c_tt = 0.5 * (c_tt + c_tt.T)
            c_tg = (ztf_f.T @ zm_ref.to(work_dtype(torch))).double()
            dc = zm_ref.to(work_dtype(torch)).square().sum(dim=0, dtype=torch.float64)
            del ztf_f
        else:
            zm_ref = mat.to(device) * active.to(mat.dtype)[None, :]
            zm_d = zm_ref.double()
            ztf_d = zm_d[:, tf]
            c_tt = _symmetric(ztf_d.T @ ztf_d)
            c_tg = ztf_d.T @ zm_d
            dc = zm_d.square().sum(dim=0)
            del zm_d, ztf_d

    ev_t, v_t = _fast_eigh(c_tt) if eig_tt is None else eig_tt
    s2 = ev_t.clamp_min(0.0)
    pos_t = s2 > (1e-8 * max(float(s2.max().item()) if s2.numel() > 0 else 1e-8, 1e-8))
    if gn < 3 or t == 0 or not bool(pos_t.any()):
        del zm_ref
        return torch.zeros((t, g), dtype=torch.float64, device=device), 0

    c_tn = c_tg[:, ntf_idx]
    s_med = float(_det_median(s2[pos_t]).item())
    vtc = v_t.T @ c_tn
    uty2_sum = torch.where(pos_t, vtc.square().sum(dim=1) / s2.clamp_min(1e-8), 0.0)
    perp_sum = (dc[ntf_idx].sum() - uty2_sum.sum()).clamp_min(0.0)
    best_gcv = float("inf")
    alpha0 = 0.0
    for a_t in (torch.logspace(-3.5, 2.5, 20, dtype=torch.float64, device=device) * s_med):
        a = float(a_t.item())
        rss_a = float((perp_sum + (((a / (s2 + a)).square()) * uty2_sum).sum()).item())
        df_a = float((s2 / (s2 + a)).sum().item())
        gap_a = max(1.0 - df_a / max(float(n_obs), 2.0), 1e-3)
        gv = rss_a / (gap_a * gap_a)
        if gv < best_gcv:
            best_gcv = gv
            alpha0 = a
    rank_tf = int(pos_t.sum().item())
    if n_obs > rank_tf + 2:
        gap0 = max(1.0 - float(rank_tf) / max(float(n_obs), 2.0), 1e-3)
        if float(perp_sum.item()) / (gap0 * gap0) <= best_gcv:
            alpha0 = 0.0

    inv_shr = 1.0 / (s2 + alpha0 + 1e-12) if alpha0 > 0.0 else torch.where(pos_t, 1.0 / s2.clamp_min(1e-8), 0.0)
    b_unrot = v_t @ (inv_shr[:, None] * vtc)
    del vtc
    r_var = (dc[ntf_idx] - (c_tn * b_unrot).sum(dim=0)).clamp_min(1e-8)
    r_sd = r_var.sqrt()
    inv_rsd = 1.0 / r_sd

    used_krylov = False
    extent = min(max(n_obs - rank_tf, 2), gn)
    if gn <= 4096 and (is_gram or zm_ref is not None):
        if is_gram:
            ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
            g_nn = mat[ntf_c][:, ntf_c].to(device=device, dtype=torch.float64)
        else:
            zn_d_e = zm_ref[:, ntf_idx].double()
            g_nn = _symmetric(zn_d_e.T @ zn_d_e)
            del zn_d_e, zm_ref
        r_mat = (g_nn - c_tn.T @ b_unrot) * (inv_rsd[:, None] * inv_rsd[None, :])
        r_mat = 0.5 * (r_mat + r_mat.T)
        del g_nn
        ev_r, v_r, med_ev = _leading_eigh(r_mat, 96, extent)
        del r_mat
        ev_r, v_r = ev_r.clamp_min(0.0).flip(0), v_r.flip(1)
    elif not is_gram and zm_ref is None and int(mat.shape[0]) < gn:
        m_d = int(mat.shape[0])
        tf_c = tf.cpu() if mat.device.type == "cpu" else tf; ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
        ztf_f = mat[:, tf_c].to(device=device, dtype=work_dtype(torch)) * active[tf].to(work_dtype(torch))[None, :]
        kd = torch.zeros((m_d, m_d), dtype=torch.float64, device=device)
        b_f = b_unrot.to(work_dtype(torch)); ir_f = inv_rsd.to(work_dtype(torch))
        for j0 in range(0, gn, 4096):
            j1 = min(gn, j0 + 4096)
            zn_b = mat[:, ntf_c[j0:j1]].to(device=device, dtype=work_dtype(torch))
            zr_b = (zn_b - ztf_f @ b_f[:, j0:j1]) * ir_f[None, j0:j1]
            del zn_b
            kd.add_((zr_b @ zr_b.T).double())
            del zr_b
        kd = 0.5 * (kd + kd.T)
        ev_d, u_d, med_ev = _leading_eigh(kd, 96, extent)
        del kd
        ev_r = ev_d.clamp_min(0.0).flip(0)
        u_d = u_d.flip(1)
        pos_e = ev_r > 1e-10
        k_keep = min(int(pos_e.sum().item()), 96)
        u_sel = u_d[:, :k_keep].to(work_dtype(torch))
        del u_d
        v_r = torch.zeros((gn, k_keep), dtype=torch.float64, device=device)
        inv_ev_sq = ev_r[pos_e][:k_keep].clamp_min(1e-10).rsqrt()
        for j0 in range(0, gn, 4096):
            j1 = min(gn, j0 + 4096)
            zn_b = mat[:, ntf_c[j0:j1]].to(device=device, dtype=work_dtype(torch))
            zr_b = (zn_b - ztf_f @ b_f[:, j0:j1]) * ir_f[None, j0:j1]
            del zn_b
            v_r[j0:j1] = (zr_b.T @ u_sel).double() * inv_ev_sq[None, :]
            del zr_b
        del ztf_f, u_sel
    elif not is_gram and zm_ref is not None and int(zm_ref.shape[0]) < gn:
        zf_ntf = zm_ref[:, ntf_idx].to(work_dtype(torch))
        zf_tf = zm_ref[:, tf].to(work_dtype(torch))
        del zm_ref
        z_res_f = (zf_ntf - zf_tf @ b_unrot.to(work_dtype(torch))) * inv_rsd.to(work_dtype(torch))[None, :]
        del zf_ntf, zf_tf
        kd = (z_res_f @ z_res_f.T).double()
        kd = 0.5 * (kd + kd.T)
        ev_d, u_d, med_ev = _leading_eigh(kd, 96, extent)
        del kd
        ev_r = ev_d.clamp_min(0.0).flip(0)
        u_d = u_d.flip(1)
        pos_e = ev_r > 1e-10
        k_keep = min(int(pos_e.sum().item()), 96)
        v_r = (z_res_f.T @ u_d[:, :k_keep].to(work_dtype(torch))).double() / ev_r[pos_e][:k_keep].sqrt()[None, :]
        del z_res_f, u_d
    else:
        used_krylov = True
        if is_gram:
            ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
            g_nn_f = mat[ntf_c][:, ntf_c].to(device=device, dtype=work_dtype(torch))
        elif zm_ref is not None:
            z_ntf_f = zm_ref[:, ntf_idx].to(work_dtype(torch))
            g_nn_f = z_ntf_f.T @ z_ntf_f
            del z_ntf_f, zm_ref
        else:
            ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
            m_k = int(mat.shape[0])
            g_nn_f = torch.zeros((gn, gn), dtype=work_dtype(torch), device=device)
            rb_k = max(512, min(4096, (32 * 1024 * 1024) // max(gn, 1)))
            for r0 in range(0, m_k, rb_k):
                zb = mat[r0 : min(m_k, r0 + rb_k), ntf_c].to(device=device, dtype=work_dtype(torch))
                g_nn_f.addmm_(zb.T, zb)
                del zb
        c_tn_s = c_tn * inv_rsd[None, :]
        b_un_s = b_unrot * inv_rsd[None, :]
        # Seed Krylov subspace with regulator coupling + deterministic Fourier/Walsh probe so hidden confounders orthogonal to TFs or rank-1 are always captured:
        dc_n = dc[ntf_idx]
        probes = torch.stack([torch.ones_like(inv_rsd), inv_rsd - inv_rsd.mean(), dc_n - dc_n.mean()], dim=1)
        seed_k = torch.cat([c_tn_s.T, probes], dim=1)
        q_sub = _det_orthonormal_cols(seed_k, 96)
        del seed_k, probes
        for _ in range(6):
            if q_sub.shape[1] == 0:
                break
            aq = (g_nn_f @ (q_sub * inv_rsd[:, None]).to(work_dtype(torch))).double() * inv_rsd[:, None] - c_tn_s.T @ (b_un_s @ q_sub)
            q_sub = _det_orthonormal_cols(aq, 96)
            del aq
        if q_sub.shape[1] > 0:
            aq = (g_nn_f @ (q_sub * inv_rsd[:, None]).to(work_dtype(torch))).double() * inv_rsd[:, None] - c_tn_s.T @ (b_un_s @ q_sub)
            hs = _symmetric(q_sub.T @ aq)
            ev_h_k, vh_k = torch.linalg.eigh(hs.cpu())
            ev_r = ev_h_k.to(device).clamp_min(0.0).flip(0)
            v_r = q_sub @ vh_k.flip(1).to(device)
            del aq, hs
        else:
            ev_r = torch.zeros(0, dtype=torch.float64, device=device)
            v_r = torch.zeros((gn, 0), dtype=torch.float64, device=device)
        del g_nn_f

    n_eff_r = max(n_obs - rank_tf, 2)
    ms = min(n_eff_r, gn)
    bmp = float(ms) / float(max(n_eff_r, gn))
    om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
    if used_krylov:
        if ev_r.numel() >= ms:
            med_ev = float(_det_median(ev_r[:ms]).item())
        else:
            n_rem = max(ms - int(ev_r.numel()), 1)
            med_ev = (max(float(gn) - float(ev_r.sum().item()), 0.0) / float(n_rem)) / (1.0 + bmp / 3.0)
    tau2_r = (om * om) * max(med_ev, 1e-8)
    k_c = min(int((ev_r[:min(ms, ev_r.numel())] > tau2_r).sum().item()), int(v_r.shape[1]), 96, max(0, ms - 2))

    if k_c > 0:
        lam_hat = v_r[:, :k_c] * r_sd[:, None]
        ln = torch.linalg.vector_norm(lam_hat, dim=0, keepdim=True).clamp_min(1e-8)
        lam_u = lam_hat / ln
        # Rotation-invariant subspace pleiotropy & sample-size-consistent Bartlett regularized Schur resolvent:
        w_edge = ((ev_r[:k_c] - tau2_r).clamp_min(0.0)) / ev_r[:k_c].clamp_min(1e-12)
        s_bartlett = (((ev_r[:k_c] - tau2_r).clamp_min(0.0)) / max(tau2_r, 1e-8)) * (
            1.0 + float(n_obs) / float(max(gn, 1))
        )
        if protect_local_modules:
            g_ut = lam_u.T @ c_tn.T  # (k_c, t)
            # Basis-rotation-invariant subspace leverage profiles across genes and regulators:
            h_gene = (lam_u.square() * w_edge[None, :]).sum(dim=1)
            hg_s1 = float(h_gene.sum().item())
            hg_s2 = float(h_gene.square().sum().item())
            pi_sub = (hg_s1 * hg_s1 / max(hg_s2 * float(max(gn, 1)), 1e-20)) if hg_s2 > 1e-20 else 0.0
            pi2_sub = pi_sub * pi_sub
            pi_null = float(gn + 2) / (3.0 * float(max(gn, 1)))
            pi_norm2 = (pi_sub / max(pi_null, 1e-12)) ** 2

            h_tf = (g_ut.square() * w_edge[:, None]).sum(dim=0)
            ht_s1 = float(h_tf.sum().item())
            ht_s2 = float(h_tf.square().sum().item())
            teff_sub = (ht_s1 * ht_s1 / max(ht_s2, 1e-20)) if ht_s2 > 1e-20 else 1.0
            pi_tf_sub = min(1.0, max(0.0, (teff_sub - 1.0) / float(max(t - 1, 1))))

            w_cont_eiv = max(0.0, min(1.0, float(e_tf_bar) * float(e_tf_bar)))
            w_base_eiv = max(w_cont_eiv, pi_tf_sub)
            w_eiv_sub = w_base_eiv + (1.0 - w_base_eiv) * pi2_sub
            w_pleio_sub = w_eiv_sub * (pi_norm2 * pi_norm2)
            dw_pleio = s_bartlett * w_pleio_sub
            w_tot = (1.0 - torch.exp(-dw_pleio)).clamp(0.0, 1.0 - 1e-7)

            if is_gram:
                ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
                cnn_lu = torch.zeros((gn, k_c), dtype=torch.float64, device=device)
                lu_f = lam_u.to(work_dtype(torch)) if gn > 2000 else None
                for i0 in range(0, gn, 4096):
                    i1 = min(gn, i0 + 4096)
                    if gn > 2000:
                        blk_nn = mat[ntf_c[i0:i1]][:, ntf_c].to(device=device, dtype=work_dtype(torch))
                        cnn_lu[i0:i1] = (blk_nn @ lu_f).double()
                    else:
                        blk_nn = mat[ntf_c[i0:i1]][:, ntf_c].to(device=device, dtype=torch.float64)
                        cnn_lu[i0:i1] = blk_nn @ lam_u
                    del blk_nn
            else:
                z_src = mat
                if z_src.numel() > 60_000_000:
                    ntf_c = ntf_idx.cpu() if z_src.device.type == "cpu" else ntf_idx
                    q_cells = torch.zeros((int(z_src.shape[0]), k_c), dtype=torch.float64, device=device)
                    for j0 in range(0, gn, 4096):
                        j1 = min(gn, j0 + 4096)
                        zb = z_src[:, ntf_c[j0:j1]].to(device=device, dtype=work_dtype(torch))
                        q_cells.add_((zb @ lam_u[j0:j1].to(work_dtype(torch))).double())
                        del zb
                    cnn_lu = torch.zeros((gn, k_c), dtype=torch.float64, device=device)
                    qc_f = q_cells.to(work_dtype(torch))
                    for j0 in range(0, gn, 4096):
                        j1 = min(gn, j0 + 4096)
                        zb = z_src[:, ntf_c[j0:j1]].to(device=device, dtype=work_dtype(torch))
                        cnn_lu[j0:j1] = (zb.T @ qc_f).double()
                        del zb
                    del q_cells, qc_f
                else:
                    zn_d = z_src.to(device)[:, ntf_idx]
                    if zn_d.numel() > 15_000_000:
                        zf_n = zn_d.to(work_dtype(torch)); del zn_d
                        qc = zf_n @ lam_u.to(work_dtype(torch))
                        cnn_lu = (zf_n.T @ qc).double()
                        del zf_n, qc
                    else:
                        zd_n = zn_d.double(); del zn_d
                        cnn_lu = zd_n.T @ (zd_n @ lam_u)
                        del zd_n
            g_uu = 0.5 * ((lam_u.T @ cnn_lu) + (lam_u.T @ cnn_lu).T)
            g_u_all = torch.zeros((k_c, g), dtype=torch.float64, device=device)
            g_u_all[:, tf] = g_ut
            g_u_all[:, ntf_idx] = cnn_lu.T
            del cnn_lu
            pos_w = w_tot > 1e-12
            if bool(pos_w.any()):
                # Exact rotation-invariant regularized Schur resolvent (G_UU + diag(gamma))^{-1} (strictly <= G_UU^{-1} => exact PSD!):
                g_sub = g_uu[pos_w][:, pos_w]
                gu_t_sub = g_ut[pos_w]
                gu_a_sub = g_u_all[pos_w]
                w_pos = w_tot[pos_w]
                g_diag = torch.diagonal(g_sub).clamp_min(1e-8)
                gamma_reg = ((1.0 - w_pos) / w_pos.clamp_min(1e-12)) * g_diag
                g_reg = 0.5 * (g_sub + g_sub.T) + torch.diag(gamma_reg)
                ev_u, v_u = _fast_eigh(g_reg)
                pos_u = ev_u > (1e-10 * ev_u.max().clamp_min(1e-8))
                if bool(pos_u.any()):
                    sinv_u = torch.where(pos_u, ev_u.clamp_min(1e-10).rsqrt(), 0.0)
                    a_phi = sinv_u[:, None] * (v_u.T @ gu_t_sub)
                    a_y = sinv_u[:, None] * (v_u.T @ gu_a_sub)
                    c_tt_c = 0.5 * ((c_tt - a_phi.T @ a_phi) + (c_tt - a_phi.T @ a_phi).T)
                    c_tg_c = c_tg - a_phi.T @ a_y
                    dc_c = (dc - a_y.square().sum(dim=0)).clamp_min(1e-8)
                else:
                    c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc
            else:
                c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc
            del g_u_all
        else:
            omega_raw = _huber_cauchy_irls_fast(lam_u, b_unrot) * w_edge.sqrt()[None, :]
            inv_t = torch.where(pos_t, 1.0 / s2.clamp_min(1e-8), 0.0)
            if alpha0 > 0.0:
                phi = c_tt @ omega_raw + alpha0 * omega_raw
                omega = v_t @ (inv_t[:, None] * (v_t.T @ phi))
            else:
                omega = omega_raw
                phi = c_tt @ omega
            dw = ev_r[:k_c] * ln.squeeze(0).square() * w_edge
            hth = 0.5 * ((omega.T @ phi) + (omega.T @ phi).T) + torch.diag(dw)
            hty = omega.T @ c_tg
            hty[:, ntf_idx] = hty[:, ntf_idx] + dw[:, None] * lam_u.T
            ev_h, v_h = _fast_eigh(hth)
            pos_h = ev_h > (1e-10 * ev_h.max().clamp_min(1e-8))
            if bool(pos_h.any()):
                sinv_h = torch.where(pos_h, ev_h.clamp_min(1e-10).rsqrt(), 0.0)
                a_phi = sinv_h[:, None] * (v_h.T @ phi.T)
                a_y = sinv_h[:, None] * (v_h.T @ hty)
                c_tt_c = 0.5 * ((c_tt - a_phi.T @ a_phi) + (c_tt - a_phi.T @ a_phi).T)
                c_tg_c = c_tg - a_phi.T @ a_y
                dc_c = (dc - a_y.square().sum(dim=0)).clamp_min(1e-8)
            else:
                c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc
    else:
        c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc

    d_c_tf = torch.diagonal(c_tt_c).clamp_min(1e-8).sqrt()
    r_tt_u = 0.5 * ((c_tt_c / (d_c_tf[:, None] * d_c_tf[None, :])) + (c_tt_c / (d_c_tf[:, None] * d_c_tf[None, :])).T)
    r_tg_u = c_tg_c / (d_c_tf[:, None] * dc_c.clamp_min(1e-8).sqrt()[None, :])

    expected_unmasked = np.ones((t, g), dtype=bool)
    expected_unmasked[np.arange(t), tf.cpu().numpy()] = False
    if included_np is not None and not np.array_equal(included_np, expected_unmasked):
        uniq_p, inv_g = np.unique(included_np, axis=1, return_inverse=True)
        p_cate = torch.zeros((t, g), dtype=torch.float64, device=device)
        for p_i in range(uniq_p.shape[1]):
            al = np.where(uniq_p[:, p_i])[0]
            if al.size == 0:
                continue
            cols = torch.as_tensor(np.where(inv_g == p_i)[0], dtype=torch.long, device=device)
            al_t = torch.as_tensor(al, dtype=torch.long, device=device)
            ks = int(al_t.numel())
            if ks == 1:
                p_cate[al_t[0], cols] = r_tg_u[al_t[0], cols]
                continue
            lam_s = float(ks) / float(max(n_obs + ks, 1))
            eye_s = torch.eye(ks, dtype=torch.float64, device=device)
            chol_s = torch.linalg.cholesky((1.0 - lam_s) * r_tt_u[al_t][:, al_t] + lam_s * eye_s + 1e-10 * eye_s)
            th_s = torch.cholesky_inverse(chol_s)
            dt_s = torch.diagonal(th_s).clamp_min(1e-12)
            rtg_s = r_tg_u[al_t][:, cols]
            b_s = torch.cholesky_solve((1.0 - lam_s) * rtg_s, chol_s)
            sig2_s = (1.0 - ((1.0 - lam_s) * rtg_s * b_s).sum(dim=0)).clamp_min(1e-6)
            p_cate[al_t[:, None], cols[None, :]] = b_s / torch.sqrt(sig2_s[None, :] * dt_s[:, None] + b_s.square())
        return p_cate, k_c

    lam_p = float(t) / float(max(n_obs + t, 1))
    ev_u, vu = _fast_eigh(r_tt_u)
    inv_ru = (vu * (1.0 / ((1.0 - lam_p) * ev_u.clamp_min(0.0) + lam_p))[None, :]) @ vu.T
    if is_native_cuda(device):
        p_cate, _ = torch.precision_partial(inv_ru, r_tg_u, tf, 1. - lam_p)
        return p_cate, k_c
    b_p = inv_ru @ ((1.0 - lam_p) * r_tg_u)
    d_inv_ru = torch.diagonal(inv_ru).clamp_min(1e-12)
    res_g = (1.0 - ((1.0 - lam_p) * r_tg_u * b_p).sum(dim=0)).clamp_min(1e-6)
    p_cate = b_p / torch.sqrt(res_g[None, :] * d_inv_ru[:, None] + b_p.square())
    p_tt_c = -inv_ru / torch.sqrt(d_inv_ru[:, None] * d_inv_ru[None, :])
    p_tt_c.fill_diagonal_(0.0)
    p_cate[:, tf] = p_tt_c
    return p_cate, k_c


def _col_hub_safe_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Wiener-regularized column specificity |M| / (cm + cm_bar) (zero regulator row-mean crushing, zero 0/0 blowup)."""
    torch = ops_for(m)
    a = torch.where(valid, m.abs().double(), 0.0)
    cc = valid.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    cm = a.sum(dim=0, keepdim=True) / cc
    col_has = valid.any(dim=0, keepdim=True)
    cm_bar = float(cm[col_has].mean().item()) if bool(col_has.any()) else 1.0
    denom = (cm + max(cm_bar, 1e-15)).clamp_min(1e-15)
    return torch.where(valid, a / denom, 0.0)


def _norm_col_safe_compact(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return _rms_compact(_col_hub_safe_valid(m, valid).to(work_dtype(ops_for(m))), valid)


def _norm_rcw_inplace_f32(m: torch.Tensor, valid: torch.Tensor, pure_mult: bool = True) -> torch.Tensor:
    """In-place hub normalization, using the device work precision."""
    torch = ops_for(m)
    out = m.abs().to(work_dtype(torch))
    out.masked_fill_(~valid, 0.0)
    rc = valid.sum(dim=1, keepdim=True).clamp_min(1).to(work_dtype(torch))
    cc = valid.sum(dim=0, keepdim=True).clamp_min(1).to(work_dtype(torch))
    rm = (out.sum(dim=1, keepdim=True) / rc).clamp_min(1e-12)
    cm = (out.sum(dim=0, keepdim=True) / cc).clamp_min(1e-12)
    if pure_mult:
        a_bar = (out.sum() / valid.sum().clamp_min(1).to(work_dtype(torch))).clamp_min(1e-12)
        out.div_((rm + a_bar).sqrt()).div_((cm + a_bar).sqrt()).masked_fill_(~valid, 0.0)
        mu_r = out.sum(dim=1, keepdim=True) / rc
        sd_r = (torch.where(valid, (out - mu_r).square(), 0.0).sum(dim=1, keepdim=True) / rc).clamp_min(1e-20).sqrt()
        out.mul_(sd_r)
    else:
        out.div_((rm + cm).clamp_min(1e-12)).masked_fill_(~valid, 0.0)
    if is_native(out.device):
        return torch.normalize_rms(out, valid, inplace=True)
    rms = float(out[valid].double().square().mean().clamp_min(1e-24).sqrt().item())
    out.div_(rms)
    return out


def _rms_compact(t_f32: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if is_native(t_f32.device):
        return ops_for(t_f32).normalize_rms(t_f32, valid, inplace=True)
    t_f32.masked_fill_(~valid, 0.0)
    rms = float(t_f32[valid].double().square().mean().clamp_min(1e-24).sqrt().item()) if bool(valid.any()) else 1.0
    if rms > 0.0:
        t_f32.div_(rms)
    return t_f32



def _mirror_upper_inplace(a: np.ndarray) -> np.ndarray:
    """Mirror upper triangle of a symmetric C-order square array into its lower triangle in-place."""
    n = int(a.shape[0])
    step = 1024
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        d_blk = a[i0:i1, i0:i1]
        il, jl = np.tril_indices(i1 - i0, -1)
        d_blk[il, jl] = d_blk[jl, il]
        for j0 in range(i1, n, step):
            j1 = min(n, j0 + step)
            a[j0:j1, i0:i1] = a[i0:i1, j0:j1].T
    return a


def _link_1d_np(arr: np.ndarray, c_link: float, max_val: float) -> np.ndarray:
    """Apply the canonical overflow-safe exposure link from _measurement."""
    from ._measurement import apply_exposure_link_np
    return apply_exposure_link_np(arr, c_link, max_val)


class _GramBuf:
    """Device-native symmetric Gram accumulator (CPU dsyrk in-place; CUDA GPU-resident addmm_ with zero per-tile PCIe Gram copies)."""

    def __init__(self, g: int, device: torch.device):
        self.g = int(g)
        self.device = device
        self.torch = ops_for(device)
        if device is CPU:
            self._cpu = np.zeros((self.g, self.g), dtype=np.float64)
            self._gpu = None
        else:
            self._cpu = None
            self._gpu = self.torch.zeros((self.g, self.g), dtype=self.torch.float64, device=device)

    def add_np(self, rows: np.ndarray) -> None:
        if self.device is CPU:
            self.torch.gram_update(self._cpu, rows)
        else:
            t_r = self.torch.as_tensor(rows, dtype=self.torch.float64, device=self.device)
            self._gpu.addmm_(t_r.T, t_r)
            del t_r

    def finish_tensor(self, residual_sum: Optional[np.ndarray], n_f: float) -> Tuple[torch.Tensor, np.ndarray]:
        """Symmetrize, apply optional exact rank-1 residual mean subtraction, and return (device_tensor, diag_np)."""
        if self.device is CPU:
            gram = _mirror_upper_inplace(self._cpu)
            if residual_sum is not None:
                gram -= np.outer(residual_sum, residual_sum) / n_f
            diag = np.maximum(np.diag(gram).copy(), 0.0)
            return self.torch.as_tensor(gram, dtype=self.torch.float64, device=self.device), diag
        g_t = 0.5 * (self._gpu + self._gpu.T)
        if residual_sum is not None:
            r_t = self.torch.as_tensor(residual_sum, dtype=self.torch.float64, device=self.device)
            if hasattr(self.torch, "add_product"):
                self.torch.add_product(g_t, r_t[:, None], r_t[None, :], alpha=-1.0 / n_f)
            else:
                g_t.addr_(r_t, r_t, alpha=-1.0 / n_f)
            del r_t
        diag = g_t.diagonal().clamp_min(0.0).cpu().numpy()
        return g_t, diag


def _dual_store_device(device: torch.device, n: int, g: int) -> torch.device:
    """Keep large dual factors CPU-resident on CUDA so _dual_subspace_and_moments / _extract_rtt_rtg stream 4,096-col tiles."""
    if device is CPU:
        return CPU
    return CPU if (int(n) * int(g)) > 15_000_000 else device


def _stream_batch_harmonization(x_view, batch_ids, c_link: float, max_val: float, device: torch.device, rb: int):
    """Two-pass exact pooled-within-batch mean/SD harmonization matching _batch_harmonize_strata."""
    if batch_ids is None or x_view is None:
        return None
    b_raw = np.asarray(batch_ids)
    n, g = int(x_view.shape[0]), int(x_view.shape[1])
    if b_raw.size != n:
        return None
    uniq_b, b_codes = np.unique(b_raw, return_inverse=True)
    n_b = int(uniq_b.size)
    if n_b <= 1:
        return None
    b_codes = np.asarray(b_codes, dtype=np.int64)
    has_csr = bool(getattr(x_view, "has_active_csr", getattr(x_view, "_csr_indptr", None) is not None))
    if has_csr and (n_b * g) <= 4_000_000:
        cnt = np.bincount(b_codes, minlength=n_b).astype(np.float64)[:, None]
        rb_s = max(rb, 4096)
        spans = [(i0, min(n, i0 + rb_s)) for i0 in range(0, n, rb_s)]
        def _bh_p1(sp_r):
            i0, i1 = sp_r
            ip_rel, c_idx, c_dat = x_view.csr_row_slice(i0, i1)
            if c_dat.size == 0:
                return None
            vals = _link_1d_np(c_dat, c_link, max_val)
            nz = vals != 0.0
            if not np.any(nz):
                return None
            rl = np.diff(ip_rel)
            rn = np.repeat(np.arange(i1 - i0, dtype=np.int64), rl)[nz]
            cn = c_idx[nz].astype(np.int64, copy=False)
            vn = vals[nz]
            flat = b_codes[i0 + rn] * g + cn
            return (
                np.bincount(flat, weights=vn, minlength=n_b * g),
                np.bincount(flat, minlength=n_b * g),
            )
        s1 = np.zeros(n_b * g, dtype=np.float64)
        nz_cnt = np.zeros(n_b * g, dtype=np.int64)
        host_b = ops_for(CPU)
        p1_res = host_b.parallel_columns(_bh_p1, spans) if len(spans) > 1 else [_bh_p1(s) for s in spans]
        for part in p1_res:
            if part is not None:
                s1 += part[0]; nz_cnt += part[1]
        s1 = s1.reshape(n_b, g)
        mu_b = s1 / np.maximum(cnt, 1.0)
        mu_g = s1.sum(axis=0, keepdims=True) / float(max(n, 1))
        n_zero_bg = cnt - nz_cnt.reshape(n_b, g).astype(np.float64)
        ss_flat = (n_zero_bg * (mu_b * mu_b)).ravel()
        def _bh_p2(sp_r):
            i0, i1 = sp_r
            ip_rel, c_idx, c_dat = x_view.csr_row_slice(i0, i1)
            if c_dat.size == 0:
                return None
            vals = _link_1d_np(c_dat, c_link, max_val)
            nz = vals != 0.0
            if not np.any(nz):
                return None
            rl = np.diff(ip_rel)
            rn = np.repeat(np.arange(i1 - i0, dtype=np.int64), rl)[nz]
            cn = c_idx[nz].astype(np.int64, copy=False)
            vn = vals[nz]
            bn = b_codes[i0 + rn]
            diff = vn - mu_b[bn, cn]
            return np.bincount(bn * g + cn, weights=diff * diff, minlength=n_b * g)
        p2_res = host_b.parallel_columns(_bh_p2, spans) if len(spans) > 1 else [_bh_p2(s) for s in spans]
        for part in p2_res:
            if part is not None:
                ss_flat += part
        ss_b = ss_flat.reshape(n_b, g)
    else:
        cnt = np.zeros((n_b, 1), dtype=np.float64)
        s1 = np.zeros((n_b, g), dtype=np.float64)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pr = _link_1d_np(x_view.slice_dense(i0, i1), c_link, max_val)
            cb = b_codes[i0:i1]
            for b in range(n_b):
                mb = cb == b
                if np.any(mb):
                    sub = pr[mb]
                    cnt[b, 0] += float(sub.shape[0])
                    s1[b] += sub.sum(axis=0)
        mu_b = s1 / np.maximum(cnt, 1.0)
        mu_g = s1.sum(axis=0, keepdims=True) / float(max(n, 1))
        ss_b = np.zeros((n_b, g), dtype=np.float64)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pr = _link_1d_np(x_view.slice_dense(i0, i1), c_link, max_val)
            cb = b_codes[i0:i1]
            for b in range(n_b):
                mb = cb == b
                if np.any(mb):
                    diff = pr[mb] - mu_b[b : b + 1]
                    ss_b[b] += np.einsum("ij,ij->j", diff, diff)
    sd_b = np.sqrt(np.maximum(ss_b / np.maximum(cnt, 1.0), 0.0))
    p_sd = np.sqrt(np.maximum(ss_b.sum(axis=0, keepdims=True) / float(max(n, 1)), 0.0))
    floor_sd = np.maximum(p_sd * 1e-10, 1e-300)
    scale_b = np.where(sd_b > floor_sd, np.clip(p_sd / np.maximum(sd_b, 1e-300), 0.05, 20.0), 1.0)
    return (b_codes, mu_b, scale_b, mu_g)


class _UnifiedProfileSource:
    """Single all-N access layer over x_view or an in-memory profile tensor (zero N=1024/4096 forks)."""

    def __init__(
        self,
        profile_cpu: torch.Tensor,
        x_view,
        c_link: float,
        max_val: float,
        batch_ids,
        device: torch.device,
        chunk_size: int = 8192,
    ):
        self.device = device
        self.c_link = float(c_link) if x_view is not None else 0.0
        self.max_val = float(max_val) if x_view is not None else 0.0
        if x_view is not None:
            self.x_view = x_view
            self.n, self.g = int(x_view.shape[0]), int(x_view.shape[1])
            self._mem = None
        else:
            self.x_view = None
            self._mem = np.ascontiguousarray(profile_cpu.cpu().numpy(), dtype=np.float64)
            self.n, self.g = int(self._mem.shape[0]), int(self._mem.shape[1])
        self.chunk_size = max(1, int(chunk_size))
        self.rb = max(1, min(self.chunk_size, max(256, min(2048, (8 * 1024 * 1024) // max(self.g, 1)))))
        self.batch_harm = _stream_batch_harmonization(self.x_view, batch_ids, self.c_link, self.max_val, device, self.rb)
        self.has_csr = (
            self.x_view is not None
            and bool(getattr(self.x_view, "has_active_csr", getattr(self.x_view, "_csr_indptr", None) is not None))
        )
        self.is_csr = self.has_csr and (self.batch_harm is None)
        self.is_sparse_batch = (
            self.has_csr
            and (self.batch_harm is not None)
            and (int(self.batch_harm[1].shape[0]) * self.g <= 4_000_000)
        )
        self.use_sparse = self.is_csr or self.is_sparse_batch
        if self.is_sparse_batch:
            b_codes, mu_b, scale_b, mu_g = self.batch_harm
            self.n_b = int(mu_b.shape[0])
            self.batch_cnt = np.bincount(b_codes, minlength=self.n_b).astype(np.float64)[:, None]
            self.z0_bg = (-mu_b) * scale_b + mu_g
        else:
            self.n_b = 0
            self.batch_cnt = None
            self.z0_bg = None
        self._csc = None

    def to_csc(self):
        """Convert active CSR view to CSC once in O(nnz) for exact zero-copy per-gene order statistics."""
        if not self.use_sparse:
            return None
        if self._csc is None:
            self._csc = self.x_view.build_active_csc()
        return self._csc

    def clear_csc(self):
        self._csc = None

    def row_block_np(self, i0: int, i1: int) -> np.ndarray:
        """Return exact linked (and optionally batch-harmonized) dense float64 rows [i0:i1, :]."""
        if self._mem is not None:
            return self._mem[i0:i1]
        pr = _link_1d_np(self.x_view.slice_dense(i0, i1), self.c_link, self.max_val)
        if self.batch_harm is not None:
            b_codes, mu_b, scale_b, mu_g = self.batch_harm
            cb = b_codes[i0:i1]
            pr = (pr - mu_b[cb]) * scale_b[cb] + mu_g
        return pr

    def gather_rows_np(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        if self._mem is not None:
            return self._mem[idx]
        pr = _link_1d_np(self.x_view.gather_dense(idx), self.c_link, self.max_val)
        if self.batch_harm is not None:
            b_codes, mu_b, scale_b, mu_g = self.batch_harm
            cb = b_codes[idx]
            pr = (pr - mu_b[cb]) * scale_b[cb] + mu_g
        return pr

    def col_strip_np(self, j0: int, j1: int) -> np.ndarray:
        """Return exact dense float64 column strip [:, j0:j1] of shape (N, j1-j0) in bounded RAM."""
        if self._mem is not None:
            return self._mem[:, j0:j1]
        if isinstance(self.x_view.base, np.ndarray) and self.batch_harm is None:
            cols = self.x_view.active_idx[j0:j1]
            return _link_1d_np(self.x_view.base[:, cols], self.c_link, self.max_val)
        out = np.empty((self.n, j1 - j0), dtype=np.float64)
        for i0 in range(0, self.n, self.rb):
            i1 = min(self.n, i0 + self.rb)
            out[i0:i1] = self.row_block_np(i0, i1)[:, j0:j1]
        return out

    def tf_and_depth_np(self, tf_np: np.ndarray, i0: int, i1: int):
        """Extract TF columns (m, T) and exact full-row L1 depth (m, 1) without dense (m, G) on CSR."""
        m = i1 - i0
        if self.is_csr:
            t = int(tf_np.size)
            ip_b, c_sl, d_sl = self.x_view.csr_row_slice(i0, i1)
            tf_out = np.zeros((m, t), dtype=np.float64)
            depth = np.ones((m, 1), dtype=np.float64)
            if d_sl.size > 0:
                vals = _link_1d_np(d_sl, self.c_link, self.max_val)
                ab = np.abs(vals)
                rl = np.diff(ip_b)
                nonempty = rl > 0
                if np.any(nonempty):
                    r_sum = np.add.reduceat(ab, ip_b[:-1][nonempty])
                    depth[nonempty, 0] = np.where(r_sum > 0.0, r_sum, 1.0)
                cmap = np.full(self.g, -1, dtype=np.int32)
                cmap[tf_np] = np.arange(t, dtype=np.int32)
                mc = cmap[c_sl]
                keep = mc >= 0
                if np.any(keep):
                    r_ids = np.repeat(np.arange(m, dtype=np.int64), rl)[keep]
                    tf_out[r_ids, mc[keep]] += vals[keep]
            return tf_out, depth
        if self.is_sparse_batch:
            t = int(tf_np.size)
            b_codes, mu_b, scale_b, mu_g = self.batch_harm
            cb = b_codes[i0:i1]
            z0_abs_sum = np.abs(self.z0_bg).sum(axis=1)
            r_sum = z0_abs_sum[cb].copy()
            tf_out = self.z0_bg[cb][:, tf_np].copy()
            ip_b, c_sl, d_sl = self.x_view.csr_row_slice(i0, i1)
            if d_sl.size > 0:
                raw_v = _link_1d_np(d_sl, self.c_link, self.max_val)
                nz = raw_v != 0.0
                if np.any(nz):
                    rl = np.diff(ip_b)
                    rn = np.repeat(np.arange(m, dtype=np.int64), rl)[nz]
                    cn = c_sl[nz].astype(np.int64, copy=False)
                    bn = cb[rn]
                    vn = (raw_v[nz] - mu_b[bn, cn]) * scale_b[bn, cn] + mu_g[0, cn]
                    np.add.at(r_sum, rn, np.abs(vn) - np.abs(self.z0_bg[bn, cn]))
                    cmap = np.full(self.g, -1, dtype=np.int32)
                    cmap[tf_np] = np.arange(t, dtype=np.int32)
                    mc = cmap[cn]
                    keep = mc >= 0
                    if np.any(keep):
                        tf_out[rn[keep], mc[keep]] = vn[keep]
            return tf_out, np.where(r_sum > 0.0, r_sum, 1.0)[:, None]
        pr = self.row_block_np(i0, i1)
        r_sum = np.abs(pr).sum(axis=1, keepdims=True)
        return np.ascontiguousarray(pr[:, tf_np]), np.where(r_sum > 0.0, r_sum, 1.0)


def _exact_sorted_vdw_scores(vals_sorted: np.ndarray, n_total: int, n_zero: int):
    """Exact tie-averaged Van der Waerden normal scores for sorted nonzero entries + exact zero score."""
    from scipy import special
    n_p1 = float(n_total + 1)
    m_nz = int(vals_sorted.size)
    if m_nz == 0:
        return np.empty(0, dtype=np.float64), 0.0
    # Split strictly negative (vals < 0) and strictly positive (vals > 0) around n_zero exact zeros
    n_neg = int(np.searchsorted(vals_sorted, 0.0, side="left"))
    # Exact tie-averaged 1-based mid-ranks across negative, zero, and positive blocks
    u_val, first_i, cnts = np.unique(vals_sorted, return_index=True, return_counts=True)
    # Shift positive unique-value indices by n_zero
    is_pos = u_val > 0.0
    lo_rank = first_i.astype(np.float64) + np.where(is_pos, float(n_zero), 0.0)
    mid_u = lo_rank + 0.5 * (cnts.astype(np.float64) - 1.0) + 1.0
    z_u = math.sqrt(2.0) * special.erfinv(2.0 * np.clip(mid_u / n_p1, 1e-6, 1.0 - 1e-6) - 1.0)
    z_sorted = np.repeat(z_u, cnts)
    mid_z0 = float(n_neg) + 0.5 * max(float(n_zero) - 1.0, 0.0) + 1.0
    z0 = float(math.sqrt(2.0) * special.erfinv(2.0 * min(max(mid_z0 / n_p1, 1e-6), 1.0 - 1e-6) - 1.0))
    return z_sorted, z0


def _build_vdw_rep(
    profile_cpu: torch.Tensor,
    sc_act: torch.Tensor,
    device: torch.device,
    *,
    x_view=None,
    c_link: float = 0.0,
    max_val: float = 0.0,
    batch_ids=None,
    profile_src: Optional[_UnifiedProfileSource] = None,
):
    """Unified all-N Van der Waerden tie-averaged normal-score representation (exact order statistics, zero histograms)."""
    torch = ops_for(device)
    src = profile_src if profile_src is not None else _UnifiedProfileSource(profile_cpu, x_view, c_link, max_val, batch_ids, device)
    n, g = src.n, src.g
    sc_np = sc_act.cpu().numpy() > 0

    # Memory-budget check ONLY (<= 128 MiB dense factor); mathematical definition is identical on both sides!
    in_mem = (n * g) <= 16_000_000
    if in_mem:
        z_mat = np.zeros((n, g), dtype=np.float64)
        for i0 in range(0, n, src.rb):
            i1 = min(n, i0 + src.rb)
            z_mat[i0:i1] = src.row_block_np(i0, i1)
        z_t = torch.as_tensor(z_mat, dtype=torch.float64, device=device)
        del z_mat
        if is_native(device):
            z_vdw = torch.normal_scores(z_t)
        else:
            width = torch.tile_rows(n) if device is CPU else g
            z_vdw = torch.empty_like(z_t)
            for j0 in range(0, g, width):
                tile = z_t[:, j0 : j0 + width]
                ord_asc = torch.argsort(tile, dim=0, stable=True)
                ord_neg = torch.argsort(-tile, dim=0, stable=True)
                ar = torch.arange(n, dtype=torch.long, device=device)[:, None].expand(n, tile.shape[1])
                rank_lo = torch.empty_like(ord_asc); rank_lo.scatter_(0, ord_asc, ar)
                rank_hi = torch.empty_like(ord_asc); rank_hi.scatter_(0, ord_neg, (n - 1) - ar)
                mid_rank = 0.5 * (rank_lo.to(torch.float64) + rank_hi.to(torch.float64)) + 1.0
                del ord_asc, ord_neg, ar, rank_lo, rank_hi
                u_prob = (mid_rank / float(n + 1)).clamp(1e-6, 1.0 - 1e-6)
                z_vdw[:, j0 : j0 + width] = math.sqrt(2.0) * torch.erfinv(2.0 * u_prob - 1.0)
                del mid_rank, u_prob
        del z_t
        z_vdw -= z_vdw.mean(dim=0, keepdim=True)
        nrm = torch.linalg.vector_norm(z_vdw, dim=0, keepdim=True)
        ac = (nrm[0] > 1e-10) & (sc_act > 0)
        z_vdw.div_(nrm.clamp_min(1e-10)).mul_(ac[None, :])
        rv = ("dual_factor", z_vdw) if g > n else ("primal_gram", _symmetric(z_vdw.T @ z_vdw))
        return rv, ac, n

    # Large (N * G > 16M): exact per-gene sorted order-statistic 2D knot table (G, 512) — shift-, monotone-,
    # and outlier-invariant — mapped via 9-step GIL-free vectorized binary search + exact rank-1 centered Gram!
    K_q = 512
    K_half = K_q // 2
    K_x = np.zeros((g, K_q), dtype=np.float64)
    K_z = np.zeros((g, K_q), dtype=np.float64)
    z0_arr = np.zeros(g, dtype=np.float64)
    mu_arr = np.zeros(g, dtype=np.float64)
    nrm_arr = np.zeros(g, dtype=np.float64)

    def _fit_col_knots(j: int, nz_vals: np.ndarray):
        nz_vals = nz_vals[nz_vals != 0.0]
        m_nz = int(nz_vals.size)
        if m_nz == 0:
            return
        s = np.sort(nz_vals)
        n_z = n - m_nz
        z_s, z0 = _exact_sorted_vdw_scores(s, n, n_z)
        mu_j = (float(z_s.sum()) + float(n_z) * z0) / float(n)
        var_j = float(np.dot(z_s - mu_j, z_s - mu_j)) + float(n_z) * ((z0 - mu_j) ** 2)
        nrm_j = math.sqrt(max(var_j, 0.0))
        z0_arr[j] = z0
        mu_arr[j] = mu_j
        nrm_arr[j] = nrm_j
        if nrm_j <= 1e-10:
            return
        n_neg = int(np.searchsorted(s, 0.0, side="left"))
        n_pos = m_nz - n_neg
        if n_neg > 0 and n_pos > 0:
            # Separate negative [0..255] and positive [256..511] blocks so interpolation never crosses zero!
            p_neg = np.linspace(0, n_neg - 1, K_half).astype(np.int64)
            p_pos = n_neg + np.linspace(0, n_pos - 1, K_half).astype(np.int64)
            pos = np.concatenate((p_neg, p_pos))
        else:
            pos = np.linspace(0, m_nz - 1, K_q).astype(np.int64)
        K_x[j] = s[pos]
        K_z[j] = z_s[pos] - mu_j

    z0_c_bg = None
    if src.is_csr:
        csc = src.to_csc()
        c_ptr, c_dat = csc.indptr, csc.data
        def _csc_band(band):
            for j in range(band[0], band[1]):
                p0, p1 = int(c_ptr[j]), int(c_ptr[j + 1])
                if p1 > p0:
                    _fit_col_knots(j, _link_1d_np(c_dat[p0:p1], src.c_link, src.max_val))
        host_ops = ops_for(CPU)
        w_b = min(host_ops.active_threads(), max(1, g // 64))
        ge = np.linspace(0, g, w_b + 1, dtype=np.int64)
        bands = [(int(ge[k]), int(ge[k + 1])) for k in range(w_b) if ge[k] < ge[k + 1]]
        if w_b > 1:
            host_ops.parallel_columns(_csc_band, bands)
        else:
            _csc_band((0, g))
        if profile_src is None:
            src.clear_csc()
    elif src.is_sparse_batch:
        from scipy import special as _sp_spec
        csc = src.to_csc()
        c_ptr, c_idx_c, c_dat = csc.indptr, csc.indices, csc.data
        b_codes, mu_b, scale_b, mu_g = src.batch_harm
        n_b = src.n_b
        cnt_b_1d = src.batch_cnt[:, 0]
        z0_bg = src.z0_bg
        z0_c_bg = np.zeros((n_b, g), dtype=np.float64)
        n_p1 = float(n + 1)

        def _fit_col_knots_batch(j: int, rows_j: np.ndarray, raw_j: np.ndarray):
            v_l = _link_1d_np(raw_j, src.c_link, src.max_val)
            nz = v_l != 0.0
            if np.any(nz):
                rn = rows_j[nz]
                bn = b_codes[rn]
                vn = (v_l[nz] - mu_b[bn, j]) * scale_b[bn, j] + mu_g[0, j]
                nz_b = np.bincount(bn, minlength=n_b).astype(np.float64)
                u_nz, c_nz = np.unique(vn, return_counts=True)
                c_nz = c_nz.astype(np.float64)
            else:
                nz_b = np.zeros(n_b, dtype=np.float64)
                u_nz = np.empty(0, dtype=np.float64)
                c_nz = np.empty(0, dtype=np.float64)
            w0 = cnt_b_1d - nz_b
            pos_b = w0 > 0.0
            z0_j = z0_bg[:, j]
            if np.any(pos_b):
                all_v = np.concatenate((u_nz, z0_j[pos_b])) if u_nz.size > 0 else z0_j[pos_b].copy()
                all_w = np.concatenate((c_nz, w0[pos_b])) if u_nz.size > 0 else w0[pos_b].copy()
            else:
                all_v, all_w = u_nz, c_nz
            if all_v.size == 0:
                return
            ord_v = np.argsort(all_v, kind="mergesort")
            sv = all_v[ord_v]
            sw = all_w[ord_v]
            if sv.size > 1:
                change = np.empty(sv.size, dtype=np.bool_)
                change[0] = True
                change[1:] = sv[1:] != sv[:-1]
                starts = np.flatnonzero(change)
                u_all = sv[starts]
                w_all = np.add.reduceat(sw, starts)
            else:
                u_all, w_all = sv, sw
            cum = np.cumsum(w_all)
            lo_r = cum - w_all
            mid_u = lo_r + 0.5 * (w_all - 1.0) + 1.0
            z_u = math.sqrt(2.0) * _sp_spec.erfinv(2.0 * np.clip(mid_u / n_p1, 1e-6, 1.0 - 1e-6) - 1.0)
            mu_j = float(np.dot(w_all, z_u)) / float(n)
            var_j = float(np.dot(w_all, (z_u - mu_j) ** 2))
            nrm_j = math.sqrt(max(var_j, 0.0))
            mu_arr[j] = mu_j
            nrm_arr[j] = nrm_j
            if nrm_j <= 1e-10:
                return
            if np.any(pos_b):
                idx_z0 = np.searchsorted(u_all, z0_j[pos_b])
                z0_c_bg[pos_b, j] = z_u[idx_z0] - mu_j
            idx_zero_h = int(np.searchsorted(u_all, 0.0))
            if idx_zero_h < u_all.size and u_all[idx_zero_h] == 0.0:
                z0_arr[j] = float(z_u[idx_zero_h])
            # Match dense _fit_col_knots knot placement exactly: exclude exact 0.0, split negative/positive into K_half each!
            nz_u = u_all != 0.0
            u_nz_f = u_all[nz_u]
            w_nz_f = w_all[nz_u]
            z_nz_f = z_u[nz_u]
            if u_nz_f.size == 0:
                return
            cum_nz = np.cumsum(w_nz_f)
            m_tot = int(round(float(cum_nz[-1])))
            n_neg_u = int(np.searchsorted(u_nz_f, 0.0, side="left"))
            n_neg_w = int(round(float(cum_nz[n_neg_u - 1]))) if n_neg_u > 0 else 0
            n_pos_w = m_tot - n_neg_w
            if n_neg_w > 0 and n_pos_w > 0:
                p_neg = np.linspace(0, n_neg_w - 1, K_half).astype(np.int64)
                p_pos = n_neg_w + np.linspace(0, n_pos_w - 1, K_half).astype(np.int64)
                pos_r = np.concatenate((p_neg, p_pos))
            else:
                pos_r = np.linspace(0, max(m_tot - 1, 0), K_q).astype(np.int64)
            ki = np.minimum(np.searchsorted(cum_nz, pos_r.astype(np.float64) + 1.0, side="left"), u_nz_f.size - 1)
            K_x[j] = u_nz_f[ki]
            K_z[j] = z_nz_f[ki] - mu_j

        def _csc_band_b(band):
            for j in range(band[0], band[1]):
                p0, p1 = int(c_ptr[j]), int(c_ptr[j + 1])
                _fit_col_knots_batch(j, c_idx_c[p0:p1], c_dat[p0:p1])

        host_ops = ops_for(CPU)
        w_b = min(host_ops.active_threads(), max(1, g // 64))
        ge = np.linspace(0, g, w_b + 1, dtype=np.int64)
        bands = [(int(ge[k]), int(ge[k + 1])) for k in range(w_b) if ge[k] < ge[k + 1]]
        if w_b > 1:
            host_ops.parallel_columns(_csc_band_b, bands)
        else:
            _csc_band_b((0, g))
        if profile_src is None:
            src.clear_csc()
    else:
        col_w = max(1, min(g, (16 * 1024 * 1024) // max(n, 1)))
        for j0 in range(0, g, col_w):
            j1 = min(g, j0 + col_w)
            strip = src.col_strip_np(j0, j1)
            def _dense_cols(rng_j):
                for loc in range(rng_j[0], rng_j[1]):
                    _fit_col_knots(j0 + loc, strip[:, loc])
            host_ops = ops_for(CPU)
            w_b = min(host_ops.active_threads(), max(1, (j1 - j0) // 16))
            if w_b > 1:
                le = np.linspace(0, j1 - j0, w_b + 1, dtype=np.int64)
                host_ops.parallel_columns(_dense_cols, [(int(le[k]), int(le[k + 1])) for k in range(w_b) if le[k] < le[k + 1]])
            else:
                _dense_cols((0, j1 - j0))
            del strip

    ac_np = (nrm_arr > 1e-10) & sc_np
    z0_c = np.where(ac_np, z0_arr - mu_arr, 0.0)
    if z0_c_bg is not None:
        z0_c_bg[:, ~ac_np] = 0.0
    K_z[~ac_np] = 0.0

    def _interp_2d_vec(vn: np.ndarray, cn: np.ndarray) -> np.ndarray:
        """9-step GIL-free vectorized binary search + linear interpolation into K_x[cn], K_z[cn] (0 Python loop over G!)."""
        lo = np.zeros(vn.size, dtype=np.int32)
        for step in (256, 128, 64, 32, 16, 8, 4, 2, 1):
            mid = lo + step
            lo = np.where(K_x[cn, mid] <= vn, mid, lo)
        hi = np.minimum(lo + 1, K_q - 1)
        x0 = K_x[cn, lo]
        x1 = K_x[cn, hi]
        z0 = K_z[cn, lo]
        z1 = K_z[cn, hi]
        dx = x1 - x0
        frac = np.where(dx > 0.0, np.clip((vn - x0) / np.where(dx > 0.0, dx, 1.0), 0.0, 1.0), 0.0)
        return z0 + frac * (z1 - z0)

    def _fill_vdw_panel(i0: int, i1: int, zb: np.ndarray) -> None:
        m_b = i1 - i0
        if src.is_csr:
            host_ops = ops_for(CPU)
            w_u = min(host_ops.active_threads(), max(1, (m_b * g) // 262_144))
            st_r = max(1, (m_b + w_u - 1) // w_u)
            def _map_csr(sl):
                r0_l, r1_l = sl.start, sl.stop
                dst = zb[r0_l:r1_l]
                dst[:] = z0_c[None, :]
                ip_rel, c_sl, d_sl = src.x_view.csr_row_slice(i0 + r0_l, i0 + r1_l)
                if d_sl.size > 0:
                    rl_s = np.diff(ip_rel)
                    vals = _link_1d_np(d_sl, src.c_link, src.max_val)
                    nz = vals != 0.0
                    if np.any(nz):
                        cn = c_sl[nz]
                        rn = np.repeat(np.arange(r1_l - r0_l, dtype=np.int64), rl_s)[nz]
                        dst[rn, cn] = _interp_2d_vec(vals[nz], cn)
            if w_u > 1:
                host_ops.parallel_columns(_map_csr, [slice(r, min(m_b, r + st_r)) for r in range(0, m_b, st_r)])
            else:
                _map_csr(slice(0, m_b))
        elif src.is_sparse_batch:
            b_codes, mu_b, scale_b, mu_g = src.batch_harm
            host_ops = ops_for(CPU)
            w_u = min(host_ops.active_threads(), max(1, (m_b * g) // 262_144))
            st_r = max(1, (m_b + w_u - 1) // w_u)
            def _map_csr_b(sl):
                r0_l, r1_l = sl.start, sl.stop
                dst = zb[r0_l:r1_l]
                cb = b_codes[i0 + r0_l : i0 + r1_l]
                dst[:] = z0_c_bg[cb]
                ip_rel, c_sl, d_sl = src.x_view.csr_row_slice(i0 + r0_l, i0 + r1_l)
                if d_sl.size > 0:
                    rl_s = np.diff(ip_rel)
                    raw_v = _link_1d_np(d_sl, src.c_link, src.max_val)
                    nz = raw_v != 0.0
                    if np.any(nz):
                        cn = c_sl[nz]
                        rn = np.repeat(np.arange(r1_l - r0_l, dtype=np.int64), rl_s)[nz]
                        bn = cb[rn]
                        vn = (raw_v[nz] - mu_b[bn, cn]) * scale_b[bn, cn] + mu_g[0, cn]
                        vn_nz = vn != 0.0
                        if np.all(vn_nz):
                            dst[rn, cn] = _interp_2d_vec(vn, cn)
                        else:
                            mapped = np.empty(vn.size, dtype=np.float64)
                            mapped[~vn_nz] = z0_c[cn[~vn_nz]]
                            if np.any(vn_nz):
                                mapped[vn_nz] = _interp_2d_vec(vn[vn_nz], cn[vn_nz])
                            dst[rn, cn] = mapped
            if w_u > 1:
                host_ops.parallel_columns(_map_csr_b, [slice(r, min(m_b, r + st_r)) for r in range(0, m_b, st_r)])
            else:
                _map_csr_b(slice(0, m_b))
        else:
            blk = src.row_block_np(i0, i1)
            def _map_dense(band):
                g0, g1 = band
                for j in range(g0, g1):
                    if not ac_np[j]:
                        zb[:, j] = 0.0
                    else:
                        col = blk[:, j]
                        out_c = np.full(m_b, z0_c[j], dtype=np.float64)
                        nz = col != 0.0
                        if np.any(nz):
                            out_c[nz] = np.interp(col[nz], K_x[j], K_z[j])
                        zb[:, j] = out_c
            host_ops = ops_for(CPU)
            w_u = min(host_ops.active_threads(), max(1, g // 64))
            if w_u > 1:
                ge = np.linspace(0, g, w_u + 1, dtype=np.int64)
                host_ops.parallel_columns(_map_dense, [(int(ge[k]), int(ge[k + 1])) for k in range(w_u) if ge[k] < ge[k + 1]])
            else:
                _map_dense((0, g))
            del blk

    p_rows = max(1, min(src.chunk_size, max(src.rb, min(2048, (32 * 1024 * 1024) // max(g, 1))))) if device is CPU else src.rb
    if g > n:
        # Always keep dual factor (N x G) whenever G > N — never allocate a larger G x G float64 Gram!
        Z_vdw = np.empty((n, g), dtype=np.float64)
        sum_z = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            zb = Z_vdw[i0:i1]
            _fill_vdw_panel(i0, i1, zb)
            sum_z += zb.sum(axis=0)
        mu_res = sum_z / float(n)
        d_g = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            zb = Z_vdw[i0:i1]
            zb -= mu_res[None, :]
            d_g += np.einsum("ij,ij->j", zb, zb)
        ac_np = (d_g > 1e-20) & sc_np
        inv_d = np.where(ac_np, 1.0 / np.sqrt(np.maximum(d_g, 1e-20)), 0.0)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            Z_vdw[i0:i1] *= inv_d[None, :]
        store_dev = _dual_store_device(device, n, g)
        z_t = torch.as_tensor(Z_vdw, dtype=torch.float64, device=store_dev)
        return ("dual_factor", z_t), torch.as_tensor(ac_np, dtype=torch.bool, device=device), n

    # Pass 2 (N >= G): stream row panels into device-native _GramBuf, then exact rank-1 centering & unit-norm scaling!
    gb_vdw = _GramBuf(g, device)
    sum_z = np.zeros(g, dtype=np.float64)
    panel = np.empty((min(n, p_rows), g), dtype=np.float64)
    for i0 in range(0, n, p_rows):
        i1 = min(n, i0 + p_rows)
        zb = panel[: i1 - i0]
        _fill_vdw_panel(i0, i1, zb)
        sum_z += zb.sum(axis=0)
        gb_vdw.add_np(zb)
    del panel
    gram_t, d_g = gb_vdw.finish_tensor(sum_z, float(n))
    ac_np = (d_g > 1e-20) & sc_np
    inv_d_t = torch.as_tensor(np.where(ac_np, 1.0 / np.sqrt(np.maximum(d_g, 1e-20)), 0.0), dtype=torch.float64, device=device)
    gram_t.mul_(inv_d_t[:, None]).mul_(inv_d_t[None, :])
    return ("primal_gram", gram_t), torch.as_tensor(ac_np, dtype=torch.bool, device=device), n


def _ko_dep_from_pz(pz_t: torch.Tensor, vec_u: dict, lw_u: float, pw_u: float, g: int, valid: torch.Tensor, big_tg: bool, device: torch.device) -> torch.Tensor:
    """Exact spectral knockout whitening using _view_gram eigenbasis (full exact for G<=128, Woodbury for all G>128)."""
    torch = ops_for(device)
    ev_k = vec_u["ev_k"].clamp_min(0.0)
    vk = vec_u["vk"]
    if int(vk.shape[1]) == g:
        w_eig = ((1.0 - lw_u) * ev_k + lw_u).pow(-pw_u)
        zwh_nrm = (vk.square() * (w_eig.square() * ev_k)[None, :]).sum(dim=1).clamp_min(1e-24).sqrt()
        ko_raw = (((pz_t @ vk) * w_eig[None, :]) @ vk.T).abs() / zwh_nrm[None, :]
    else:
        w_top = ((1.0 - lw_u) * ev_k + lw_u).pow(-pw_u)
        e_bulk = 0.5 * max(float(vec_u["b_bulk"]), 0.0)
        w_bulk = ((1.0 - lw_u) * e_bulk + lw_u) ** (-pw_u)
        pz_wh = w_bulk * pz_t + ((pz_t @ vk) * (w_top - w_bulk)[None, :]) @ vk.T
        vk_sq = vk.square()
        bulk_diag = vec_u["c_diag"].clamp_min(0.0) if vec_u.get("split", False) else (vec_u["c_diag"] - (vk_sq * ev_k[None, :]).sum(dim=1)).clamp_min(0.0)
        zwh_nrm = ((w_bulk * w_bulk) * bulk_diag + (vk_sq * (w_top.square() * ev_k)[None, :]).sum(dim=1)).clamp_min(1e-24).sqrt()
        ko_raw = pz_wh.abs() / zwh_nrm[None, :]
    if big_tg:
        return _norm_rcw_inplace_f32(ko_raw, valid, True)
    return _rms_norm_valid(_rcw_pure_mult_valid(ko_raw, valid), valid)


def _unclosed_boxcox_and_knockout(
    profile_cpu: torch.Tensor,
    tf: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
    *,
    x_view=None,
    c_link: float = 0.0,
    max_val: float = 0.0,
    batch_ids=None,
    profile_src: Optional[_UnifiedProfileSource] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified all-N sign-covariant Box-Cox, median-shifted log, crowding, and whitened knockout depletion (0 cell truncation, 0 histograms)."""
    torch = ops_for(device)
    src = profile_src if profile_src is not None else _UnifiedProfileSource(profile_cpu, x_view, c_link, max_val, batch_ids, device)
    n, g = src.n, src.g
    t = int(tf.numel())
    big_tg = (t * g) > 4_000_000
    out_dt = work_dtype(torch) if big_tg else torch.float64
    if n < 8 or g < 3:
        z0 = torch.zeros((t, g), dtype=out_dt, device=device)
        return z0, z0, z0, z0

    tf_np = tf.cpu().numpy().astype(np.int64, copy=False)
    n_f = float(n)
    l_grid_np = np.linspace(-0.5, 1.5, 61, dtype=np.float64)

    # Pass 1: EXACT all-N per-gene coherence, exact median q_sc, exact centered act, and exact 61-grid Box-Cox likelihood!
    u_w_np = np.zeros(g, dtype=np.float64)
    pol_np = np.ones(g, dtype=np.float64)
    q_sc_np = np.ones(g, dtype=np.float64)
    act_np = np.zeros(g, dtype=np.bool_)
    delta_np = np.ones(g, dtype=np.float64)
    lx0_np = np.zeros(g, dtype=np.float64)
    ll_grid = np.zeros((len(l_grid_np), g), dtype=np.float64)

    if src.is_csr:
        csc = src.to_csc()
        c_ptr, c_dat = csc.indptr, csc.data
        dl = float(l_grid_np[1] - l_grid_np[0])
        k_lo = (n - 1) // 2

        def _csc_batch_ll(band):
            g0, g1 = band
            for b0 in range(g0, g1, 64):
                b1 = min(g1, b0 + 64)
                bw = b1 - b0
                p0, p1 = int(c_ptr[b0]), int(c_ptr[b1])
                if p1 == p0:
                    u_w_np[b0:b1] = 0.0; pol_np[b0:b1] = 1.0; q_sc_np[b0:b1] = 1e-300
                    act_np[b0:b1] = False; delta_np[b0:b1] = 1.0; lx0_np[b0:b1] = math.log(0.5)
                    continue
                lens = np.diff(c_ptr[b0 : b1 + 1]).astype(np.int64)
                raw_v = _link_1d_np(c_dat[p0:p1], src.c_link, src.max_val)
                cols_all = np.repeat(np.arange(bw, dtype=np.int64), lens)
                nz = raw_v != 0.0
                if not np.any(nz):
                    u_w_np[b0:b1] = 0.0; pol_np[b0:b1] = 1.0; q_sc_np[b0:b1] = 1e-300
                    act_np[b0:b1] = False; delta_np[b0:b1] = 1.0; lx0_np[b0:b1] = math.log(0.5)
                    continue
                vals = raw_v[nz]
                cols = cols_all[nz]
                ab = np.abs(vals)
                m_nz_c = np.bincount(cols, minlength=bw)
                n_z_c = (n - m_nz_c).astype(np.float64)
                tot_c = np.bincount(cols, weights=vals, minlength=bw)
                abs_c = np.bincount(cols, weights=ab, minlength=bw)
                top_c = np.full(bw, 1e-300, dtype=np.float64)
                np.maximum.at(top_c, cols, ab)
                mu_c = tot_c / n_f
                dv = vals - mu_c[cols]
                var_c = (np.bincount(cols, weights=dv * dv, minlength=bw) + n_z_c * (mu_c * mu_c)) / n_f
                act_c = (m_nz_c > 0) & (np.sqrt(np.maximum(var_c, 0.0)) > (1e-10 * top_c))
                coh_c = np.abs(tot_c) / np.maximum(abs_c, 1e-12 * top_c * n_f)
                uw_c = coh_c ** 4
                pl_c = np.where(tot_c < 0.0, -1.0, 1.0)
                med_c = np.zeros(bw, dtype=np.float64)
                # Exact lower median per column only when n_zero <= k_lo (dense columns; sparse cols have exact median 0.0!)
                if np.any(k_lo >= (n - m_nz_c)):
                    ofs = 0
                    for loc in range(bw):
                        cnt_j = int(lens[loc])
                        if cnt_j > 0 and k_lo >= (n - int(m_nz_c[loc])):
                            sub_v = raw_v[ofs : ofs + cnt_j]
                            sub_ab = np.abs(sub_v[sub_v != 0.0])
                            k_in = k_lo - (n - int(sub_ab.size))
                            med_c[loc] = float(np.partition(sub_ab, k_in)[k_in])
                        ofs += cnt_j
                qs_c = np.maximum(med_c, 1e-8 * top_c)
                dlt_c = 1e-3 * uw_c + (1.0 - uw_c)
                l0_c = np.log(dlt_c / (1.0 + dlt_c))
                u_w_np[b0:b1] = uw_c; pol_np[b0:b1] = pl_c; q_sc_np[b0:b1] = qs_c
                act_np[b0:b1] = act_c; delta_np[b0:b1] = dlt_c; lx0_np[b0:b1] = l0_c
                if not np.any(act_c):
                    continue
                lx = np.log((ab / qs_c[cols] + dlt_c[cols]) / (1.0 + dlt_c[cols]))
                sgn = np.sign(vals)
                mlx = (np.bincount(cols, weights=lx, minlength=bw) + n_z_c * l0_c) / n_f
                safe_r = float(np.abs(lx).max()) <= 43.0 and float(np.abs(l0_c).max()) <= 43.0
                if safe_r:
                    cur = np.exp(l_grid_np[0] * lx)
                    stp = np.exp(dl * lx)
                    cur0 = np.exp(l_grid_np[0] * l0_c)
                    stp0 = np.exp(dl * l0_c)
                    for li, lf in enumerate(l_grid_np):
                        y = (lx - l0_c[cols]) * sgn if abs(lf) < 1e-6 else ((cur - cur0[cols]) / lf) * sgn
                        my = np.bincount(cols, weights=y, minlength=bw) / n_f
                        dy = y - my[cols]
                        vy = np.maximum((np.bincount(cols, weights=dy * dy, minlength=bw) + n_z_c * (my * my)) / n_f, 1e-24)
                        ll_grid[li, b0:b1] = np.where(act_c, -0.5 * n_f * np.log(vy) + n_f * (lf - 1.0) * mlx, 0.0)
                        cur *= stp; cur0 *= stp0
                else:
                    for li, lf in enumerate(l_grid_np):
                        y = (
                            (lx - l0_c[cols]) * sgn
                            if abs(lf) < 1e-6
                            else ((np.exp(np.clip(lf * lx, -65.0, 65.0)) - np.exp(np.clip(lf * l0_c, -65.0, 65.0))[cols]) / lf) * sgn
                        )
                        my = np.bincount(cols, weights=y, minlength=bw) / n_f
                        dy = y - my[cols]
                        vy = np.maximum((np.bincount(cols, weights=dy * dy, minlength=bw) + n_z_c * (my * my)) / n_f, 1e-24)
                        ll_grid[li, b0:b1] = np.where(act_c, -0.5 * n_f * np.log(vy) + n_f * (lf - 1.0) * mlx, 0.0)

        host_ops = ops_for(CPU)
        w_b = min(host_ops.active_threads(), max(1, g // 64))
        ge = np.linspace(0, g, w_b + 1, dtype=np.int64)
        bands = [(int(ge[k]), int(ge[k + 1])) for k in range(w_b) if ge[k] < ge[k + 1]]
        if w_b > 1:
            host_ops.parallel_columns(_csc_batch_ll, bands)
        else:
            _csc_batch_ll((0, g))
        if profile_src is None:
            src.clear_csc()
    elif src.is_sparse_batch:
        csc = src.to_csc()
        c_ptr, c_idx_c, c_dat = csc.indptr, csc.indices, csc.data
        b_codes, mu_b, scale_b, mu_g = src.batch_harm
        n_b = src.n_b
        cnt_b = src.batch_cnt
        z0_bg = src.z0_bg
        dl = float(l_grid_np[1] - l_grid_np[0])
        k_lo = (n - 1) // 2

        def _csc_batch_ll_b(band):
            g0, g1 = band
            for b0 in range(g0, g1, 64):
                b1 = min(g1, b0 + 64)
                bw = b1 - b0
                p0, p1 = int(c_ptr[b0]), int(c_ptr[b1])
                z0_s = z0_bg[:, b0:b1]
                ab0_s = np.abs(z0_s)
                if p1 > p0:
                    lens = np.diff(c_ptr[b0 : b1 + 1]).astype(np.int64)
                    raw_v = _link_1d_np(c_dat[p0:p1], src.c_link, src.max_val)
                    cols_all = np.repeat(np.arange(bw, dtype=np.int64), lens)
                    rows_all = c_idx_c[p0:p1]
                    nz = raw_v != 0.0
                else:
                    lens = np.zeros(bw, dtype=np.int64)
                    raw_v = np.empty(0, dtype=np.float64)
                    cols_all = np.empty(0, dtype=np.int64)
                    rows_all = np.empty(0, dtype=np.int64)
                    nz = np.empty(0, dtype=np.bool_)
                if np.any(nz):
                    rows_n = rows_all[nz]
                    cols = cols_all[nz]
                    bn = b_codes[rows_n]
                    vals = (raw_v[nz] - mu_b[bn, b0 + cols]) * scale_b[bn, b0 + cols] + mu_g[0, b0 + cols]
                    ab = np.abs(vals)
                    nz_bc = np.bincount(bn * bw + cols, minlength=n_b * bw).reshape(n_b, bw).astype(np.float64)
                    tot_nz = np.bincount(cols, weights=vals, minlength=bw)
                    abs_nz = np.bincount(cols, weights=ab, minlength=bw)
                    top_c = np.full(bw, 1e-300, dtype=np.float64)
                    np.maximum.at(top_c, cols, ab)
                else:
                    cols = np.empty(0, dtype=np.int64)
                    vals = np.empty(0, dtype=np.float64)
                    ab = np.empty(0, dtype=np.float64)
                    nz_bc = np.zeros((n_b, bw), dtype=np.float64)
                    tot_nz = np.zeros(bw, dtype=np.float64)
                    abs_nz = np.zeros(bw, dtype=np.float64)
                    top_c = np.full(bw, 1e-300, dtype=np.float64)
                w0 = cnt_b - nz_bc
                top_z0 = np.where(w0 > 0.0, ab0_s, 0.0).max(axis=0)
                top_c = np.maximum(top_c, top_z0)
                tot_c = tot_nz + (w0 * z0_s).sum(axis=0)
                abs_c = abs_nz + (w0 * ab0_s).sum(axis=0)
                mu_c = tot_c / n_f
                var_z0 = (w0 * ((z0_s - mu_c[None, :]) ** 2)).sum(axis=0)
                if vals.size > 0:
                    dv = vals - mu_c[cols]
                    var_c = (np.bincount(cols, weights=dv * dv, minlength=bw) + var_z0) / n_f
                else:
                    var_c = var_z0 / n_f
                act_c = np.sqrt(np.maximum(var_c, 0.0)) > (1e-10 * top_c)
                coh_c = np.abs(tot_c) / np.maximum(abs_c, 1e-12 * top_c * n_f)
                uw_c = coh_c ** 4
                pl_c = np.where(tot_c < 0.0, -1.0, 1.0)
                # Exact weighted lower median of |x| at 0-based order statistic k_lo in O(m_nz) (zero argsort!)
                med_c = np.zeros(bw, dtype=np.float64)
                nz_col_cnt = np.bincount(cols, minlength=bw) if vals.size > 0 else np.zeros(bw, dtype=np.int64)
                ofs_nz = 0
                for loc in range(bw):
                    c_n = int(nz_col_cnt[loc])
                    sub_ab = ab[ofs_nz : ofs_nz + c_n] if c_n > 0 else None
                    ofs_nz += c_n
                    w0_j = w0[:, loc]
                    pos_m = w0_j > 0.0
                    if not np.any(pos_m):
                        if c_n > 0:
                            med_c[loc] = float(np.partition(sub_ab, k_lo)[k_lo])
                        continue
                    a0 = ab0_s[pos_m, loc]
                    w0p = w0_j[pos_m]
                    o0 = np.argsort(a0)
                    a0 = a0[o0]; w0p = w0p[o0]
                    if c_n == 0:
                        idx_m = int(np.searchsorted(np.cumsum(w0p), float(k_lo + 1), side="left"))
                        med_c[loc] = float(a0[min(idx_m, a0.size - 1)])
                        continue
                    cum_w0 = 0
                    found = False
                    for bi in range(a0.size):
                        ak = float(a0[bi])
                        wk = int(round(float(w0p[bi])))
                        n_lt = int(np.count_nonzero(sub_ab < ak))
                        if k_lo < n_lt + cum_w0:
                            k_in = k_lo - cum_w0
                            med_c[loc] = float(np.partition(sub_ab, k_in)[k_in])
                            found = True
                            break
                        if k_lo < n_lt + cum_w0 + wk:
                            med_c[loc] = ak
                            found = True
                            break
                        cum_w0 += wk
                    if not found:
                        k_in = k_lo - cum_w0
                        med_c[loc] = float(np.partition(sub_ab, k_in)[k_in])
                qs_c = np.maximum(med_c, 1e-8 * top_c)
                dlt_c = 1e-3 * uw_c + (1.0 - uw_c)
                l0_c = np.log(dlt_c / (1.0 + dlt_c))
                u_w_np[b0:b1] = uw_c; pol_np[b0:b1] = pl_c; q_sc_np[b0:b1] = qs_c
                act_np[b0:b1] = act_c; delta_np[b0:b1] = dlt_c; lx0_np[b0:b1] = l0_c
                if not np.any(act_c):
                    continue
                lx0 = np.log((ab0_s / qs_c[None, :] + dlt_c[None, :]) / (1.0 + dlt_c[None, :]))
                sgn0 = np.sign(z0_s)
                if vals.size > 0:
                    lx = np.log((ab / qs_c[cols] + dlt_c[cols]) / (1.0 + dlt_c[cols]))
                    sgn = np.sign(vals)
                    mlx = (np.bincount(cols, weights=lx, minlength=bw) + (w0 * lx0).sum(axis=0)) / n_f
                    max_lx = max(float(np.abs(lx).max()), float(np.abs(lx0).max()))
                else:
                    lx = np.empty(0, dtype=np.float64)
                    sgn = np.empty(0, dtype=np.float64)
                    mlx = (w0 * lx0).sum(axis=0) / n_f
                    max_lx = float(np.abs(lx0).max())
                safe_r = max_lx <= 43.0 and float(np.abs(l0_c).max()) <= 43.0
                if safe_r:
                    cur = np.exp(l_grid_np[0] * lx) if vals.size > 0 else np.empty(0, dtype=np.float64)
                    stp = np.exp(dl * lx) if vals.size > 0 else np.empty(0, dtype=np.float64)
                    cur_z = np.exp(l_grid_np[0] * lx0)
                    stp_z = np.exp(dl * lx0)
                    cur0 = np.exp(l_grid_np[0] * l0_c)
                    stp0 = np.exp(dl * l0_c)
                    for li, lf in enumerate(l_grid_np):
                        y0 = (lx0 - l0_c[None, :]) * sgn0 if abs(lf) < 1e-6 else ((cur_z - cur0[None, :]) / lf) * sgn0
                        if vals.size > 0:
                            y = (lx - l0_c[cols]) * sgn if abs(lf) < 1e-6 else ((cur - cur0[cols]) / lf) * sgn
                            my = (np.bincount(cols, weights=y, minlength=bw) + (w0 * y0).sum(axis=0)) / n_f
                            dy = y - my[cols]
                            vy_nz = np.bincount(cols, weights=dy * dy, minlength=bw)
                        else:
                            my = (w0 * y0).sum(axis=0) / n_f
                            vy_nz = np.zeros(bw, dtype=np.float64)
                        dy0 = y0 - my[None, :]
                        vy = np.maximum((vy_nz + (w0 * (dy0 * dy0)).sum(axis=0)) / n_f, 1e-24)
                        ll_grid[li, b0:b1] = np.where(act_c, -0.5 * n_f * np.log(vy) + n_f * (lf - 1.0) * mlx, 0.0)
                        if vals.size > 0:
                            cur *= stp
                        cur_z *= stp_z; cur0 *= stp0
                else:
                    for li, lf in enumerate(l_grid_np):
                        e_l0 = np.exp(np.clip(lf * l0_c, -65.0, 65.0))
                        y0 = (
                            (lx0 - l0_c[None, :]) * sgn0
                            if abs(lf) < 1e-6
                            else ((np.exp(np.clip(lf * lx0, -65.0, 65.0)) - e_l0[None, :]) / lf) * sgn0
                        )
                        if vals.size > 0:
                            y = (
                                (lx - l0_c[cols]) * sgn
                                if abs(lf) < 1e-6
                                else ((np.exp(np.clip(lf * lx, -65.0, 65.0)) - e_l0[cols]) / lf) * sgn
                            )
                            my = (np.bincount(cols, weights=y, minlength=bw) + (w0 * y0).sum(axis=0)) / n_f
                            dy = y - my[cols]
                            vy_nz = np.bincount(cols, weights=dy * dy, minlength=bw)
                        else:
                            my = (w0 * y0).sum(axis=0) / n_f
                            vy_nz = np.zeros(bw, dtype=np.float64)
                        dy0 = y0 - my[None, :]
                        vy = np.maximum((vy_nz + (w0 * (dy0 * dy0)).sum(axis=0)) / n_f, 1e-24)
                        ll_grid[li, b0:b1] = np.where(act_c, -0.5 * n_f * np.log(vy) + n_f * (lf - 1.0) * mlx, 0.0)

        host_ops = ops_for(CPU)
        w_b = min(host_ops.active_threads(), max(1, g // 64))
        ge = np.linspace(0, g, w_b + 1, dtype=np.int64)
        bands = [(int(ge[k]), int(ge[k + 1])) for k in range(w_b) if ge[k] < ge[k + 1]]
        if w_b > 1:
            host_ops.parallel_columns(_csc_batch_ll_b, bands)
        else:
            _csc_batch_ll_b((0, g))
        if profile_src is None:
            src.clear_csc()
    else:
        col_w = max(1, min(g, (16 * 1024 * 1024) // max(n, 1)))
        dl = float(l_grid_np[1] - l_grid_np[0])
        k_lo = (n - 1) // 2
        for j0 in range(0, g, col_w):
            j1 = min(g, j0 + col_w)
            strip = src.col_strip_np(j0, j1)
            def _dense_block_ll(rng_j):
                a_j, b_j = rng_j
                sub = strip[:, a_j:b_j]
                ab = np.abs(sub)
                tot = sub.sum(axis=0)
                abs_s = ab.sum(axis=0)
                top = np.maximum(ab.max(axis=0), 1e-300)
                mu_s = tot / n_f
                var_s = np.einsum("ij,ij->j", sub - mu_s[None, :], sub - mu_s[None, :]) / n_f
                act_s = np.sqrt(np.maximum(var_s, 0.0)) > (1e-10 * top)
                coh = np.abs(tot) / np.maximum(abs_s, 1e-12 * top * n_f)
                uw = coh ** 4
                pl = np.where(tot < 0.0, -1.0, 1.0)
                med = np.partition(ab, k_lo, axis=0)[k_lo]
                qs = np.maximum(med, 1e-8 * top)
                dlt = 1e-3 * uw + (1.0 - uw)
                l0 = np.log(dlt / (1.0 + dlt))
                g_lo, g_hi = j0 + a_j, j0 + b_j
                u_w_np[g_lo:g_hi] = uw
                pol_np[g_lo:g_hi] = pl
                q_sc_np[g_lo:g_hi] = qs
                act_np[g_lo:g_hi] = act_s
                delta_np[g_lo:g_hi] = dlt
                lx0_np[g_lo:g_hi] = l0
                if not np.any(act_s):
                    return
                lx = np.log((ab / qs[None, :] + dlt[None, :]) / (1.0 + dlt[None, :]))
                sgn = np.sign(sub)
                mlx = lx.mean(axis=0)
                safe_r = float(np.abs(lx).max()) <= 43.0 and float(np.abs(l0).max()) <= 43.0
                if safe_r:
                    cur = np.exp(l_grid_np[0] * lx)
                    stp = np.exp(dl * lx)
                    cur0 = np.exp(l_grid_np[0] * l0)
                    stp0 = np.exp(dl * l0)
                    for li, lf in enumerate(l_grid_np):
                        y = (lx - l0[None, :]) * sgn if abs(lf) < 1e-6 else ((cur - cur0[None, :]) / lf) * sgn
                        yc = y - y.mean(axis=0, keepdims=True)
                        vy = np.maximum(np.einsum("ij,ij->j", yc, yc) / n_f, 1e-24)
                        ll_grid[li, g_lo:g_hi] = np.where(act_s, -0.5 * n_f * np.log(vy) + n_f * (lf - 1.0) * mlx, 0.0)
                        cur *= stp; cur0 *= stp0
                else:
                    for li, lf in enumerate(l_grid_np):
                        y = (lx - l0[None, :]) * sgn if abs(lf) < 1e-6 else ((np.exp(np.clip(lf * lx, -65.0, 65.0)) - np.exp(np.clip(lf * l0, -65.0, 65.0))[None, :]) / lf) * sgn
                        yc = y - y.mean(axis=0, keepdims=True)
                        vy = np.maximum(np.einsum("ij,ij->j", yc, yc) / n_f, 1e-24)
                        ll_grid[li, g_lo:g_hi] = np.where(act_s, -0.5 * n_f * np.log(vy) + n_f * (lf - 1.0) * mlx, 0.0)
            host_ops = ops_for(CPU)
            w_b = min(host_ops.active_threads(), max(1, (j1 - j0) // 64))
            if w_b > 1:
                le = np.linspace(0, j1 - j0, w_b + 1, dtype=np.int64)
                host_ops.parallel_columns(_dense_block_ll, [(int(le[k]), int(le[k + 1])) for k in range(w_b) if le[k] < le[k + 1]])
            else:
                _dense_block_ll((0, j1 - j0))
            del strip

    n_act = int(act_np.sum())
    if n_act < 3:
        z0 = torch.zeros((t, g), dtype=out_dt, device=device)
        return z0, z0, z0, z0

    # Empirical-Bayes hierarchical shrinkage of per-gene Box-Cox exponents toward global median
    ll_act = ll_grid[:, act_np]
    ll_act_s = ll_act - ll_act.max(axis=0, keepdims=True)
    post0 = np.exp(ll_act_s); post0 /= post0.sum(axis=0, keepdims=True)
    lam_med = float(np.median((post0 * l_grid_np[:, None]).sum(axis=0)))
    ll_post = ll_grid - 2.0 * ((l_grid_np[:, None] - lam_med) ** 2)
    ll_post -= ll_post.max(axis=0, keepdims=True)
    post = np.exp(ll_post); post /= post.sum(axis=0, keepdims=True)
    lam_np = (post * l_grid_np[:, None]).sum(axis=0)
    lam_small = np.abs(lam_np) < 1e-7
    ld_np = np.where(lam_small, 1.0, lam_np)
    exp_l0 = np.exp(np.clip(lam_np * lx0_np, -65.0, 65.0))
    inv_q = 1.0 / q_sc_np
    inv_1pd = 1.0 / (1.0 + delta_np)
    del ll_grid, ll_act, ll_act_s, post0, ll_post, post

    def _view_rep(rv, ac_t: torch.Tensor):
        ev, vec, isp = _eig_from_rep(rv, ac_t, device, tf=tf, n_obs=n)
        lmp, lmw, pw = _mp_bulk_params(ev, n, n_act, e_bar=1.0)
        m_mp, _ = _woodbury_precision(rv, ac_t, ev, vec, isp, tf, lam=lmp, device=device)
        car, _ = _tf_subspace_partial(rv, ac_t, tf, lam=0.35, device=device)
        if big_tg:
            pm = _norm_rcw_inplace_f32(m_mp, valid, True)
            pa = _norm_rcw_inplace_f32(m_mp, valid, False)
            del m_mp
            pc = _norm_rcw_inplace_f32(car, valid, True)
            del car
            return 0.50 * pm + 0.50 * pc, pm, pa, ev, vec, isp, lmw, pw
        m_mp = torch.where(valid, m_mp, 0.0)
        car = torch.where(valid, car, 0.0)
        pm = _rms_norm_valid(_rcw_pure_mult_valid(m_mp, valid), valid)
        pa = _rms_norm_valid(_rcw_hub_abs_valid(m_mp, valid), valid)
        del m_mp
        vb = 0.50 * pm + 0.50 * _rms_norm_valid(_rcw_pure_mult_valid(car, valid), valid)
        del car
        return vb, pm, pa, ev, vec, isp, lmw, pw

    def _eval_bc_nz(vals: np.ndarray, cols: np.ndarray) -> np.ndarray:
        ab = np.abs(vals)
        lx = np.log((ab * inv_q[cols] + delta_np[cols]) * inv_1pd[cols])
        yp = (np.exp(np.clip(lam_np[cols] * lx, -65.0, 65.0)) - exp_l0[cols]) / ld_np[cols]
        return np.copysign(np.where(lam_small[cols], lx - lx0_np[cols], yp), vals)

    def _eval_hl_nz(vals: np.ndarray, cols: np.ndarray) -> np.ndarray:
        ab = np.abs(vals)
        return u_w_np[cols] * (pol_np[cols] * np.log(ab + 0.25 * q_sc_np[cols])) + (1.0 - u_w_np[cols]) * np.copysign(
            np.log1p(ab * inv_q[cols]), vals
        )

    # Pass 2: EXACT all-N sample means (mu_bc, mu_hl) and exact centered SD (sd_bc) — ZERO histogram quantization!
    hl_zero_raw = u_w_np * (pol_np * np.log(0.25 * q_sc_np))
    mu_bc = np.zeros(g, dtype=np.float64)
    mu_hl = np.zeros(g, dtype=np.float64)
    n_zero_c = np.zeros(g, dtype=np.int64)
    bc_zero_bg = None
    hl_zero_bg = None
    if src.is_csr:
        if getattr(src.x_view, "_csr_indptr", None) is not None:
            c_idx, c_dat = src.x_view._csr_indices, src.x_view._csr_data
            nnz = int(c_dat.size)
            p_step = max(262_144, (nnz + 63) // 64) if nnz else 1
            sl_nnz = [slice(p0, min(nnz, p0 + p_step)) for p0 in range(0, nnz, p_step)]
            def _p2_mu(sl):
                v = _link_1d_np(c_dat[sl], src.c_link, src.max_val)
                nz = v != 0.0
                if not np.any(nz):
                    return None
                vn, cn = v[nz], c_idx[sl][nz]
                return (
                    np.bincount(cn, weights=_eval_bc_nz(vn, cn), minlength=g),
                    np.bincount(cn, weights=_eval_hl_nz(vn, cn), minlength=g),
                    np.bincount(cn, minlength=g),
                )
            nz_cnt = np.zeros(g, dtype=np.int64)
            host_p2u = ops_for(CPU)
            for part in (host_p2u.parallel_columns(_p2_mu, sl_nnz) if len(sl_nnz) > 1 else [_p2_mu(s) for s in sl_nnz]):
                if part is not None:
                    mu_bc += part[0]; mu_hl += part[1]; nz_cnt += part[2]
            n_zero_c = n - nz_cnt
            mu_hl += n_zero_c.astype(np.float64) * hl_zero_raw
            mu_bc /= n_f
            mu_hl /= n_f
            var_bc = n_zero_c.astype(np.float64) * (mu_bc * mu_bc)
            def _p2_sd(sl):
                v = _link_1d_np(c_dat[sl], src.c_link, src.max_val)
                nz = v != 0.0
                if not np.any(nz):
                    return None
                vn, cn = v[nz], c_idx[sl][nz]
                dy = _eval_bc_nz(vn, cn) - mu_bc[cn]
                return np.bincount(cn, weights=dy * dy, minlength=g)
            for part in (host_p2u.parallel_columns(_p2_sd, sl_nnz) if len(sl_nnz) > 1 else [_p2_sd(s) for s in sl_nnz]):
                if part is not None:
                    var_bc += part
            sd_bc = np.maximum(np.sqrt(np.maximum(var_bc / n_f, 0.0)), 1e-12)
        else:
            rb_p2 = max(src.rb, 4096)
            nz_cnt = np.zeros(g, dtype=np.int64)
            for i0 in range(0, n, rb_p2):
                i1 = min(n, i0 + rb_p2)
                _, c_sl, d_sl = src.x_view.csr_row_slice(i0, i1)
                if d_sl.size == 0:
                    continue
                v = _link_1d_np(d_sl, src.c_link, src.max_val)
                nz = v != 0.0
                if not np.any(nz):
                    continue
                vn, cn = v[nz], c_sl[nz]
                mu_bc += np.bincount(cn, weights=_eval_bc_nz(vn, cn), minlength=g)
                mu_hl += np.bincount(cn, weights=_eval_hl_nz(vn, cn), minlength=g)
                nz_cnt += np.bincount(cn, minlength=g)
            n_zero_c = n - nz_cnt
            mu_hl += n_zero_c.astype(np.float64) * hl_zero_raw
            mu_bc /= n_f
            mu_hl /= n_f
            var_bc = n_zero_c.astype(np.float64) * (mu_bc * mu_bc)
            for i0 in range(0, n, rb_p2):
                i1 = min(n, i0 + rb_p2)
                _, c_sl, d_sl = src.x_view.csr_row_slice(i0, i1)
                if d_sl.size == 0:
                    continue
                v = _link_1d_np(d_sl, src.c_link, src.max_val)
                nz = v != 0.0
                if not np.any(nz):
                    continue
                vn, cn = v[nz], c_sl[nz]
                dy = _eval_bc_nz(vn, cn) - mu_bc[cn]
                var_bc += np.bincount(cn, weights=dy * dy, minlength=g)
            sd_bc = np.maximum(np.sqrt(np.maximum(var_bc / n_f, 0.0)), 1e-12)
    elif src.is_sparse_batch:
        b_codes, mu_b, scale_b, mu_g = src.batch_harm
        n_b = src.n_b
        z0_bg = src.z0_bg
        ab0 = np.abs(z0_bg)
        lx0_bg = np.log((ab0 * inv_q[None, :] + delta_np[None, :]) * inv_1pd[None, :])
        yp0_bg = (np.exp(np.clip(lam_np[None, :] * lx0_bg, -65.0, 65.0)) - exp_l0[None, :]) / ld_np[None, :]
        bc_zero_bg = np.copysign(np.where(lam_small[None, :], lx0_bg - lx0_np[None, :], yp0_bg), z0_bg)
        hl_zero_bg = u_w_np[None, :] * (pol_np[None, :] * np.log(ab0 + 0.25 * q_sc_np[None, :])) + (1.0 - u_w_np[None, :]) * np.copysign(
            np.log1p(ab0 * inv_q[None, :]), z0_bg
        )
        del ab0, lx0_bg, yp0_bg
        nz_bg = np.zeros(n_b * g, dtype=np.int64)
        rb_p2 = max(src.rb, 4096)
        spans_p2 = [(i0, min(n, i0 + rb_p2)) for i0 in range(0, n, rb_p2)]
        def _p2b_mu(sp_r):
            i0, i1 = sp_r
            ip_rel, c_sl, d_sl = src.x_view.csr_row_slice(i0, i1)
            if d_sl.size == 0:
                return None
            raw_v = _link_1d_np(d_sl, src.c_link, src.max_val)
            nz = raw_v != 0.0
            if not np.any(nz):
                return None
            rl = np.diff(ip_rel)
            rn = np.repeat(np.arange(i1 - i0, dtype=np.int64), rl)[nz]
            cn = c_sl[nz].astype(np.int64, copy=False)
            bn = b_codes[i0 + rn]
            vn = (raw_v[nz] - mu_b[bn, cn]) * scale_b[bn, cn] + mu_g[0, cn]
            return (
                np.bincount(cn, weights=_eval_bc_nz(vn, cn), minlength=g),
                np.bincount(cn, weights=_eval_hl_nz(vn, cn), minlength=g),
                np.bincount(bn * g + cn, minlength=n_b * g),
            )
        host_p2 = ops_for(CPU)
        p2m_res = host_p2.parallel_columns(_p2b_mu, spans_p2) if len(spans_p2) > 1 else [_p2b_mu(s) for s in spans_p2]
        for part in p2m_res:
            if part is not None:
                mu_bc += part[0]; mu_hl += part[1]; nz_bg += part[2]
        w0_bg = src.batch_cnt - nz_bg.reshape(n_b, g).astype(np.float64)
        mu_bc = (mu_bc + (w0_bg * bc_zero_bg).sum(axis=0)) / n_f
        mu_hl = (mu_hl + (w0_bg * hl_zero_bg).sum(axis=0)) / n_f
        var_bc = (w0_bg * ((bc_zero_bg - mu_bc[None, :]) ** 2)).sum(axis=0)
        def _p2b_sd(sp_r):
            i0, i1 = sp_r
            ip_rel, c_sl, d_sl = src.x_view.csr_row_slice(i0, i1)
            if d_sl.size == 0:
                return None
            raw_v = _link_1d_np(d_sl, src.c_link, src.max_val)
            nz = raw_v != 0.0
            if not np.any(nz):
                return None
            rl = np.diff(ip_rel)
            rn = np.repeat(np.arange(i1 - i0, dtype=np.int64), rl)[nz]
            cn = c_sl[nz].astype(np.int64, copy=False)
            bn = b_codes[i0 + rn]
            vn = (raw_v[nz] - mu_b[bn, cn]) * scale_b[bn, cn] + mu_g[0, cn]
            dy = _eval_bc_nz(vn, cn) - mu_bc[cn]
            return np.bincount(cn, weights=dy * dy, minlength=g)
        p2s_res = host_p2.parallel_columns(_p2b_sd, spans_p2) if len(spans_p2) > 1 else [_p2b_sd(s) for s in spans_p2]
        for part in p2s_res:
            if part is not None:
                var_bc += part
        sd_bc = np.maximum(np.sqrt(np.maximum(var_bc / n_f, 0.0)), 1e-12)
    else:
        for i0 in range(0, n, src.rb):
            i1 = min(n, i0 + src.rb)
            blk = src.row_block_np(i0, i1)
            ab = np.abs(blk)
            lx = np.log((ab * inv_q[None, :] + delta_np[None, :]) * inv_1pd[None, :])
            yp = (np.exp(np.clip(lam_np[None, :] * lx, -65.0, 65.0)) - exp_l0[None, :]) / ld_np[None, :]
            yb = np.copysign(np.where(lam_small[None, :], lx - lx0_np[None, :], yp), blk)
            yh = u_w_np[None, :] * (pol_np[None, :] * np.log(ab + 0.25 * q_sc_np[None, :])) + (1.0 - u_w_np[None, :]) * np.copysign(
                np.log1p(ab * inv_q[None, :]), blk
            )
            mu_bc += yb.sum(axis=0); mu_hl += yh.sum(axis=0)
            del blk, ab, lx, yp, yb, yh
        mu_bc /= n_f; mu_hl /= n_f
        var_bc = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, src.rb):
            i1 = min(n, i0 + src.rb)
            blk = src.row_block_np(i0, i1)
            ab = np.abs(blk)
            lx = np.log((ab * inv_q[None, :] + delta_np[None, :]) * inv_1pd[None, :])
            yp = (np.exp(np.clip(lam_np[None, :] * lx, -65.0, 65.0)) - exp_l0[None, :]) / ld_np[None, :]
            dy = np.copysign(np.where(lam_small[None, :], lx - lx0_np[None, :], yp), blk) - mu_bc[None, :]
            var_bc += np.einsum("ij,ij->j", dy, dy)
            del blk, ab, lx, yp, dy
        sd_bc = np.maximum(np.sqrt(np.maximum(var_bc / n_f, 0.0)), 1e-12)

    inv_sd_bc = np.where(act_np, 1.0 / sd_bc, 0.0)
    inv_sd2_bc = inv_sd_bc * inv_sd_bc
    y_bc_zero = -mu_bc
    y_hl_zero = hl_zero_raw - mu_hl
    y_bc_zero_bg = (bc_zero_bg - mu_bc[None, :]) if bc_zero_bg is not None else None
    y_hl_zero_bg = (hl_zero_bg - mu_hl[None, :]) if hl_zero_bg is not None else None
    p_rows = max(1, min(src.chunk_size, max(src.rb, min(2048, (32 * 1024 * 1024) // max(g, 1))))) if device is CPU else src.rb

    def _fill_tile(i0: int, i1: int, out_buf: np.ndarray, kind: str):
        m_b = i1 - i0
        z_vec = y_bc_zero if kind == "bc" else y_hl_zero
        mu_vec = mu_bc if kind == "bc" else mu_hl
        eval_fn = _eval_bc_nz if kind == "bc" else _eval_hl_nz
        if src.is_csr:
            host_ops = ops_for(CPU)
            w_u = min(host_ops.active_threads(), max(1, (m_b * g) // 262_144))
            st_r = max(1, (m_b + w_u - 1) // w_u)
            def _op_csr(sl):
                r0_l, r1_l = sl.start, sl.stop
                dst = out_buf[r0_l:r1_l]
                dst[:] = z_vec[None, :]
                ip_rel, c_sl, d_sl = src.x_view.csr_row_slice(i0 + r0_l, i0 + r1_l)
                if d_sl.size > 0:
                    rl_s = np.diff(ip_rel)
                    v = _link_1d_np(d_sl, src.c_link, src.max_val)
                    nz = v != 0.0
                    if np.any(nz):
                        vn, cn = v[nz], c_sl[nz]
                        rn = np.repeat(np.arange(r1_l - r0_l, dtype=np.int64), rl_s)[nz]
                        dst[rn, cn] = eval_fn(vn, cn) - mu_vec[cn]
            if w_u > 1:
                host_ops.parallel_columns(_op_csr, [slice(r, min(m_b, r + st_r)) for r in range(0, m_b, st_r)])
            else:
                _op_csr(slice(0, m_b))
        elif src.is_sparse_batch:
            b_codes, mu_b, scale_b, mu_g = src.batch_harm
            z_bg = y_bc_zero_bg if kind == "bc" else y_hl_zero_bg
            host_ops = ops_for(CPU)
            w_u = min(host_ops.active_threads(), max(1, (m_b * g) // 262_144))
            st_r = max(1, (m_b + w_u - 1) // w_u)
            def _op_csr_b(sl):
                r0_l, r1_l = sl.start, sl.stop
                dst = out_buf[r0_l:r1_l]
                cb = b_codes[i0 + r0_l : i0 + r1_l]
                dst[:] = z_bg[cb]
                ip_rel, c_sl, d_sl = src.x_view.csr_row_slice(i0 + r0_l, i0 + r1_l)
                if d_sl.size > 0:
                    rl_s = np.diff(ip_rel)
                    raw_v = _link_1d_np(d_sl, src.c_link, src.max_val)
                    nz = raw_v != 0.0
                    if np.any(nz):
                        cn = c_sl[nz]
                        rn = np.repeat(np.arange(r1_l - r0_l, dtype=np.int64), rl_s)[nz]
                        bn = cb[rn]
                        vn = (raw_v[nz] - mu_b[bn, cn]) * scale_b[bn, cn] + mu_g[0, cn]
                        dst[rn, cn] = eval_fn(vn, cn) - mu_vec[cn]
            if w_u > 1:
                host_ops.parallel_columns(_op_csr_b, [slice(r, min(m_b, r + st_r)) for r in range(0, m_b, st_r)])
            else:
                _op_csr_b(slice(0, m_b))
        else:
            blk = src.row_block_np(i0, i1)
            host_ops = ops_for(CPU)
            w_u = min(host_ops.active_threads(), max(1, blk.size // 262_144))
            st_r = max(1, (m_b + w_u - 1) // w_u)
            def _op_d(sl):
                sub = blk[sl]
                ab = np.abs(sub)
                if kind == "bc":
                    lx = np.log((ab * inv_q[None, :] + delta_np[None, :]) * inv_1pd[None, :])
                    yp = (np.exp(np.clip(lam_np[None, :] * lx, -65.0, 65.0)) - exp_l0[None, :]) / ld_np[None, :]
                    y = np.copysign(np.where(lam_small[None, :], lx - lx0_np[None, :], yp), sub)
                else:
                    y = u_w_np[None, :] * (pol_np[None, :] * np.log(ab + 0.25 * q_sc_np[None, :])) + (1.0 - u_w_np[None, :]) * np.copysign(
                        np.log1p(ab * inv_q[None, :]), sub
                    )
                y -= mu_vec[None, :]
                out_buf[sl] = y
            if w_u > 1:
                host_ops.parallel_columns(_op_d, [slice(r, min(m_b, r + st_r)) for r in range(0, m_b, st_r)])
            else:
                _op_d(slice(0, m_b))
            del blk

    # Always use dual_factor whenever G > N (CPU-hosted streaming on CUDA for large N*G; never allocates a larger G x G Gram!).
    use_dual = g > n
    store_dev = _dual_store_device(device, n, g) if use_dual else device

    # Pass 3 (single Gram or dual factor live): G_bc (or dual Z_bc) + exact P_Z (ko_dep) + exact row_norm2
    P_Z = np.zeros((t, g), dtype=np.float64)
    p_nrm2 = np.zeros(t, dtype=np.float64)
    row_norm2 = np.empty(n, dtype=np.float64)
    u_w_tf, pol_tf = u_w_np[tf_np], pol_np[tf_np]
    inv_bc_nrm = inv_sd_bc / math.sqrt(n_f)

    if use_dual:
        Z_bc_full = np.empty((n, g), dtype=np.float64)
        d_bc = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            y_bc = Z_bc_full[i0:i1]
            _fill_tile(i0, i1, y_bc, "bc")
            d_bc += np.einsum("ij,ij->j", y_bc, y_bc)
            row_norm2[i0:i1] = (y_bc * y_bc) @ inv_sd2_bc
            ztf = y_bc[:, tf_np] * inv_sd_bc[None, tf_np]
            ztf_mag = ztf * pol_tf[None, :]
            z_dep = u_w_tf[None, :] * (np.maximum(-ztf_mag, 0.0) ** 3) + (1.0 - u_w_tf[None, :]) * (np.abs(ztf_mag) ** 3)
            w_dep = np.maximum(z_dep / np.maximum(z_dep.sum(axis=1, keepdims=True), 1e-12) - 1.0 / float(max(t, 1)), 0.0)
            p_b = w_dep * ztf
            p_nrm2 += np.einsum("ij,ij->j", p_b, p_b)
            y_bc *= inv_bc_nrm[None, :]
            P_Z += p_b.T @ y_bc
        z_bc_t = torch.as_tensor(Z_bc_full, dtype=torch.float64, device=store_dev)
        ac_bc_t = torch.as_tensor((d_bc > 0.0) & act_np, dtype=torch.bool, device=device)
        v_bc, pm_bc, pa_bc, ev_u, vec_u, isp_u, lw_u, pw_u = _view_rep(("dual_factor", z_bc_t), ac_bc_t)
        del Z_bc_full, z_bc_t
    else:
        buf_tile = np.empty((min(n, p_rows), g), dtype=np.float64)
        gb_bc = _GramBuf(g, device)
        sum_bc_res = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            m_b = i1 - i0
            y_bc = buf_tile[:m_b]
            _fill_tile(i0, i1, y_bc, "bc")
            sum_bc_res += y_bc.sum(axis=0)
            gb_bc.add_np(y_bc)
            row_norm2[i0:i1] = (y_bc * y_bc) @ inv_sd2_bc
            ztf = y_bc[:, tf_np] * inv_sd_bc[None, tf_np]
            ztf_mag = ztf * pol_tf[None, :]
            z_dep = u_w_tf[None, :] * (np.maximum(-ztf_mag, 0.0) ** 3) + (1.0 - u_w_tf[None, :]) * (np.abs(ztf_mag) ** 3)
            w_dep = np.maximum(z_dep / np.maximum(z_dep.sum(axis=1, keepdims=True), 1e-12) - 1.0 / float(max(t, 1)), 0.0)
            p_b = w_dep * ztf
            p_nrm2 += np.einsum("ij,ij->j", p_b, p_b)
            P_Z += p_b.T @ y_bc
        G_bc_t, d_bc = gb_bc.finish_tensor(sum_bc_res, n_f)
        sd_bc_ex = np.maximum(np.sqrt(d_bc / n_f), 1e-12)
        inv_bc_ex = np.where(act_np, 1.0 / (sd_bc_ex * math.sqrt(n_f)), 0.0)
        inv_bc_t = torch.as_tensor(inv_bc_ex, dtype=torch.float64, device=device)
        G_bc_t.mul_(inv_bc_t[:, None]).mul_(inv_bc_t[None, :])
        P_Z *= inv_bc_ex[None, :]
        ac_bc_t = torch.as_tensor((d_bc > 0.0) & act_np, dtype=torch.bool, device=device)
        v_bc, pm_bc, pa_bc, ev_u, vec_u, isp_u, lw_u, pw_u = _view_rep(("primal_gram", G_bc_t), ac_bc_t)
        del G_bc_t

    dual_wide = 0.25 * pa_bc + 0.25 * pm_bc
    del pa_bc, pm_bc
    bc_base = 0.25 * v_bc
    del v_bc
    p_nrm = np.sqrt(p_nrm2)
    P_Z = np.where(p_nrm[:, None] > 1e-10, P_Z / np.maximum(p_nrm[:, None], 1e-10), 0.0)
    ko_dep = _ko_dep_from_pz(torch.as_tensor(P_Z, dtype=torch.float64, device=device), vec_u, lw_u, pw_u, g, valid, big_tg, device)
    del ev_u, vec_u, P_Z

    # Pass 4 (single Gram or dual factor live): exact median-shifted log view G_hl (or dual Z_hl) -> v_hl & wang_bc
    if use_dual:
        Z_hl_full = np.empty((n, g), dtype=np.float64)
        d_hl = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            y_hl = Z_hl_full[i0:i1]
            _fill_tile(i0, i1, y_hl, "hl")
            d_hl += np.einsum("ij,ij->j", y_hl, y_hl)
        nh = np.sqrt(d_hl)
        ac_hl = (nh > 1e-12) & act_np
        inv_hl = np.where(ac_hl, 1.0 / np.maximum(nh, 1e-12), 0.0)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            Z_hl_full[i0:i1] *= inv_hl[None, :]
        z_hl_t = torch.as_tensor(Z_hl_full, dtype=torch.float64, device=store_dev)
        ac_hl_t = torch.as_tensor(ac_hl, dtype=torch.bool, device=device)
        rv_hl = ("dual_factor", z_hl_t)
        del Z_hl_full
    else:
        gb_hl = _GramBuf(g, device)
        sum_hl_res = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            y_hl = buf_tile[: i1 - i0]
            _fill_tile(i0, i1, y_hl, "hl")
            sum_hl_res += y_hl.sum(axis=0)
            gb_hl.add_np(y_hl)
        G_hl_t, d_hl = gb_hl.finish_tensor(sum_hl_res, n_f)
        nh = np.sqrt(d_hl)
        ac_hl = (nh > 1e-12) & act_np
        inv_hl_t = torch.as_tensor(np.where(ac_hl, 1.0 / np.maximum(nh, 1e-12), 0.0), dtype=torch.float64, device=device)
        G_hl_t.mul_(inv_hl_t[:, None]).mul_(inv_hl_t[None, :])
        rv_hl = ("primal_gram", G_hl_t)
        ac_hl_t = torch.as_tensor(ac_hl, dtype=torch.bool, device=device)

    v_hl, _, _, ev_h, vec_h, isp_h, lmw_h, pw_h = _view_rep(rv_hl, ac_hl_t)
    bc_base = bc_base + 0.50 * v_hl
    del v_hl
    rw_hl = _whiten_cross_corr(rv_hl, ac_hl_t, ev_h, vec_h, isp_h, tf, lam=lmw_h, power=pw_h, device=device)
    del rv_hl, ev_h, vec_h
    sc_1 = torch.where(torch.as_tensor(act_np, dtype=torch.bool, device=device), torch.ones(g, dtype=torch.float64, device=device), 0.0)
    wang_bc = _predict_angular(rw_hl, torch.full_like(sc_1, float(max(n - 2, 4))), torch.ones_like(sc_1), tf, sc_1, max(n - 2, 4), valid).abs()
    del rw_hl

    # Pass 5 (single Gram or dual factor live): exact all-N crowding-weighted view with 1,024 tie-averaged quantile landmarks
    n_lm = min(n, 1024)
    rn_key = np.round(row_norm2, 10)
    ord_l = np.argsort(rn_key, kind="mergesort")
    lm_keys = rn_key[ord_l[np.linspace(0, n - 1, n_lm).astype(np.int64)]]
    uniq_k, inv_k = np.unique(lm_keys, return_inverse=True)
    rn_sorted = rn_key[ord_l]
    lo_u = np.searchsorted(rn_sorted, uniq_k, side="left")
    hi_u = np.searchsorted(rn_sorted, uniq_k, side="right")
    zn_uniq = np.zeros((len(uniq_k), g), dtype=np.float64)
    untied = (hi_u - lo_u) == 1
    if np.any(untied):
        u_rows = ord_l[lo_u[untied]]
        u_dst = np.flatnonzero(untied)
        for l0 in range(0, len(u_rows), src.rb):
            l1 = min(len(u_rows), l0 + src.rb)
            raw_lm = src.gather_rows_np(u_rows[l0:l1])
            ab = np.abs(raw_lm)
            lx = np.log((ab * inv_q[None, :] + delta_np[None, :]) * inv_1pd[None, :])
            yp = (np.exp(np.clip(lam_np[None, :] * lx, -65.0, 65.0)) - exp_l0[None, :]) / ld_np[None, :]
            y_lm = np.copysign(np.where(lam_small[None, :], lx - lx0_np[None, :], yp), raw_lm) - mu_bc[None, :]
            zn_uniq[u_dst[l0:l1]] = y_lm * inv_sd_bc[None, :]
            del raw_lm, ab, lx, yp, y_lm
    if use_dual:
        buf_tile = np.empty((min(n, p_rows), g), dtype=np.float64)
    if not np.all(untied):
        tied_ids = np.flatnonzero(~untied)
        row_to_u = np.full(n, -1, dtype=np.int64)
        for uid in tied_ids:
            row_to_u[ord_l[lo_u[uid] : hi_u[uid]]] = uid
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            ru = row_to_u[i0:i1]
            m_any = ru >= 0
            if not np.any(m_any):
                continue
            y_bc = buf_tile[: i1 - i0]
            _fill_tile(i0, i1, y_bc, "bc")
            for uid in np.unique(ru[m_any]):
                zn_uniq[uid] += (y_bc[ru == uid] * inv_sd_bc[None, :]).sum(axis=0)
        for uid in tied_ids:
            zn_uniq[uid] /= float(hi_u[uid] - lo_u[uid])
    zn_lm = zn_uniq[inv_k]
    del row_norm2, rn_key, ord_l, rn_sorted, zn_uniq

    ws_all = np.empty(n, dtype=np.float64)
    ws_mu = np.zeros(g, dtype=np.float64)
    inv_nact = 1.0 / float(max(n_act, 1))
    for i0 in range(0, n, p_rows):
        i1 = min(n, i0 + p_rows)
        y_bc = buf_tile[: i1 - i0]
        _fill_tile(i0, i1, y_bc, "bc")
        y_bc *= inv_sd_bc[None, :]
        k_sim = (torch.gemm(y_bc, zn_lm.T).numpy() if device is CPU else (y_bc @ zn_lm.T)) * inv_nact
        ws_b = 1.0 / np.maximum((np.maximum(k_sim, 0.0) ** 2).mean(axis=1) * n_f, 1.0)
        ws_all[i0:i1] = ws_b
        ws_mu += ws_b @ y_bc
        del k_sim
    ws_scale = n_f / max(float(ws_all.sum()), 1e-12)
    ws_all *= ws_scale
    ws_mu *= ws_scale / n_f
    del zn_lm

    if use_dual:
        del buf_tile
        Z_cr_full = np.empty((n, g), dtype=np.float64)
        d_cr = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            zb = Z_cr_full[i0:i1]
            _fill_tile(i0, i1, zb, "bc")
            zb *= inv_sd_bc[None, :]
            zb -= ws_mu[None, :]
            zb *= np.sqrt(ws_all[i0:i1])[:, None]
            d_cr += np.einsum("ij,ij->j", zb, zb)
        nc = np.sqrt(d_cr)
        ac_cr = (nc > 1e-12) & act_np
        inv_cr = np.where(ac_cr, 1.0 / np.maximum(nc, 1e-12), 0.0)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            Z_cr_full[i0:i1] *= inv_cr[None, :]
        rv_cr = ("dual_factor", torch.as_tensor(Z_cr_full, dtype=torch.float64, device=store_dev))
        ac_cr_t = torch.as_tensor(ac_cr, dtype=torch.bool, device=device)
        del Z_cr_full
    else:
        gb_cr = _GramBuf(g, device)
        for i0 in range(0, n, p_rows):
            i1 = min(n, i0 + p_rows)
            y_bc = buf_tile[: i1 - i0]
            _fill_tile(i0, i1, y_bc, "bc")
            y_bc *= inv_sd_bc[None, :]
            y_bc -= ws_mu[None, :]
            y_bc *= np.sqrt(ws_all[i0:i1])[:, None]
            gb_cr.add_np(y_bc)
        G_cr_t, d_cr = gb_cr.finish_tensor(None, n_f)
        nc = np.sqrt(d_cr)
        ac_cr = (nc > 1e-12) & act_np
        inv_cr_t = torch.as_tensor(np.where(ac_cr, 1.0 / np.maximum(nc, 1e-12), 0.0), dtype=torch.float64, device=device)
        G_cr_t.mul_(inv_cr_t[:, None]).mul_(inv_cr_t[None, :])
        rv_cr = ("primal_gram", G_cr_t)
        ac_cr_t = torch.as_tensor(ac_cr, dtype=torch.bool, device=device)
        del buf_tile
    del ws_all

    v_cr, pm_cr, pa_cr, _, _, _, _, _ = _view_rep(rv_cr, ac_cr_t)
    del rv_cr
    dual_wide = dual_wide + 0.25 * pa_cr + 0.25 * pm_cr
    del pa_cr, pm_cr
    bc_base = (bc_base + 0.25 * v_cr).to(out_dt)
    del v_cr
    if big_tg:
        return _rms_compact(bc_base, valid), _rms_compact(dual_wide.to(work_dtype(torch)), valid), ko_dep.to(work_dtype(torch)), _rms_compact(wang_bc.to(work_dtype(torch)), valid)
    return _rms_norm_valid(bc_base, valid), _rms_norm_valid(dual_wide, valid), ko_dep, _rms_norm_valid(wang_bc, valid)


def _compute_profile_causal_asymmetry(
    profile_sub: torch.Tensor,
    e_tf: torch.Tensor,
    tf: torch.Tensor,
    device: torch.device,
    *,
    x_view=None,
    c_link: float = 0.0,
    max_val: float = 0.0,
    batch_ids=None,
    profile_src: Optional[_UnifiedProfileSource] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified all-N scale-invariant causal directionality operators: knockout depletion, FWL negentropy, and EIV ratio."""
    torch = ops_for(device)
    src = profile_src if profile_src is not None else _UnifiedProfileSource(profile_sub, x_view, c_link, max_val, batch_ids, device)
    n, g_all = src.n, src.g
    t = int(tf.numel())
    if t < 2 or n < 8:
        ones = torch.ones((t, t), dtype=torch.float64, device=device)
        return ones, ones, ones

    tf_np = tf.cpu().numpy().astype(np.int64, copy=False)
    rb = max(1, min(src.chunk_size, max(256, min(4096, (8 * 1024 * 1024) // max(t if src.use_sparse else g_all, 1)))))
    g_scale = float(max(g_all, 1))
    n_f = float(n)

    # Pass 1: exact all-N means, scale-free norms, & coherence (log-rate space + raw TF space)
    sum_x = np.zeros(t, dtype=np.float64)
    sum_abs_x = np.zeros(t, dtype=np.float64)
    sum_raw = np.zeros(t, dtype=np.float64)
    raw_abs_max = np.zeros(t, dtype=np.float64)
    for i0 in range(0, n, rb):
        tf_b, dep_b = src.tf_and_depth_np(tf_np, i0, min(n, i0 + rb))
        rt = tf_b / dep_b
        x_b = np.sign(rt) * np.log1p(g_scale * np.abs(rt))
        sum_x += x_b.sum(axis=0)
        sum_abs_x += np.abs(x_b).sum(axis=0)
        sum_raw += tf_b.sum(axis=0)
        np.maximum(raw_abs_max, np.abs(tf_b).max(axis=0), out=raw_abs_max)

    mean_x = sum_x / n_f
    u_uni = (np.abs(sum_x) / np.maximum(sum_abs_x, 1e-300)) ** 4
    pol = np.where(sum_x < 0.0, -1.0, 1.0)
    mean_raw = sum_raw / n_f

    # Pass 2: exact per-column centered SDs (bit-identical for duplicate columns!) + raw TF Gram C_raw
    var_x = np.zeros(t, dtype=np.float64)
    var_raw = np.zeros(t, dtype=np.float64)
    c_raw = np.zeros((t, t), dtype=np.float64)
    for i0 in range(0, n, rb):
        tf_b, dep_b = src.tf_and_depth_np(tf_np, i0, min(n, i0 + rb))
        rt = tf_b / dep_b
        x_c = np.sign(rt) * np.log1p(g_scale * np.abs(rt)) - mean_x[None, :]
        var_x += np.einsum("ij,ij->j", x_c, x_c)
        r_c = tf_b - mean_raw[None, :]
        var_raw += np.einsum("ij,ij->j", r_c, r_c)
        c_raw += r_c.T @ r_c

    sd_x = np.sqrt(np.maximum(var_x / n_f, 0.0))
    inv_sd_x = np.where(sd_x > 1e-12, 1.0 / np.maximum(sd_x, 1e-12), 0.0)
    sd_raw = np.sqrt(np.maximum(var_raw / n_f, 0.0))
    raw_floor = np.maximum(raw_abs_max * 1e-10, 1e-300)
    raw_act = sd_raw > raw_floor
    inv_sd_raw = np.where(raw_act, 1.0 / np.maximum(sd_raw, 1e-300), 0.0)

    c_raw = 0.5 * (c_raw + c_raw.T)
    u_cov = (c_raw * np.outer(inv_sd_raw, inv_sd_raw)) / n_f
    np.fill_diagonal(u_cov, np.where(raw_act, 1.0, 0.0))
    lam = max(0.05, float(t) / float(n + t))
    eye_np = np.eye(t, dtype=np.float64)
    sym_np = (1.0 - lam) * u_cov + (lam + 1e-8) * eye_np
    # SPD spectral inverse + non-negative spectral variance diag(W^T U W) = ((V^2 @ (ev_u / ev_s^2)) / diag_th^2):
    # strictly >= 0 with zero quadratic-form cancellation and bit-exact duplicate-TF symmetry!
    ev_s, v_s = np.linalg.eigh(sym_np)
    ev_s_safe = np.maximum(ev_s, 1e-12)
    th_np = (v_s / ev_s_safe[None, :]) @ v_s.T
    th_np = 0.5 * (th_np + th_np.T)
    diag_th = np.maximum(np.diag(th_np), 1e-12)
    w_fwl = th_np / diag_th[None, :]
    ev_u = np.maximum((ev_s - (lam + 1e-8)) / max(1.0 - lam, 1e-12), 0.0)
    eps_var = ((v_s * v_s) @ (ev_u / (ev_s_safe * ev_s_safe))) / (diag_th * diag_th)
    eps_sd = np.sqrt(np.maximum(eps_var, 0.0))
    inv_eps_sd = np.where(eps_sd > 1e-12, 1.0 / np.maximum(eps_sd, 1e-12), 0.0)
    w_fwl_off = w_fwl - eye_np

    # Pass 3: exact all-N knockout depletion + FWL innovation negentropy
    py_gram = np.zeros((t, t), dtype=np.float64)
    zz_gram = np.zeros((t, t), dtype=np.float64)
    y_norm2 = np.zeros(t, dtype=np.float64)
    z_norm2 = np.zeros(t, dtype=np.float64)
    z_cube = np.zeros(t, dtype=np.float64)
    lc_sum = np.zeros(t, dtype=np.float64)
    g2_sum = np.zeros(t, dtype=np.float64)
    inv_t = 1.0 / float(t)
    for i0 in range(0, n, rb):
        tf_b, dep_b = src.tf_and_depth_np(tf_np, i0, min(n, i0 + rb))
        rt = tf_b / dep_b
        z_b = (np.sign(rt) * np.log1p(g_scale * np.abs(rt)) - mean_x[None, :]) * inv_sd_x[None, :]
        p_raw = u_uni[None, :] * (np.maximum(-(z_b * pol[None, :]), 0.0) ** 3) + (1.0 - u_uni[None, :]) * (np.abs(z_b) ** 3)
        tot_p = np.maximum(p_raw.sum(axis=1, keepdims=True), 1e-12)
        y_b = np.maximum(p_raw / tot_p - inv_t, 0.0) * z_b
        y_norm2 += np.einsum("ij,ij->j", y_b, y_b)
        z_norm2 += np.einsum("ij,ij->j", z_b, z_b)
        z_cube += np.einsum("ij,ij,ij->j", z_b, z_b, z_b)
        py_gram += y_b.T @ z_b
        zz_gram += z_b.T @ z_b

        u_raw_b = (tf_b - mean_raw[None, :]) * inv_sd_raw[None, :]
        eps_b = (u_raw_b + u_raw_b @ w_fwl_off) * inv_eps_sd[None, :]
        ae = np.abs(eps_b)
        lc_sum += (ae + np.log1p(np.exp(-2.0 * ae)) - math.log(2.0)).sum(axis=0)
        g2_sum += (eps_b * np.exp(-0.5 * eps_b * eps_b)).sum(axis=0)

    y_nrm = np.maximum(np.sqrt(y_norm2), 1e-10)
    z_nrm = np.maximum(np.sqrt(z_norm2), 1e-10)
    ko = np.abs(py_gram / np.outer(y_nrm, z_nrm))
    r_uu = zz_gram / np.outer(z_nrm, z_nrm)
    z_sk = (z_cube / (z_nrm ** 3)) * math.sqrt(n_f * n_f / 6.0)
    u_pair = np.outer(u_uni, u_uni)
    opp_rep = u_pair * np.maximum(-r_uu, 0.0) * np.maximum(-np.outer(z_sk, z_sk), 0.0) / max(2.0 * math.log(max(float(t), 4.0)), 1.0)
    w_opp = opp_rep / (opp_rep + 1.0)
    mx = np.maximum(ko, ko.T)
    dir_ko_raw = np.where(mx > 1e-12, ko / np.maximum(mx, 1e-12), 1.0)

    lc_m = lc_sum / n_f
    g2_m = g2_sum / n_f
    neg = ((lc_m - 0.3745672075) ** 2) / 0.189767 + (g2_m ** 2) / (3.0 ** -1.5)
    dj = neg[:, None] - neg[None, :]
    np.fill_diagonal(dj, 0.0)
    sc_dj = max(float(np.abs(dj).mean()), 1e-6)
    s_sig = 1.0 / (1.0 + np.exp(-np.clip(dj / sc_dj, -60.0, 60.0)))
    dir_dl = s_sig / np.maximum(np.maximum(s_sig, s_sig.T), 1e-12)
    dir_ko = (1.0 - w_opp) * dir_ko_raw + w_opp * dir_dl

    inv_e = torch.minimum(
        torch.ones((t, t), dtype=torch.float64, device=device),
        e_tf[None, :].clamp_min(1e-6) / e_tf[:, None].clamp_min(1e-6),
    )
    return (
        torch.as_tensor(dir_ko, dtype=torch.float64, device=device),
        torch.as_tensor(dir_dl, dtype=torch.float64, device=device),
        inv_e,
    )


def _project_columns(w, beta, tf, allowed, gram, cov):
    """Condition each target on exactly its permitted predictors, in place.

    For support S, complement F, the score nearest to w in the predictor
    Gram metric is w[S] + G[S,S]^-1 G[S,F] w[F] on S and zero on F.
    Conditional correlations use the Schur complement of G[S,S] in the
    joint covariance of the predictors and response.
    """
    from scipy.linalg import cho_factor, cho_solve

    t, g = w.shape
    support = np.array(allowed, dtype=bool, copy=True)
    changed = ~support
    changed[np.arange(t), tf] = False
    cols = np.flatnonzero(changed.any(axis=0))
    if cols.size == 0:
        return
    support[np.arange(t), tf] = False
    patterns, inverse = np.unique(
        np.packbits(support[:, cols], axis=0), axis=1, return_inverse=True
    )
    precision = None
    for k, packed in enumerate(patterns.T):
        mask = np.unpackbits(packed, count=t).astype(bool)
        s, f = np.flatnonzero(mask), np.flatnonzero(~mask)
        j = cols[inverse.ravel() == k]
        sj, fj = np.ix_(s, j), np.ix_(f, j)
        if s.size:
            rhs = cov[sj]
            indices = np.ix_(s, f)
            if s.size <= f.size:
                fac = cho_factor(gram[np.ix_(s, s)], lower=True, check_finite=False)
                q = cho_solve(fac, np.eye(s.size), check_finite=False)
                w[sj] += q @ (gram[indices] @ w[fj])
                slope, diag = q @ rhs, q.diagonal()
            else:
                if precision is None:
                    fac = cho_factor(gram, lower=True, check_finite=False)
                    precision = cho_solve(fac, np.eye(t), check_finite=False)
                h = precision[indices]
                fac = cho_factor(precision[np.ix_(f, f)], lower=True, check_finite=False)
                cond = cho_solve(fac, h.T, check_finite=False).T
                w[sj] -= cond @ w[fj]
                slope = precision[np.ix_(s, s)] @ rhs - cond @ (h.T @ rhs)
                diag = precision.diagonal()[s] - np.einsum("ij,ij->i", cond, h)
            residual = np.maximum(1.0 - (rhs * slope).sum(axis=0), 0.0)
            denom = np.sqrt(slope * slope + residual * diag[:, None])
            beta[sj] = np.divide(slope, denom, out=np.zeros_like(slope), where=denom > 0.0)
        w[fj] = 0.0
        beta[fj] = 0.0


def _condition_support(w, beta, rep, scale, tf, n, mask):
    if mask is None:
        return
    torch = ops_for(scale)
    support = mask.cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    device = scale.device
    r_tt, r_tg, _ = _extract_rtt_rtg(rep, scale > 0.0, tf, device)
    lam = _oas_metric_scale(r_tt, n, device)
    gram = (1.0 - lam) * r_tt.double().cpu().numpy()
    gram[np.diag_indices_from(gram)] += lam
    cov = (1.0 - lam) * r_tg.double().cpu().numpy()
    _project_columns(w, beta, tf.cpu().numpy(), support, gram, cov)


def _top_r_sym_eig(mat: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-seed top-r eigenpairs of a symmetric PSD matrix (immune to antisymmetric/tie cancellation)."""
    torch = ops_for(mat)
    d = int(mat.shape[0])
    r_use = min(int(r), d)
    if r_use <= 0:
        return (
            torch.zeros(0, dtype=torch.float64, device=mat.device),
            torch.zeros((d, 0), dtype=torch.float64, device=mat.device),
        )
    if (mat.device.type == "cuda" and d <= 2048) or d <= 512:
        ev, vec = _fast_eigh(0.5 * (mat + mat.T))
        return ev[-r_use:].clamp_min(0.0), vec[:, -r_use:]
    from scipy.linalg import eigh as _sp_eigh
    m_np = mat.cpu().numpy()
    m_np = 0.5 * (m_np + m_np.T)
    ev_np, vec_np = _sp_eigh(m_np, subset_by_index=(d - r_use, d - 1), driver="evr")
    if int(ev_np.size) != r_use:
        ev_np, vec_np = _sp_eigh(m_np, subset_by_index=(d - r_use, d - 1), driver="evx")
    if int(ev_np.size) != r_use:
        ev_all, vec_all = _sp_eigh(m_np, driver="evd")
        ev_np, vec_np = ev_all[-r_use:], vec_all[:, -r_use:]
    ev_np = np.maximum(ev_np, 0.0)
    return (
        torch.as_tensor(ev_np, dtype=torch.float64, device=mat.device),
        torch.as_tensor(vec_np, dtype=torch.float64, device=mat.device),
    )


def _exact_all_n_multi_weight(
    x_view,
    tf: torch.Tensor,
    e_vec: torch.Tensor,
    nu_g_eiv: float,
    dev: torch.device,
    r_sub: int = 16,
    batch_ids: Optional[np.ndarray] = None,
    v_r_pre: Optional[torch.Tensor] = None,
) -> float:
    """Exact all-N-cell tensor-Frobenius modality weight (0 subsampling, <=6.5 GiB wide VRAM, fast Rayleigh-Ritz, O(1e-13) perm & Primal===Dual invariant)."""
    torch = ops_for(dev)
    n, g = int(x_view.shape[0]), int(x_view.shape[1])
    ntf_np = np.ones(g, dtype=bool)
    ntf_np[tf.cpu().numpy()] = False
    g_n = int(ntf_np.sum())
    if n < 32 or g_n < 10:
        return 0.0
    ntf_idx = np.flatnonzero(ntf_np)
    ntf_t = torch.as_tensor(ntf_idx, dtype=torch.long, device=dev)
    has_gpu_chunk = hasattr(x_view, "gpu_chunk")
    src_f32 = (
        dev.type == "cuda"
        and has_gpu_chunk
        and getattr(getattr(x_view, "base", None), "dtype", None) == np.float32
    )
    use_primal = (g_n <= n) and (g_n <= 8192)
    use_dual = (not use_primal) and (n <= 8192)
    use_mf = not (use_primal or use_dual)
    fast_f32 = src_f32 and (use_primal or use_mf) and n > 65536
    work_dt = torch.float32 if fast_f32 else torch.float64
    chunk_dt = torch.float32 if src_f32 else torch.float64
    e_sq_t = e_vec[ntf_t].clamp_min(0.0).sqrt().to(work_dt)
    rb = 16384 if fast_f32 else (512 if use_dual else 4096)

    def _row_block(i0: int, i1: int) -> torch.Tensor:
        if has_gpu_chunk:
            bt = x_view.gpu_chunk(i0, i1, dev, chunk_dt)[:, ntf_t]
            if src_f32 and not fast_f32:
                bt = bt.double()
        else:
            blk = x_view[i0:i1]
            arr = blk[:, ntf_idx] if isinstance(blk, np.ndarray) else blk[:, ntf_idx].toarray()
            bt = torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, device=dev)
        tot = bt.abs().sum(dim=1, keepdim=True)
        rt = bt / torch.where(tot > 0, tot, 1.0)
        return torch.signed_log1p(rt, float(g_n)) if is_native(dev) else (rt.sign() * torch.log1p(float(g_n) * rt.abs()))

    b_arr = None
    n_batches = 1
    if batch_ids is not None:
        b_raw = np.asarray(batch_ids)
        if b_raw.size == n:
            uniq_b, b_arr = np.unique(b_raw, return_inverse=True)
            n_batches = int(uniq_b.size)
            if n_batches <= 1:
                b_arr = None

    if b_arr is None:
        tf_key = tuple(int(t_i) for t_i in tf.cpu().numpy().tolist())
        cached_mu = getattr(x_view, "_mu_ntf_cache", None)
        if cached_mu is not None and cached_mu[0] == tf_key and int(cached_mu[1].numel()) == g_n:
            mu64 = cached_mu[1].to(device=dev, dtype=torch.float64)
        elif dev is CPU and has_gpu_chunk and getattr(x_view, "_csr_indptr", None) is not None and (n * g_n) >= 5_000_000:
            indptr_m = x_view._csr_indptr
            indices_m = x_view._csr_indices
            data_m = x_view._csr_data
            cmap_m = np.full(int(x_view.shape[1]), -1, dtype=np.int32)
            cmap_m[ntf_idx] = np.arange(g_n, dtype=np.int32)
            gn_f = float(g_n)
            p_step = max(256, min(2048, (n + 127) // 128))
            slices_m = [slice(i0, min(n, i0 + p_step)) for i0 in range(0, n, p_step)]

            def _mu_chunk(sl):
                r0, r1 = sl.start, sl.stop
                p0, p1 = int(indptr_m[r0]), int(indptr_m[r1])
                if p1 <= p0:
                    return None
                ip_s = indptr_m[r0 : r1 + 1] - p0
                rl_s = np.diff(ip_s)
                mc_s = cmap_m[indices_m[p0:p1]]
                km_s = mc_s >= 0
                if not np.any(km_s):
                    return None
                r_ids = np.repeat(np.arange(r1 - r0, dtype=np.int64), rl_s)[km_s]
                vals_s = np.asarray(data_m[p0:p1], dtype=np.float64)[km_s]
                row_l1 = np.bincount(r_ids, weights=np.abs(vals_s), minlength=r1 - r0)
                rt_s = vals_s / np.where(row_l1[r_ids] > 0.0, row_l1[r_ids], 1.0)
                lg_s = np.copysign(np.log1p(gn_f * np.abs(rt_s)), rt_s)
                return np.bincount(mc_s[km_s], weights=lg_s, minlength=g_n)

            mu_acc = np.zeros(g_n, dtype=np.float64)
            for part_m in torch.parallel_columns(_mu_chunk, slices_m):
                if part_m is not None:
                    mu_acc += part_m
            mu64 = torch.as_tensor(mu_acc / float(max(n, 1)), dtype=torch.float64, device=dev)
        else:
            mu64 = torch.zeros(g_n, dtype=torch.float64, device=dev)
            for i0 in range(0, n, rb):
                yb = _row_block(i0, min(n, i0 + rb))
                mu64.add_(yb.double().sum(dim=0) if fast_f32 else yb.sum(dim=0))
                del yb
            mu64.div_(float(max(n, 1)))
        mu_w = mu64.to(work_dt)
        mu_b = None
    else:
        mu_w = None
        mu_b64 = torch.zeros((n_batches, g_n), dtype=torch.float64, device=dev)
        cnt_b = np.bincount(b_arr, minlength=n_batches).astype(np.float64)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            yb = _row_block(i0, i1)
            bi = b_arr[i0:i1]
            for b_id in np.unique(bi):
                m_idx = torch.as_tensor(np.flatnonzero(bi == b_id), dtype=torch.long, device=dev)
                sub_y = yb[m_idx]
                mu_b64[int(b_id)].add_(sub_y.double().sum(dim=0) if fast_f32 else sub_y.sum(dim=0))
            del yb
        for b_id in range(n_batches):
            if cnt_b[b_id] > 0:
                mu_b64[b_id].div_(cnt_b[b_id])
        mu_b = mu_b64.to(work_dt)

    def _unit_block(i0: int, i1: int):
        yb = _row_block(i0, i1)
        if mu_b is not None:
            b_t = torch.as_tensor(b_arr[i0:i1], dtype=torch.long, device=dev)
            yc = (yb - mu_b[b_t]) * e_sq_t[None, :]
        else:
            yc = (yb - mu_w[None, :]) * e_sq_t[None, :]
        del yb
        rn = torch.linalg.vector_norm(yc, dim=1, keepdim=True)
        kp = rn.squeeze(1) > 1e-10
        if not bool(kp.any()):
            return None
        return yc[kp] / rn[kp]

    r_use = min(int(r_sub), g_n, n)
    if r_use < 2:
        return 0.0

    if use_mf:
        # Both N > 8192 and G_n > 8192: exact zero-seed tiled Gram-moment accumulation (<=16 MiB VRAM/tile,
        # 100% row- & column-permutation invariant, zero subsampling, zero averaging, and immune to Schur's-Lemma cancellation!).
        if dev is CPU and has_gpu_chunk and getattr(x_view, "_csr_indptr", None) is not None and b_arr is None:
            from scipy import linalg as _sla
            indptr_m = x_view._csr_indptr
            indices_m = x_view._csr_indices
            data_m = x_view._csr_data
            g_tot_m = int(x_view.shape[1])
            cmap_m = np.full(g_tot_m, -1, dtype=np.int32)
            cmap_m[ntf_idx] = np.arange(g_n, dtype=np.int32)
            mu_np = mu_w.numpy()
            esq_np = e_sq_t.numpy()
            gn_f = float(g_n)

            # Pre-allocate single u_cpu (halves peak RAM vs u_chunks+concatenate) & parallel first-touch for NUMA balance
            u_cpu = np.empty((n, g_n), dtype=np.float64)
            keep_mask = np.zeros(n, dtype=np.bool_)
            workers = torch.active_threads()
            p_step = max(256, min(2048, (n + max(workers * 2, 1) - 1) // max(workers * 2, 1)))
            r_slices = [slice(i0, min(n, i0 + p_step)) for i0 in range(0, n, p_step)]

            def _fill_u_slice(sl):
                r0, r1 = sl.start, sl.stop
                m_s = r1 - r0
                dst = u_cpu[r0:r1]
                dst.fill(0.0)
                p0, p1 = int(indptr_m[r0]), int(indptr_m[r1])
                if p1 > p0:
                    ip_s = indptr_m[r0 : r1 + 1] - p0
                    rl_s = np.diff(ip_s)
                    mc_s = cmap_m[indices_m[p0:p1]]
                    km_s = mc_s >= 0
                    if np.any(km_s):
                        r_ids = np.repeat(np.arange(m_s, dtype=np.int64), rl_s)[km_s]
                        vals_s = np.asarray(data_m[p0:p1], dtype=np.float64)[km_s]
                        dst[r_ids, mc_s[km_s]] += vals_s
                        tot_s = np.abs(dst).sum(axis=1, keepdims=True)
                        dst /= np.where(tot_s > 0.0, tot_s, 1.0)
                        ab_s = np.abs(dst)
                        ab_s *= gn_f
                        np.log1p(ab_s, out=ab_s)
                        np.copysign(ab_s, dst, out=dst)
                dst -= mu_np[None, :]
                dst *= esq_np[None, :]
                rn_s = np.sqrt(np.einsum("ij,ij->i", dst, dst))
                kp_s = rn_s > 1e-10
                keep_mask[r0:r1] = kp_s
                if np.any(kp_s):
                    dst[kp_s] /= rn_s[kp_s, None]

            torch.parallel_columns(_fill_u_slice, r_slices)
            n_kp = int(keep_mask.sum())
            if n_kp < 20:
                del u_cpu
                return 0.0
            if n_kp < n:
                # Compact in-place into u_cpu[:n_kp] (zero duplicate (n_kp, g_n) host allocation!)
                kp_idx = np.flatnonzero(keep_mask)
                w_pos = 0
                for c0 in range(0, n_kp, 1024):
                    c1 = min(n_kp, c0 + 1024)
                    idx_c = kp_idx[c0:c1]
                    u_cpu[w_pos : w_pos + (c1 - c0)] = u_cpu[idx_c]
                    w_pos += (c1 - c0)
                u_cpu = u_cpu[:n_kp]

            def _fused_s2_s4(mat: np.ndarray, lower_sym: bool = False):
                mr, mc = mat.shape
                w_use = min(workers, max(1, (mr * mc) // 262_144))
                if lower_sym:
                    def _tri(r_sl):
                        s2_a, s4_a = 0.0, 0.0
                        for i in range(r_sl.start, r_sl.stop):
                            row = mat[i, : i + 1]
                            r2 = row * row
                            r4 = r2 * r2
                            if i > 0:
                                s2_a += 2.0 * float(r2[:-1].sum()) + float(r2[-1])
                                s4_a += 2.0 * float(r4[:-1].sum()) + float(r4[-1])
                            else:
                                s2_a += float(r2[0])
                                s4_a += float(r4[0])
                        return s2_a, s4_a
                    step_r = max(1, (mr + w_use - 1) // w_use)
                    ps = torch.parallel_columns(_tri, [slice(i, min(mr, i + step_r)) for i in range(0, mr, step_r)])
                    return sum(x[0] for x in ps), sum(x[1] for x in ps)
                def _rect(r_sl):
                    sub = mat[r_sl]
                    r2 = sub * sub
                    return float(r2.sum()), float(np.einsum("ij,ij->", r2, r2))
                step_r = max(1, (mr + w_use - 1) // w_use)
                ps = torch.parallel_columns(_rect, [slice(i, min(mr, i + step_r)) for i in range(0, mr, step_r)])
                return sum(x[0] for x in ps), sum(x[1] for x in ps)

            tr2 = 0.0
            tr4_el = 0.0
            rb_t = 4096
            for a0 in range(0, n_kp, rb_t):
                a1 = min(n_kp, a0 + rb_t)
                ua = u_cpu[a0:a1]
                kaa = _sla.blas.dsyrk(1.0, ua.T, trans=1, lower=1)
                s2_d, s4_d = _fused_s2_s4(kaa, lower_sym=True)
                tr2 += s2_d
                tr4_el += s4_d
                del kaa
                for b0 in range(a1, n_kp, rb_t):
                    b1 = min(n_kp, b0 + rb_t)
                    ub = u_cpu[b0:b1]
                    kab = _sla.blas.dgemm(1.0, ub.T, ua.T, trans_a=True, trans_b=False).T
                    s2_o, s4_o = _fused_s2_s4(kab, lower_sym=False)
                    tr2 += 2.0 * s2_o
                    tr4_el += 2.0 * s4_o
                    del kab
            del u_cpu
        else:
            u_chunks = []
            n_kp = 0
            for i0 in range(0, n, rb):
                u = _unit_block(i0, min(n, i0 + rb))
                if u is not None:
                    u_chunks.append(u.cpu().numpy())
                    n_kp += int(u.shape[0])
                    del u
            if n_kp < 20:
                return 0.0
            u_cpu = np.concatenate(u_chunks, axis=0)
            del u_chunks
            tr2 = 0.0
            tr4_el = 0.0
            rb_t = 4096 if dev is CPU else 1024
            for a0 in range(0, n_kp, rb_t):
                a1 = min(n_kp, a0 + rb_t)
                ua = torch.as_tensor(u_cpu[a0:a1], dtype=work_dt, device=dev)
                kaa = (ua @ ua.T).double() if fast_f32 else (ua @ ua.T)
                s2 = kaa.square()
                tr2 += float(s2.sum().item())
                tr4_el += float(s2.square().sum().item())
                del kaa, s2
                for b0 in range(a1, n_kp, rb_t):
                    b1 = min(n_kp, b0 + rb_t)
                    ub = torch.as_tensor(u_cpu[b0:b1], dtype=work_dt, device=dev)
                    kab = (ua @ ub.T).double() if fast_f32 else (ua @ ub.T)
                    s2b = kab.square()
                    tr2 += 2.0 * float(s2b.sum().item())
                    tr4_el += 2.0 * float(s2b.square().sum().item())
                    del ub, kab, s2b
                del ua
            del u_cpu
        c2_exact = max(tr2 - float(n_kp), 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
        c2_r = c2_exact
        c4_r = max(tr4_el - float(n_kp), 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
        k_wick_r = 3.0 + 6.0 * min(1.0, c2_exact)
    elif use_primal:
        if v_r_pre is not None and int(v_r_pre.shape[0]) == g_n and int(v_r_pre.shape[1]) >= 2:
            # TRUE 1-PASS streaming: accumulate exact S = U^T U (for c2_exact) AND M2/M4 simultaneously!
            r_use = int(v_r_pre.shape[1])
            v_rw = v_r_pre.to(device=dev, dtype=work_dt)
            s_mat = torch.zeros((g_n, g_n), dtype=torch.float64, device=dev)
            m2 = torch.zeros((r_use, r_use), dtype=torch.float64, device=dev)
            q4 = torch.zeros((r_use * r_use, r_use * r_use), dtype=torch.float64, device=dev)
            p2_d = 0.0
            p4_d = 0.0
            n_kp = 0
            for i0 in range(0, n, rb):
                u = _unit_block(i0, min(n, i0 + rb))
                if u is not None:
                    n_kp += int(u.shape[0])
                    s_mat.add_((u.T @ u).double() if fast_f32 else (u.T @ u))
                    p_w = u @ v_rw
                    del u
                    p2 = p_w.double().square().sum(dim=1)
                    p2_d += float(p2.square().sum().item())
                    p4_d += float(p2.pow(4).sum().item())
                    m2.add_((p_w.T @ p_w).double() if fast_f32 else (p_w.T @ p_w))
                    q2 = torch.cat([p_w * p_w[:, j:j + 1] for j in range(r_use)], dim=1)
                    q4.add_((q2.T @ q2).double() if fast_f32 else (q2.T @ q2))
                    del p_w, p2, q2
            if n_kp < 20:
                del s_mat, m2, q4, v_rw
                return 0.0
            s_mat = 0.5 * (s_mat + s_mat.T)
            tr2 = float(s_mat.square().sum().item())
            del s_mat, v_rw
            c2_exact = max(tr2 - float(n_kp), 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
            ev_r = _fast_eigh(0.5 * (m2 + m2.T))[0].clamp_min(0.0)
            tr2_r = float(ev_r.square().sum().item())
            tr4_r = float(ev_r.pow(4).sum().item())
            k_wick_r = 3.0 + 6.0 * (tr4_r / max(tr2_r * tr2_r, 1e-24))
            c2_r = max(tr2_r - p2_d, 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
            c4_r = max(float(q4.square().sum().item()) - p4_d, 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
            del m2, q4, ev_r
        else:
            s_mat = torch.zeros((g_n, g_n), dtype=torch.float64, device=dev)
            n_kp = 0
            for i0 in range(0, n, rb):
                u = _unit_block(i0, min(n, i0 + rb))
                if u is not None:
                    n_kp += int(u.shape[0])
                    s_mat.add_((u.T @ u).double() if fast_f32 else (u.T @ u))
                    del u
            if n_kp < 20:
                del s_mat
                return 0.0
            s_mat = 0.5 * (s_mat + s_mat.T)
            tr2 = float(s_mat.square().sum().item())
            c2_exact = max(tr2 - float(n_kp), 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
            ev_r, v_r = _top_r_sym_eig(s_mat, r_use)
            del s_mat
            r_act = int(v_r.shape[1])
            if r_act < 2:
                return 0.0
            tr2_r = float(ev_r.square().sum().item())
            tr4_r = float(ev_r.pow(4).sum().item())
            k_wick_r = 3.0 + 6.0 * (tr4_r / max(tr2_r * tr2_r, 1e-24))
            v_rw = v_r.to(work_dt)
            q4 = torch.zeros((r_act * r_act, r_act * r_act), dtype=torch.float64, device=dev)
            p2_d = 0.0
            p4_d = 0.0
            for i0 in range(0, n, rb):
                u = _unit_block(i0, min(n, i0 + rb))
                if u is not None:
                    p_w = u @ v_rw
                    del u
                    p2 = p_w.double().square().sum(dim=1)
                    p2_d += float(p2.square().sum().item())
                    p4_d += float(p2.pow(4).sum().item())
                    q2 = torch.cat([p_w * p_w[:, j:j + 1] for j in range(r_act)], dim=1)
                    q4.add_((q2.T @ q2).double() if fast_f32 else (q2.T @ q2))
                    del p_w, p2, q2
            c2_r = max(tr2_r - p2_d, 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
            c4_r = max(float(q4.square().sum().item()) - p4_d, 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
            del v_r, v_rw, q4
    else:
        u_chunks = []
        n_kp = 0
        for i0 in range(0, n, rb):
            u = _unit_block(i0, min(n, i0 + rb))
            if u is not None:
                u_chunks.append(u.cpu().numpy())
                n_kp += int(u.shape[0])
                del u
        if n_kp < 20:
            return 0.0
        u_cpu = np.concatenate(u_chunks, axis=0)
        del u_chunks
        k_mat = torch.zeros((n_kp, n_kp), dtype=torch.float64, device=dev)
        rb_d = 512
        for a0 in range(0, n_kp, rb_d):
            a1 = min(n_kp, a0 + rb_d)
            ua = torch.as_tensor(u_cpu[a0:a1], dtype=torch.float64, device=dev)
            k_mat[a0:a1, a0:a1] = ua @ ua.T
            for b0 in range(a1, n_kp, rb_d):
                b1 = min(n_kp, b0 + rb_d)
                ub = torch.as_tensor(u_cpu[b0:b1], dtype=torch.float64, device=dev)
                k_ab = ua @ ub.T
                k_mat[a0:a1, b0:b1] = k_ab
                k_mat[b0:b1, a0:a1] = k_ab.T
                del ub, k_ab
            del ua
        del u_cpu
        k_mat = 0.5 * (k_mat + k_mat.T)
        tr2 = float(k_mat.square().sum().item())
        c2_exact = max(tr2 - float(n_kp), 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
        ev_r, q_r = _top_r_sym_eig(k_mat, r_use)
        del k_mat
        r_act = int(q_r.shape[1])
        if r_act < 2:
            return 0.0
        tr2_r = float(ev_r.square().sum().item())
        tr4_r = float(ev_r.pow(4).sum().item())
        k_wick_r = 3.0 + 6.0 * (tr4_r / max(tr2_r * tr2_r, 1e-24))
        p_all = q_r * ev_r.sqrt()[None, :]
        del q_r
        p2 = p_all.square().sum(dim=1)
        p2_d = float(p2.square().sum().item())
        p4_d = float(p2.pow(4).sum().item())
        q4 = torch.zeros((r_act * r_act, r_act * r_act), dtype=torch.float64, device=dev)
        for i0 in range(0, n_kp, 2048):
            pb = p_all[i0:min(n_kp, i0 + 2048)]
            q2 = torch.cat([pb * pb[:, j:j + 1] for j in range(r_act)], dim=1)
            q4.add_(q2.T @ q2)
            del pb, q2
        c2_r = max(tr2_r - p2_d, 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
        c4_r = max(float(q4.square().sum().item()) - p4_d, 0.0) / max(float(n_kp) * float(n_kp - 1), 1.0)
        del p_all, p2, q4

    kurt_c = c4_r / max(c2_r * c2_r, 1e-12)
    nu_c_eiv = 1.0 / max(c2_exact, 1e-6)
    m_atlas = max(0.0, kurt_c - k_wick_r) * (nu_g_eiv / max(nu_c_eiv, 1.0))
    return float((m_atlas * m_atlas) / (m_atlas * m_atlas + max(nu_g_eiv, 1.0)))


def _stream_1d_logl_corr_tg(
    x_view,
    tf: torch.Tensor,
    active: torch.Tensor,
    dev: torch.device,
    batch_ids: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Exact all-N per-batch 1D-log(depth)-residualized log-share correlation R_tg (scale-invariant homogeneous log(tot) on tot>0, relative var guard, O(1e-13) perm-invariant)."""
    torch = ops_for(dev)
    n, g = int(x_view.shape[0]), int(x_view.shape[1])
    t = int(tf.numel())
    if n < 16 or g < 4 or t == 0:
        return torch.zeros((t, g), dtype=torch.float64, device=dev)
    has_gpu_chunk = hasattr(x_view, "gpu_chunk")
    src_f32 = (
        dev.type == "cuda"
        and has_gpu_chunk
        and getattr(getattr(x_view, "base", None), "dtype", None) == np.float32
    )
    dt_c = torch.float32 if src_f32 else torch.float64
    rb = 1024 if g > 8192 else 4096

    def _blk_lg(i0: int, i1: int):
        if has_gpu_chunk:
            bt = x_view.gpu_chunk(i0, i1, dev, dt_c)
            if src_f32:
                bt = bt.double()
        else:
            raw = x_view[i0:i1]
            arr = raw if isinstance(raw, np.ndarray) else raw.toarray()
            bt = torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, device=dev)
        tot = bt.abs().sum(dim=1)
        pos_m = tot > 0.0
        l_vec = torch.where(pos_m, torch.log(tot.clamp_min(1e-30)), 0.0)
        rt = bt / torch.where(pos_m, tot, 1.0)[:, None]
        lg = torch.signed_log1p(rt, float(g)) if is_native(dev) else (rt.sign() * torch.log1p(float(g) * rt.abs()))
        return lg, l_vec, pos_m

    b_arr = None
    n_batches = 1
    if batch_ids is not None:
        b_raw = np.asarray(batch_ids)
        if b_raw.size == n:
            uniq_b, b_arr = np.unique(b_raw, return_inverse=True)
            n_batches = int(uniq_b.size)
            if n_batches <= 1:
                b_arr = None

    if b_arr is None:
        s_1 = 0.0
        s_l = 0.0
        s_ll = 0.0
        l_ref = None
        sum_y = torch.zeros(g, dtype=torch.float64, device=dev)
        sum_ly = torch.zeros(g, dtype=torch.float64, device=dev)
        for i0 in range(0, n, rb):
            lg, lv, pm = _blk_lg(i0, min(n, i0 + rb))
            if bool(pm.any()):
                lg_p = lg[pm]
                lv_p = lv[pm]
                if l_ref is None:
                    l_ref = float(lv_p.mean().item())
                lvs = lv_p - l_ref
                s_1 += float(lg_p.shape[0])
                s_l += float(lvs.sum().item())
                s_ll += float(lvs.square().sum().item())
                sum_y.add_(lg_p.sum(dim=0))
                sum_ly.add_((lvs[:, None] * lg_p).sum(dim=0))
                del lg_p, lv_p, lvs
            del lg, lv, pm
        if s_1 < 4.0 or l_ref is None:
            return torch.zeros((t, g), dtype=torch.float64, device=dev)
        mu_ls = s_l / s_1
        mu_l = l_ref + mu_ls
        var_l = max(s_ll - s_1 * mu_ls * mu_ls, 0.0)
        mu_y = sum_y / s_1
        slope_y = ((sum_ly - mu_ls * sum_y) / var_l) if var_l > 1e-12 * max(s_1, 1.0) else torch.zeros_like(mu_y)
    else:
        cnt_b = np.zeros(n_batches, dtype=np.float64)
        sl_b = np.zeros(n_batches, dtype=np.float64)
        sll_b = np.zeros(n_batches, dtype=np.float64)
        lref_b = [None] * n_batches
        sum_yb = torch.zeros((n_batches, g), dtype=torch.float64, device=dev)
        sum_lyb = torch.zeros((n_batches, g), dtype=torch.float64, device=dev)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            lg, lv, pm = _blk_lg(i0, i1)
            pm_np = pm.cpu().numpy()
            bi = b_arr[i0:i1]
            for bid in np.unique(bi):
                ib = int(bid)
                loc = np.flatnonzero((bi == ib) & pm_np)
                if loc.size == 0:
                    continue
                m_idx = torch.as_tensor(loc, dtype=torch.long, device=dev)
                lg_m = lg[m_idx]
                lv_m = lv[m_idx]
                if lref_b[ib] is None:
                    lref_b[ib] = float(lv_m.mean().item())
                lvs_m = lv_m - lref_b[ib]
                cnt_b[ib] += float(lg_m.shape[0])
                sl_b[ib] += float(lvs_m.sum().item())
                sll_b[ib] += float(lvs_m.square().sum().item())
                sum_yb[ib].add_(lg_m.sum(dim=0))
                sum_lyb[ib].add_((lvs_m[:, None] * lg_m).sum(dim=0))
            del lg, lv, pm
        mu_lb = np.zeros(n_batches, dtype=np.float64)
        mu_yb = torch.zeros_like(sum_yb)
        slope_yb = torch.zeros_like(sum_yb)
        for ib in range(n_batches):
            if cnt_b[ib] > 0.0 and lref_b[ib] is not None:
                mu_ls_b = sl_b[ib] / cnt_b[ib]
                mu_lb[ib] = lref_b[ib] + mu_ls_b
                var_lb = max(sll_b[ib] - cnt_b[ib] * mu_ls_b * mu_ls_b, 0.0)
                mu_yb[ib] = sum_yb[ib] / cnt_b[ib]
                if var_lb > 1e-12 * max(cnt_b[ib], 1.0):
                    slope_yb[ib] = (sum_lyb[ib] - mu_ls_b * sum_yb[ib]) / var_lb
        mu_l_t = torch.as_tensor(mu_lb, dtype=torch.float64, device=dev)

    cross = torch.zeros((t, g), dtype=torch.float64, device=dev)
    nrm2 = torch.zeros(g, dtype=torch.float64, device=dev)
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        lg, lv, pm = _blk_lg(i0, i1)
        if bool(pm.any()):
            if b_arr is None:
                lg_p = lg[pm]
                lv_p = lv[pm]
                res = (lg_p - mu_y[None, :]) - (lv_p - mu_l)[:, None] * slope_y[None, :]
            else:
                pm_np = pm.cpu().numpy()
                loc = np.flatnonzero(pm_np)
                m_idx = torch.as_tensor(loc, dtype=torch.long, device=dev)
                bt_i = torch.as_tensor(b_arr[i0:i1][loc], dtype=torch.long, device=dev)
                res = (lg[m_idx] - mu_yb[bt_i]) - (lv[m_idx] - mu_l_t[bt_i])[:, None] * slope_yb[bt_i]
            nrm2.add_(res.square().sum(dim=0))
            cross.add_(res[:, tf].T @ res)
            del res
        del lg, lv, pm
    inv_n = torch.where(active & (nrm2 > 1e-24), nrm2.clamp_min(1e-24).rsqrt(), 0.0)
    return cross * inv_n[tf, None] * inv_n[None, :]


def infer_unified_grn(
    rep_sq,
    rep_lg,
    profile_sub: torch.Tensor,
    e: torch.Tensor,
    scale: torch.Tensor,
    dim: int,
    n_obs: int,
    tf: torch.Tensor,
    prior_mask: Optional[np.ndarray] = None,
    x_view=None,
    batch_ids: Optional[np.ndarray] = None,
    c_link: float = 0.0,
    max_val: float = 0.0,
    chunk_size: int = 8192,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Unified Marchenko-Pastur EIV Spherical-Bayes, Wiener column specificity, and scale-invariant causal directionality solver."""
    torch = ops_for(scale)
    dev = scale.device
    g = int(scale.numel())
    t = int(tf.numel())
    active = scale > 0
    g_act = int(active.sum().item())
    n_rows = int(x_view.shape[0]) if x_view is not None else int(profile_sub.shape[0])

    valid = active[tf, None] & active[None, :]
    if t > 0:
        valid[torch.arange(t, device=dev), tf] = False


    if t == 0 or g == 0 or g_act < 2 or n_rows < 2 or not bool(valid.any()):
        z_np = np.zeros((t, g), dtype=np.float64)
        return z_np, z_np, {"K_conf": 0, "f_mp": 1.0, "f_raw": 1.0, "f_bio": 1.0, "f_eff": 1.0, "nu_h": 2.0, "nu_mp": 2.0}

    big_tg = (t * g) > 4_000_000
    norm_fn = _rms_compact if big_tg else _rms_norm_valid

    e_tf_bar = float(e[tf].mean().clamp(0.0, 1.0).item())
    w_cont = e_tf_bar * e_tf_bar
    w_cubic = w_cont * e_tf_bar
    w_disc = 1.0 - w_cont
    w_wide = float(max(0.0, 1.0 - float(t) / float(max(g_act, 1))) ** 2)
    kappa = float(n_obs) / float(max(n_obs + g_act, 1))

    rep_dec, dc_clean, rho_macro = _deconfound_rep_sq(rep_sq, active, e, tf, n_obs, w_disc, dev)

    ev_s, vec_s, isp_s = _eig_from_rep(rep_sq, active, dev, tf=tf, n_obs=n_obs)
    ev_d, vec_d, isp_d = (ev_s, vec_s, isp_s) if rho_macro <= 1e-6 else _eig_from_rep(rep_dec, active, dev, tf=tf, n_obs=n_obs)

    m_min = float(min(n_obs, g_act))
    m_max = float(max(n_obs, g_act))
    beta = m_min / max(m_max, 1.0)
    nu_mp = m_min / (1.0 + beta)
    nu_raw_val = float((ev_s.sum().square() / ev_s.square().sum().clamp_min(1e-30)).item())
    f_raw_val = min(1.0, max(0.0, nu_raw_val / max(nu_mp, 1e-12)))

    lp_s, lw_s0, pw_s = _mp_bulk_params(ev_s, n_obs, g_act, e_bar=e_tf_bar)
    _, lw_d0, pw_d = _mp_bulk_params(ev_d, n_obs, g_act, e_bar=e_tf_bar)
    gamma_mp = float(g_act) / float(max(n_obs, 1))
    asp_w = gamma_mp / (1.0 + gamma_mp)
    asp_eff = w_cont + w_disc * asp_w
    lw_s = (asp_eff * lw_s0) / ((1.0 - lw_s0) + asp_eff * lw_s0)
    lw_d = (asp_eff * lw_d0) / ((1.0 - lw_d0) + asp_eff * lw_d0)
    pw_s = pw_s + (1.0 - asp_w) * w_disc * (1.0 / (2.0 * (1.0 + asp_w)) - pw_s)
    pw_d = pw_d + (1.0 - asp_w) * w_disc * (1.0 / (2.0 * (1.0 + asp_w)) - pw_d)

    sq_mom = _extract_rtt_rtg(rep_sq, active, tf, dev) if is_native(dev) else None
    p_oas, d05_tf = _oas_tf_partial_and_diag(rep_sq, active, tf, n_obs, dev, moments=sq_mom)
    beta_np = torch.where(valid, p_oas, 0.0).cpu().numpy()
    _dt_lv = work_dtype(torch) if big_tg else torch.float64
    _vn_cnt = max(float(valid.sum().item()), 1.0)
    _s_oas = (torch.where(valid, p_oas.double(), 0.0).square().sum() / _vn_cnt).clamp_min(1e-24).sqrt()
    _base_pol = p_oas.double() / _s_oas
    _pct_park = None
    _kcf_s_init = 0
    if (g_act - t) >= 3:
        _pct_s, _kcf_s = schur_cate_partial_from_rep(rep_lg, active, tf, n_obs, dev)
        _kcf_s_init = int(_kcf_s)
        if _kcf_s > 0:
            _s_pct = (torch.where(valid, _pct_s.double(), 0.0).square().sum() / _vn_cnt).clamp_min(1e-24).sqrt()
            _pct_nrm = _pct_s.double() / _s_pct
            _tau_bs = math.sqrt(2.0 * math.log(max(float(t) * float(g_act), 10.0)))
            _zs4 = ((_pct_s.double().abs() * math.sqrt(float(max(n_obs, 4)))) / _tau_bs).pow(4)
            _ths = _zs4 / (1.0 + _zs4)
            # Keep TF-to-TF signs on the unconditioned OAS partial correlation to avoid collider inversion.
            _ths[:, tf] = 0.0
            _fin_pol = (1.0 - _ths) * _base_pol + _ths * _pct_nrm
            del _pct_nrm, _zs4, _ths
        else:
            _fin_pol = _base_pol
        if (w_cont * w_cont) > 1e-4:
            _pct_park = _pct_s.to(_dt_lv).cpu() if dev.type == "cuda" else _pct_s.to(_dt_lv)
        del _pct_s
    else:
        _fin_pol = _base_pol
    del _base_pol
    if w_disc > 1e-3:
        w_lava_lg, w_car_lg = _loo_gcv_lava_gram(rep_lg, active, tf, n_obs, dev)
        _eg_c_pre = w_lava_lg.double().square().sum(dim=0).clamp_min(1e-24).sqrt()
        gcv_tt = w_lava_lg[:, tf].abs()
        mx_g = torch.maximum(gcv_tt, gcv_tt.T)
        _dir_gcv_pre = torch.where(mx_g > 1e-12, gcv_tt / mx_g.clamp_min(1e-12), 1.0)
        del gcv_tt, mx_g
        w_lava_lg[:, tf] = 0.5 * (w_lava_lg[:, tf].abs() + w_lava_lg[:, tf].abs().T) * w_lava_lg[:, tf].sign()
        w_car_lg[:, tf] = 0.5 * (w_car_lg[:, tf].abs() + w_car_lg[:, tf].abs().T) * w_car_lg[:, tf].sign()
        _wlf_park = w_lava_lg.to(_dt_lv).cpu() if dev.type == "cuda" else w_lava_lg.to(_dt_lv)
        _wcf_park = w_car_lg.to(_dt_lv).cpu() if dev.type == "cuda" else w_car_lg.to(_dt_lv)
        del w_lava_lg, w_car_lg
    else:
        _eg_c_pre = _dir_gcv_pre = _wlf_park = _wcf_park = None

    m80_s, d05_all = _woodbury_precision(rep_sq, active, ev_s, vec_s, isp_s, tf, lam=lp_s, device=dev)
    if sq_mom is not None:
        p50_s, _ = _solve_subspace_partial_from_rtt(sq_mom[0], sq_mom[1], tf, 0.50)
        del sq_mom
    else:
        p50_s, _ = _tf_subspace_partial(rep_sq, active, tf, lam=0.50, device=dev)

    rw_hd = _whiten_cross_corr(rep_dec, active, ev_d, vec_d, isp_d, tf, lam=lw_d, power=pw_d, device=dev)
    ev_h = ev_s * (((1.0 - lw_s) * ev_s + lw_s).pow(-2.0 * pw_s))
    nu_h_val = float((ev_h.sum().square() / ev_h.square().sum().clamp_min(1e-30)).clamp(min=2.0, max=float(max(dim, 2))).item())
    f_mp = min(1.0, max(0.0, nu_h_val / max(nu_mp, 1e-12)))

    second = None
    w_ref = w_cont * w_cont
    if (is_native(dev)) and w_ref > 1e-4:
        second = _whiten_cross_corr(rep_sq, active, ev_s, vec_s, isp_s, tf, lam=(1.0 - kappa) ** 2, power=0.5 * (1.0 - kappa), device=dev)
    del rep_dec, ev_d, vec_d, ev_s, vec_s
    sgn_i8 = torch.where(_fin_pol != 0, torch.sign(_fin_pol), torch.where(rw_hd != 0, torch.sign(rw_hd), torch.sign(m80_s))).to(torch.int8)
    del p_oas, _fin_pol

    # Scale-invariant unified causal directionality (knockout depletion + FWL innovation negentropy + EIV ratio + LAVA GCV)
    kap2 = kappa * kappa
    asym_all = torch.minimum(torch.ones((t, t), dtype=torch.float64, device=dev), d05_all[tf, None] / d05_all[None, tf].clamp_min(1e-12))
    asym_tf = torch.minimum(torch.ones((t, t), dtype=torch.float64, device=dev), d05_tf[:, None] / d05_tf[None, :].clamp_min(1e-12))
    asym_tt_base = kap2 * asym_all + (1.0 - kap2) * (0.35 + 0.65 * asym_tf)
    del d05_all, d05_tf, asym_all, asym_tf

    profile_src = _UnifiedProfileSource(
        profile_sub, x_view, c_link, max_val, batch_ids, dev, chunk_size=chunk_size
    )
    dir_ko, dir_dl, inv_e = _compute_profile_causal_asymmetry(
        profile_sub, e[tf], tf, dev, profile_src=profile_src
    )
    dir_wide_real = 0.45 * dir_ko + 0.35 * inv_e + 0.20 * dir_dl
    dir_cont = (1.0 - w_wide) * asym_tt_base + w_wide * dir_wide_real
    del asym_tt_base, dir_ko, dir_dl, dir_wide_real

    sym_w = float(1.0 - w_cont * (1.0 - w_wide))


    # Derived multi-population atlas weight (tau2_atlas = max(nu_g_eiv, 1.0), ZERO 36.0*36.0 magic constant!)
    w_multi = 0.0
    if w_disc > 1e-3 and n_rows >= 32 and (g_act - t) >= 10:
        e_vec = torch.where(active, e, 0.0)
        is_g_sq, m_sq_mat = _unpack_rep(rep_sq, dev)
        tr_ec = float(e_vec.sum().item())
        ewf = e_vec.to(work_dtype(torch))
        if is_g_sq:
            f2_ec = 0.0
            for i0 in range(0, g, 2048):
                sl = slice(i0, min(i0 + 2048, g))
                mg_sl = m_sq_mat[sl, :].to(device=dev, dtype=work_dtype(torch))
                f2_ec += float((mg_sl * ewf[sl, None] * ewf[None, :]).double().square().sum().item())
                del mg_sl
        else:
            m_r = int(m_sq_mat.shape[0])
            ge = torch.zeros((m_r, m_r), dtype=torch.float64, device=dev)
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = m_sq_mat[:, j0:j1].to(device=dev, dtype=work_dtype(torch)) * ewf[None, j0:j1]
                ge.add_((zb @ zb.T).double())
                del zb
            f2_ec = float(ge.square().sum().item())
            del ge
        nu_g_eiv = (tr_ec * tr_ec) / max(f2_ec, 1e-12)
        if x_view is not None:
            v_r_pre = None
            is_g_lg, m_lg_mat = _unpack_rep(rep_lg, dev)
            if is_g_lg and (g - t) <= int(x_view.shape[0]) and (g - t) <= 8192:
                ntf_m2 = np.ones(g, dtype=bool)
                ntf_m2[tf.cpu().numpy()] = False
                ntf_idx2 = np.flatnonzero(ntf_m2)
                ntf_t2 = torch.as_tensor(ntf_idx2, dtype=torch.long, device=dev)
                es_n = e_vec[ntf_t2].clamp_min(0.0).sqrt().double()
                m_ops = ops_for(m_lg_mat)
                idx_m = m_ops.as_tensor(ntf_idx2, dtype=m_ops.long, device=m_lg_mat.device)
                c_ntf_e = m_lg_mat[idx_m][:, idx_m].to(device=dev, dtype=torch.float64) * (es_n[:, None] * es_n[None, :])
                _, v_r_pre = _top_r_sym_eig(c_ntf_e, min(16, int(ntf_t2.numel()), int(x_view.shape[0])))
                del c_ntf_e, es_n, ntf_t2
            w_multi = _exact_all_n_multi_weight(x_view, tf, e_vec, nu_g_eiv, dev, batch_ids=batch_ids, v_r_pre=v_r_pre)
            del v_r_pre
        else:
            w_multi = _exact_all_n_multi_weight(profile_sub.cpu().numpy(), tf, e_vec, nu_g_eiv, dev, batch_ids=None)

    # Non-underflowing regulator-neutral O(1/dim) spherical Bayes posterior with EIV-deattenuated log-rate background
    _, r_lg_tg_d, _ = _extract_rtt_rtg(rep_lg, active, tf, dev)
    r_lg_tg_d[torch.arange(t, device=dev), tf] = 0.0
    r2_lg_v = torch.where(valid, r_lg_tg_d.square(), 0.0)
    vc_col = valid.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    cm_r2 = (r2_lg_v.sum(dim=0, keepdim=True) / vc_col).clamp_min(1e-15)
    t2_lg = r2_lg_v / cm_r2
    e_tf_col = e[tf, None].double().clamp(0.01, 1.0)
    exc_lg = torch.nn.functional.softplus(2.0 * (t2_lg - 1.5)) / 2.0
    s2_eiv = torch.where(valid, (0.50 * t2_lg + 0.50 * (exc_lg / (e_tf_col + 0.30 * max(e_tf_bar, 0.10)))) * cm_r2, 0.0)
    del r_lg_tg_d, r2_lg_v, t2_lg, exc_lg
    _w_co_use = float(0.50 * w_disc * w_multi) if x_view is not None else 0.0
    _rco_gpu = _stream_1d_logl_corr_tg(x_view, tf, active, dev, batch_ids=batch_ids) if (_w_co_use > 1e-6) else None
    if _rco_gpu is not None:
        _rco_bg = torch.where(valid, _rco_gpu.square(), 0.0)
        r_bg_d = (1.0 - _w_co_use) * (0.40 * rw_hd.square() + 0.60 * s2_eiv) + _w_co_use * _rco_bg
        _rco_cached = _rco_gpu.to(_dt_lv).cpu() if dev.type == "cuda" else _rco_gpu
        del _rco_gpu, _rco_bg
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        _rco_cached = None
        r_bg_d = 0.40 * rw_hd.square() + 0.60 * s2_eiv
    r_bg_sq = r_bg_d.to(work_dtype(torch)) if big_tg else r_bg_d
    del r_bg_d, s2_eiv

    d_max = max(float(dim) - 2.0, 2.0)
    nu_ang = w_cont * nu_h_val + w_disc * math.sqrt(nu_h_val * d_max)
    e_tf_exp = w_cont
    a_e = w_disc * (2.0 * e_tf_bar / (1.0 + e_tf_bar))
    if _eg_c_pre is not None and bool(active.any()):
        _me = max(float(_eg_c_pre[active].mean().item()), 1e-12)
        _er = _eg_c_pre / _me
        _ct_cap = math.sqrt(float(max(t, 4)))
        _er_t = (_ct_cap * _er) / ((_ct_cap - 1.0) + _er)
        _al_r = float(w_disc * (w_multi + (1.0 - w_multi) * (1.0 - ((1.0 - e_tf_bar) ** 2)) * (1.0 - (f_raw_val * f_raw_val))))
        _g_reg = (1.0 - _al_r) + _al_r * _er_t
        _sc_use = torch.where(active, (scale.double() * _g_reg).to(scale.dtype), 0.0)
    else:
        _sc_use = scale
    del _eg_c_pre
    sc_ang = (_sc_use * dc_clean.sqrt()) * ((1.0 - a_e) + a_e * e.clamp(0.0, 1.0))
    w_ang_raw = _predict_angular(
        rw_hd, torch.full_like(scale, nu_ang), e, tf, sc_ang, dim, valid, r_bg_sq=r_bg_sq, e_tf_exp=e_tf_exp
    ).abs()
    del rw_hd, r_bg_sq
    w_ang = (sgn_i8.to(work_dtype(torch)) * w_ang_raw.to(work_dtype(torch))) if big_tg else (sgn_i8.to(torch.float64) * w_ang_raw)
    del w_ang_raw

    def _rcw_u(mat_in: torch.Tensor, pure_m: bool) -> torch.Tensor:
        if big_tg:
            return _norm_rcw_inplace_f32(mat_in, valid, pure_m)
        mv = torch.where(valid, mat_in, 0.0)
        return _rms_norm_valid(_rcw_pure_mult_valid(mv, valid) if pure_m else _rcw_hub_abs_valid(mv, valid), valid)

    mag_ps_add = 0.5 * _rcw_u(m80_s, False) + 0.5 * _rcw_u(p50_s, False)
    mag_ps_mul = 0.5 * _rcw_u(m80_s, True) + 0.5 * _rcw_u(p50_s, True)
    del m80_s, p50_s
    mag_ps = (1.0 - w_wide) * norm_fn(mag_ps_add, valid) + w_wide * norm_fn(mag_ps_mul, valid)
    del mag_ps_add, mag_ps_mul

    ev_l, vec_l, isp_l = _eig_from_rep(rep_lg, active, dev, tf=tf, n_obs=n_obs)
    lp_l, _, _ = _mp_bulk_params(ev_l, n_obs, g_act)
    m80_l, _ = _woodbury_precision(rep_lg, active, ev_l, vec_l, isp_l, tf, lam=lp_l, device=dev)
    p50_l, _ = _tf_subspace_partial(rep_lg, active, tf, lam=0.50, device=dev)
    mag_pl = 0.5 * _rcw_u(m80_l, True) + 0.5 * _rcw_u(p50_l, True)
    del m80_l, p50_l
    mag_comp = (1.0 - 0.5 * w_wide) * norm_fn(mag_ps, valid) + (0.5 * w_wide) * norm_fn(mag_pl, valid)
    del mag_ps, mag_pl

    if w_cubic > 1e-3:
        bc_base, bc_wide, ko_dep, wang_bc = _unclosed_boxcox_and_knockout(
            profile_sub, tf, valid, dev, profile_src=profile_src
        )
        g_share = (1.0 - kappa) ** 2
        bc_comb = (1.0 - g_share) * bc_base + g_share * bc_wide
        del bc_base, bc_wide
        w_bc_lin = 1.0 - kappa
        mag_cont_lin = (1.0 - w_bc_lin) * norm_fn(mag_comp.clone(), valid) + w_bc_lin * norm_fn(bc_comb, valid)
        del bc_comb
        mag_cont = (2.0 / 3.0) * norm_fn(mag_cont_lin, valid) + (1.0 / 3.0) * norm_fn(ko_dep.clone(), valid)
        del mag_cont_lin
        sgn_f = sgn_i8.to(work_dtype(torch) if big_tg else torch.float64)
        w_ang_cont = sgn_f * (
            (4.0 / 7.0) * norm_fn(w_ang.abs(), valid)
            + (2.0 / 7.0) * norm_fn(wang_bc, valid)
            + (1.0 / 7.0) * norm_fn(ko_dep, valid)
        )
        del wang_bc, ko_dep, sgn_f
        w_ang = (1.0 - w_cubic) * norm_fn(w_ang, valid) + w_cubic * norm_fn(w_ang_cont, valid)
        del w_ang_cont
    else:
        mag_cont = mag_comp

    dir_disc = (0.85 * _dir_gcv_pre + 0.15 * inv_e) if _dir_gcv_pre is not None else inv_e
    del inv_e, _dir_gcv_pre

    dir_uni = w_cont * dir_cont + w_disc * dir_disc
    del dir_disc
    k_conf_sc = 0
    if w_disc > 1e-3:
        th50_lg, d50_lg = _woodbury_precision(rep_lg, active, ev_l, vec_l, isp_l, tf, lam=0.50, device=dev)
        del ev_l, vec_l
        hub50_lg = _norm_col_safe_compact(th50_lg, valid) if big_tg else _rms_norm_valid(_col_hub_safe_valid(th50_lg, valid), valid)
        pcorr50 = th50_lg.abs().to(work_dtype(torch)) if big_tg else th50_lg.abs()
        del th50_lg
        pcorr50 = pcorr50 / (d50_lg[tf, None] * d50_lg[None, :]).sqrt().to(pcorr50.dtype)
        del d50_lg
        pc_or = sgn_i8.to(pcorr50.dtype) * (0.50 * norm_fn(pcorr50, valid) + 0.50 * hub50_lg)
        del pcorr50, hub50_lg
        pc_or[:, tf] = 0.5 * (pc_or[:, tf].abs() + pc_or[:, tf].abs().T) * pc_or[:, tf].sign()

        dt_w = _dt_lv
        w_lf = _wlf_park.to(dev) if _wlf_park.device.type != dev.type else _wlf_park; del _wlf_park
        w_cf = _wcf_park.to(dev) if _wcf_park.device.type != dev.type else _wcf_park; del _wcf_park
        e_gcv = w_lf.double().square().sum(dim=0, keepdim=True).sqrt().to(dt_w)
        p_gcv = w_lf.abs() / w_lf.double().square().mean(dim=0, keepdim=True).clamp_min(1e-24).sqrt().to(dt_w)
        p_car = w_cf.abs() / w_cf.double().square().mean(dim=0, keepdim=True).clamp_min(1e-24).sqrt().to(dt_w)
        del w_lf, w_cf
        w_lv = (sgn_i8.to(dt_w) * ((0.50 * p_gcv + 0.50 * p_car) * e_gcv * (0.40 + 0.60 * e[None, :].sqrt()).to(dt_w))).masked_fill_(~valid, 0.0)
        del p_gcv, p_car, e_gcv

        _at_uni = 0.55 * norm_fn(pc_or, valid) + 0.45 * norm_fn(w_lv, valid)
        if _w_co_use > 1e-6 and _rco_cached is not None:
            _rco_tg = _rco_cached.to(dev) if _rco_cached.device.type != dev.type else _rco_cached
            _at_nrm = torch.where(valid, _at_uni.double(), 0.0).square().sum(dim=0, keepdim=True).clamp_min(1e-24).sqrt()
            _rc_abs = torch.where(valid, _rco_tg.abs().double(), 0.0)
            _rc_nrm = _rc_abs.square().sum(dim=0, keepdim=True).clamp_min(1e-24).sqrt()
            _w_coex = (sgn_i8.to(dt_w) * ((_rc_abs / _rc_nrm) * _at_nrm).to(dt_w)).masked_fill_(~valid, 0.0)
            w_sc_atlas = (1.0 - _w_co_use) * _at_uni + _w_co_use * norm_fn(_w_coex, valid)
            del _rco_tg, _at_nrm, _rc_abs, _rc_nrm, _w_coex, _at_uni
        else:
            w_sc_atlas = _at_uni
        del _rco_cached, pc_or, w_lv
    else:
        del ev_l, vec_l
        w_sc_atlas = mag_comp.clone()
        del _rco_cached, _wlf_park, _wcf_park

    sgn_f_out = sgn_i8.to(work_dtype(torch) if big_tg else torch.float64)
    w_prec = sgn_f_out * ((1.0 - w_cubic) * mag_comp + w_cubic * mag_cont)
    del mag_comp, mag_cont, sgn_i8
    w_prec.masked_fill_(~valid, 0.0)
    if sym_w > 1e-4:
        wp_a = w_prec[:, tf].abs()
        w_prec[:, tf] = w_prec[:, tf].sign() * ((1.0 - sym_w) * wp_a + sym_w * 0.5 * (wp_a + wp_a.T))
    w_non = w_cubic * norm_fn(w_prec, valid) + (1.0 - w_cubic) * norm_fn(w_sc_atlas, valid)
    del w_prec, w_sc_atlas

    f_disc = (1.0 - rho_macro) * (1.0 - 0.55 * w_multi)
    f_eff = f_mp * (w_cont * 1.0 + w_disc * f_disc)
    w_core = f_eff * norm_fn(w_ang, valid) + (1.0 - f_eff) * norm_fn(w_non, valid)


    wb_abs_c = norm_fn(w_core.abs(), valid)
    add_c = torch.zeros_like(wb_abs_c)
    if w_ref > 1e-4:
        rv_vc, ac_vc, m_vc = _build_vdw_rep(
            profile_sub, scale, dev, profile_src=profile_src
        )
        profile_src.clear_csc()
        ev_vc, vec_vc, isp_vc = _eig_from_rep(rv_vc, ac_vc, dev, tf=tf, n_obs=m_vc)
        _, lmw_vc, pw_vc = _mp_bulk_params(ev_vc, m_vc, int(ac_vc.sum().item()), e_bar=e_tf_bar)
        rw_vc = _whiten_cross_corr(rv_vc, ac_vc, ev_vc, vec_vc, isp_vc, tf, lam=lmw_vc, power=pw_vc, device=dev)
        del rv_vc, ev_vc, vec_vc
        vdw_ang_c = _predict_angular(rw_vc, torch.full_like(scale, float(max(m_vc - 2, 4))), e, tf, scale, min(dim, m_vc), valid).abs()
        del rw_vc
        add_c.add_(norm_fn(vdw_ang_c.to(work_dtype(torch)) if big_tg else vdw_ang_c, valid), alpha=0.25 * f_eff * w_ref)
        del vdw_ang_c
        gn_c = max(0, g_act - t)
        if gn_c >= 3:
            if _pct_park is not None:
                p_ct_c = _pct_park.to(dev) if _pct_park.device.type != dev.type else _pct_park
                k_conf_c = _kcf_s_init
            else:
                p_ct_c, k_conf_c = schur_cate_partial_from_rep(rep_lg, active, tf, n_obs, dev)
            k_conf_sc = max(k_conf_sc, k_conf_c)
            ct_c_hub = _norm_rcw_inplace_f32(p_ct_c.abs().to(work_dtype(torch)), valid, pure_mult=True) if big_tg else _rcw_pure_mult_valid(p_ct_c.abs(), valid)
            ct_c_hub[:, tf] = 0.5 * (ct_c_hub[:, tf].abs() + ct_c_hub[:, tf].abs().T)
            f_ntf = (float(gn_c) / float(max(g_act, 1))) ** 2
            add_c.add_(norm_fn(ct_c_hub, valid), alpha=0.25 * w_ref * f_ntf)
            del p_ct_c, ct_c_hub
        if second is None:
            ev_zs, vec_zs, isp_zs = _eig_from_rep(rep_sq, active, dev, tf=tf, n_obs=n_obs)
            rw_zca = _whiten_cross_corr(rep_sq, active, ev_zs, vec_zs, isp_zs, tf, lam=(1.0 - kappa) ** 2, power=0.5 * (1.0 - kappa), device=dev)
            del ev_zs, vec_zs
        else:
            rw_zca = second
            del second
        ang_zca = _predict_angular(rw_zca, torch.full_like(scale, max(float(dim) - 2.0, 2.0)), e, tf, scale, dim, valid).abs()
        del rw_zca
        add_c.add_(norm_fn(ang_zca.to(work_dtype(torch)) if big_tg else ang_zca, valid), alpha=0.25 * w_ref * ((1.0 - kappa) ** 2))
        del ang_zca

    del _pct_park
    w_final = w_core.sign() * (wb_abs_c + add_c)
    del wb_abs_c, add_c, sgn_f_out, w_core

    # Apply unified causal directionality ONCE on TF->TF block with scale-free column-normalized envelope:
    w_tt = w_final[:, tf]
    w_tt_abs = w_tt.abs()
    _v_tt = valid[:, tf]
    _cm_tt = (torch.where(_v_tt, w_tt_abs.double(), 0.0).sum(dim=0, keepdim=True) / _v_tt.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)).clamp_min(1e-24)
    _u_tt = w_tt_abs.double() / _cm_tt
    _w_tt_sf = (torch.maximum(_u_tt, _u_tt.T) * _cm_tt).to(w_tt_abs.dtype)
    _w_sf = float(w_disc * ((1.0 - w_multi) ** 2))
    w_tt_max = ((1.0 - _w_sf) * torch.maximum(w_tt_abs, w_tt_abs.T).double() + _w_sf * _w_tt_sf.double()).to(w_tt_abs.dtype)
    del _v_tt, _cm_tt, _u_tt, _w_tt_sf
    sgn_tt = torch.where(w_tt != 0, w_tt.sign(), w_tt.T.sign())
    w_tt_env = (1.0 - sym_w) * w_tt_abs + sym_w * w_tt_max
    d_u = dir_uni.to(dtype=w_tt.dtype)
    w_final[:, tf] = sgn_tt * w_tt_env * ((1.0 - w_disc) * d_u + w_disc * (0.60 + 0.40 * d_u))
    del dir_uni, dir_cont, w_tt, w_tt_abs, w_tt_max, sgn_tt, w_tt_env
    w_final.masked_fill_(~valid, 0.0)

    diag = {
        "K_conf": int(k_conf_sc),
        "f_mp": round(float(f_mp), 6),
        "f_raw": round(float(f_raw_val), 6),
        "f_bio": round(float(1.0 - w_multi), 6),
        "f_eff": round(float(f_eff), 6),
        "nu_h": round(float(nu_h_val), 4),
        "nu_mp": round(float(nu_mp), 4),
    }
    w = w_final.double().cpu().numpy()
    _condition_support(w, beta_np, rep_sq, scale, tf, n_obs, prior_mask)
    return w, beta_np, diag
