"""Unit and regression tests for small-batch hierarchical exposure contrast and DOF propagation (Issue #11)."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy import sparse

from nomos import Nomos, _backend, _numpy as host


def _sim_multibatch_planted(
    D: int,
    per: int,
    seed: int = 0,
    G: int = 300,
    T: int = 24,
    log_depth: float = float(np.log(300.0)),
):
    """Simulate a multi-batch Poisson dataset with T planted TF->target edges."""
    rng = np.random.default_rng(seed)
    N = D * per
    batch = np.repeat(np.arange(D), per)
    z = rng.normal(size=(N, G))
    z[:, T : 2 * T] = 0.7 * z[:, :T] + (0.51 ** 0.5) * z[:, T : 2 * T]
    eta = (
        log_depth
        + rng.normal(0.0, 0.7, G)
        + 0.5 * z
        + rng.normal(0.0, 0.2, (D, G))[batch]
        + rng.normal(0.0, 0.25, (N, 1))
    )
    X = rng.poisson(np.exp(eta)).astype(np.float64)
    truth = np.zeros((T, G), dtype=bool)
    truth[np.arange(T), np.arange(T, 2 * T)] = True
    return X, batch, truth


def test_hierarchical_contrast_satterthwaite_dof_exact_dense_parity():
    """Verify O(B p^3) Satterthwaite DOF and resolved residuals match explicit dense N x N operator to < 1e-11."""
    from nomos._measurement import _Contrast

    rng = np.random.default_rng(12345)
    sizes = [1, 2, 3, 5, 10, 25, 4]  # unbalanced: singletons, tiny, medium, + all-empty batch
    code_np = np.concatenate([np.full(sz, b, dtype=np.int64) for b, sz in enumerate(sizes)])
    n = len(code_np)
    total_np = np.exp(rng.normal(np.log(1000.0), 0.6, size=n))
    # Mixed empty cells in batch 4 (r_int_b = 2) and all-empty batch 6
    total_np[np.where(code_np == 4)[0][:2]] = 0.0
    total_np[code_np == 6] = 0.0
    det_np = np.where(total_np > 0, rng.integers(30, 200, size=n).astype(np.float64), 0.0)

    total = host.as_tensor(total_np, dtype=host.float64)
    detected = host.as_tensor(det_np, dtype=host.float64)
    code = host.as_tensor(code_np, dtype=host.long)
    Y_np = rng.normal(size=(n, 12))
    Y = host.as_tensor(Y_np, dtype=host.float64)

    for w_det in (0.0, 0.35, 0.85):
        proj = _Contrast(total, detected, code, w_det=w_det)
        p = int(proj.z_all.shape[1])
        z_all_np = proj.z_all.numpy()
        for rho_modes in (None, [0.8] * proj.p_depth + ([0.4] if proj.has_det else [])):
            proj.finalize_hierarchical(rho_modes=rho_modes)
            tau_b_list = [tb.numpy() for tb in proj.hier_op["tau_b_list"]]

            # Build explicit dense N x N residual operator R = W - K A_pool^+ K^T
            P_int = np.zeros((n, n), dtype=np.float64)
            for grp, qi in zip(proj.groups, proj.q_ints):
                g_np = grp.numpy()
                qi_np = qi.numpy()
                P_int[np.ix_(g_np, g_np)] = qi_np @ qi_np.T
            W = np.eye(n, dtype=np.float64) - P_int
            K = np.zeros((n, p), dtype=np.float64)
            A_pool = np.diag(proj.lam_pool.numpy()).copy()
            eye_p = np.eye(p, dtype=np.float64)
            for grp, tb in zip(proj.groups, tau_b_list):
                g_np = grp.numpy()
                Zb = z_all_np[g_np]
                Gb = Zb.T @ Zb
                B_b = (tb[:, None] * Gb * tb[None, :]) + eye_p
                M_inv = (tb[:, None] * np.linalg.inv(B_b)) * tb[None, :]
                W[np.ix_(g_np, g_np)] -= Zb @ M_inv @ Zb.T
                Kb = Zb - Zb @ (M_inv @ Gb)
                K[g_np] = Kb
                A_pool = A_pool + Zb.T @ Kb
            R_dense = W - K @ np.linalg.pinv(0.5 * (A_pool + A_pool.T), rcond=1e-13) @ K.T
            R_dense = 0.5 * (R_dense + R_dense.T)

            ev_R = np.linalg.eigvalsh(R_dense)
            assert float(ev_R.min()) > -1e-11
            assert float(ev_R.max()) < 1.0 + 1e-11

            R2 = R_dense @ R_dense
            tr_r2 = float(np.trace(R2))
            tr_r4 = float((R2 * R2).sum())
            n_satt_ref = (tr_r2 * tr_r2) / tr_r4
            rel_dof = abs(proj.n_satt - n_satt_ref) / max(n_satt_ref, 1.0)
            assert rel_dof < 1e-11, f"w_det={w_det}, rho={rho_modes}: rel_dof={rel_dof:.2e}"

            # Check build_resolved_blocks matches R_dense @ Y to < 1e-11
            a_int = [[qi.T @ Y[grp] for grp, qi in zip(proj.groups, proj.q_ints)]]
            s_acc = [[proj.z_all[grp].T @ Y[grp] for grp in proj.groups]]
            blks = proj.build_resolved_blocks(a_int, s_acc)
            Y_fast = Y.clone()
            for grp, bg, coefs in blks:
                Y_fast[grp] -= bg @ coefs[0]
            Y_ref = R_dense @ Y_np
            rel_y = float(np.max(np.abs(Y_fast.numpy() - Y_ref)) / max(float(np.max(np.abs(Y_ref))), 1e-12))
            assert rel_y < 1e-11, f"w_det={w_det}, rho={rho_modes}: rel_y={rel_y:.2e}"


def test_hierarchical_contrast_nearly_closed_depth_translation_stability():
    """Hierarchical mode stays cancellation-free and scale/translation-stable on nearly closed depths (total = C + eps)."""
    from nomos._measurement import _Contrast

    d_base = np.linspace(1.0 - 1e-7, 1.0 + 1e-7, 320)
    code = host.as_tensor(np.arange(320, dtype=np.int64) % 4, dtype=host.long)
    det = host.ones(320, dtype=host.float64)
    rng = np.random.default_rng(404)
    Y = host.as_tensor(rng.normal(size=(320, 8)), dtype=host.float64)

    def _fit_and_residualize(tot_arr: np.ndarray):
        proj = _Contrast(host.as_tensor(tot_arr, dtype=host.float64), det, code, w_det=0.0)
        proj.finalize_hierarchical(rho_modes=None)
        a_int = [[qi.T @ Y[grp] for grp, qi in zip(proj.groups, proj.q_ints)]]
        s_acc = [[proj.z_all[grp].T @ Y[grp] for grp in proj.groups]]
        Y_res = Y.clone()
        for grp, bg, coefs in proj.build_resolved_blocks(a_int, s_acc):
            Y_res[grp] -= bg @ coefs[0]
        return proj, Y_res.numpy()

    p_ref, y_ref = _fit_and_residualize(d_base)
    assert p_ref.p_depth == 1
    for scale in (1024.0, float(2 ** 20), float(2 ** -36)):
        p_sc, y_sc = _fit_and_residualize(scale * d_base)
        assert p_sc.p_depth == 1, f"scale={scale}: spurious extra depth PCs ({p_sc.p_depth})"
        assert abs(p_sc.df_eff - p_ref.df_eff) < 1e-12
        np.testing.assert_allclose(y_sc, y_ref, rtol=1e-12, atol=1e-12)
    for scale in (1e6, 1e-12, 1e-40):
        # Non-power-of-2 rescaling introduces ~ulp(1)/1e-7 ~= 2.2e-9 mantissa rounding in d_base variation itself.
        p_sc, y_sc = _fit_and_residualize(scale * d_base)
        assert p_sc.p_depth == 1, f"scale={scale}: spurious extra depth PCs ({p_sc.p_depth})"
        assert abs(p_sc.df_eff - p_ref.df_eff) < 1e-10
        np.testing.assert_allclose(y_sc, y_ref, rtol=1e-8, atol=1e-8)

    # Even at 1e-10 relative spread around 1e6 (where naive 1/sz - mean(1/sz) suffers catastrophic cancellation):
    d_tight = 1e6 + np.linspace(-1e-4, 1e-4, 320)
    p_tight, y_tight = _fit_and_residualize(d_tight)
    assert p_tight.p_depth == 1, f"1e-10 relative spread created spurious PCs: {p_tight.p_depth}"
    assert abs(p_tight.df_eff - p_ref.df_eff) < 1e-6
    np.testing.assert_allclose(y_tight, y_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "D,per,min_tp",
    [
        (150, 2, 18),
        (100, 3, 22),
        (60, 5, 22),
        (50, 6, 22),
        (40, 8, 22),
        (33, 9, 22),
        (30, 10, 22),
        (15, 20, 22),
    ],
)
def test_small_batch_key_recovery_across_batch_sizes(D: int, per: int, min_tp: int):
    """Planted-edge recovery stays high with K_conf == 0 and FP == 0 across per = 2..20."""
    X, batch, truth = _sim_multibatch_planted(D, per, seed=10 + per, G=300, T=24)
    res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(24)), batch_key=batch, compute_fdr=True)
    assert np.all(np.isfinite(res.weights))
    assert np.all(np.isfinite(res.evalues))
    assert int(res.diagnostics["K_conf"]) == 0, f"{D}x{per}: spurious K_conf={res.diagnostics['K_conf']}"
    tp = int((res.selected & truth).sum())
    fp = int((res.selected & ~truth).sum())
    assert fp == 0, f"{D}x{per}: unexpected FP={fp}"
    assert tp >= min_tp, f"{D}x{per}: expected >= {min_tp}/24 TP, got {tp}"


def test_single_sample_and_mixed_tiny_batches():
    """All-singleton batches return finite zeros; mixed 10x20 + 25x2 + 50x1 keeps high recall, K_conf=0, w_multi < 0.05."""
    # (a) Degenerate all-singleton batches (per = 1)
    X1, b1, _ = _sim_multibatch_planted(100, 1, seed=5, G=120, T=12)
    r1 = Nomos(device="cpu", seed=42).fit(X1, tf_names=list(range(12)), batch_key=b1, compute_fdr=True)
    assert np.all(np.isfinite(r1.weights))
    assert float(np.max(np.abs(r1.weights))) == 0.0
    assert int(r1.selected.sum()) == 0
    assert int(r1.diagnostics["K_conf"]) == 0

    # (b) Mixed 10x20 + 25x2 + 50x1
    rng = np.random.default_rng(17)
    sizes = [20] * 10 + [2] * 25 + [1] * 50
    batch = np.concatenate([np.full(s, b) for b, s in enumerate(sizes)])
    N, D, G, T = len(batch), len(sizes), 300, 24
    z = rng.normal(size=(N, G))
    z[:, T : 2 * T] = 0.7 * z[:, :T] + (0.51 ** 0.5) * z[:, T : 2 * T]
    eta = (
        np.log(300.0)
        + rng.normal(0.0, 0.7, G)
        + 0.5 * z
        + rng.normal(0.0, 0.2, (D, G))[batch]
        + rng.normal(0.0, 0.25, (N, 1))
    )
    X = rng.poisson(np.exp(eta)).astype(np.float64)
    truth = np.zeros((T, G), dtype=bool)
    truth[np.arange(T), np.arange(T, 2 * T)] = True

    rm = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), batch_key=batch, compute_fdr=True)
    assert np.all(np.isfinite(rm.weights))
    assert int(rm.diagnostics["K_conf"]) == 0
    wm = 1.0 - float(rm.diagnostics["f_bio"])
    assert wm < 0.05, f"Mixed singleton/pair batch leaked w_multi={wm:.4f}"
    assert int((rm.selected & ~truth).sum()) == 0
    assert int((rm.selected & truth).sum()) >= 20


def test_wmulti_calibration_tiny_batches_and_multilineage_preservation():
    """w_multi stays < 0.05 on single-lineage per=2,3 shallow/dual counts while remaining > 0.5 on multi-lineage atlases."""
    # (a) Single-lineage shallow counts at per=2 (including dual 20x2 & 40x2) and per=3
    for D, per in ((20, 2), (40, 2), (150, 2), (100, 3)):
        X, batch, _ = _sim_multibatch_planted(D, per, seed=200 + D + per, G=300, T=24, log_depth=float(np.log(3.0)))
        r = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(24)), batch_key=batch, compute_fdr=False)
        wm = 1.0 - float(r.diagnostics["f_bio"])
        assert wm < 0.05, f"Single-lineage {D}x{per} leaked w_multi={wm:.4f} (expected < 0.05)"

    # (b) Multi-lineage multi-batch atlas (18 sparse lineages across 2 batches) preserves w_multi > 0.5
    rng = np.random.default_rng(2027)
    n_lin, n_per = 18, 45
    n_tot, g_tot, t_tot = n_lin * n_per, 800, 36
    lin = np.repeat(np.arange(n_lin), n_per)
    rate = np.full((n_tot, g_tot), 0.04, dtype=np.float64)
    for k in range(n_lin):
        m_lin = lin == k
        rate[np.ix_(m_lin, np.arange(k * 2, (k + 1) * 2))] += 3.0
        rate[np.ix_(m_lin, np.arange(t_tot + k * 30, t_tot + (k + 1) * 30))] += 3.0
    X_atlas = rng.poisson(rate).astype(np.float32)

    batch_2 = np.arange(n_tot) % 2
    ra = Nomos(device="cpu", seed=42).fit(X_atlas, tf_names=list(range(t_tot)), batch_key=batch_2, compute_fdr=False)
    wm_a = 1.0 - float(ra.diagnostics["f_bio"])
    assert wm_a > 0.5, f"Multi-lineage multi-batch atlas lost w_multi={wm_a:.4f} (expected > 0.5)"


@pytest.mark.parametrize("D,per", [(60, 5), (40, 8)])
def test_two_chemistry_batch_confounded_null_small_batches(D: int, per: int):
    """Opposite depth slopes across two chemistries yield 0 FP and strong weight reduction vs batch_key=None."""
    N, G, T = D * per, 300, 24
    batch = np.repeat(np.arange(D), per)
    chem = np.where(batch < D // 2, 1.0, -1.0)
    conf_pairs = [(k, T + k) for k in range(4)]
    bg_mask = np.ones((T, G), dtype=bool)
    bg_mask[np.arange(T), np.arange(T)] = False
    for t_i, g_i in conf_pairs:
        bg_mask[t_i, g_i] = False

    w_no_list, w_bk_list, w_bg_list = [], [], []
    for sd in (88, 89, 90):
        rng = np.random.default_rng(sd + per)
        depth = rng.normal(0.0, 0.6, size=(N, 1))
        eta = (
            np.log(300.0)
            + rng.normal(0.0, 0.7, G)
            + 0.5 * rng.normal(size=(N, G))
            + rng.normal(0.0, 0.2, (D, G))[batch]
            + depth
        )
        for t_i, g_i in conf_pairs:
            eta[:, t_i] += 0.7 * chem * depth[:, 0]
            eta[:, g_i] += 0.7 * chem * depth[:, 0]
        X = rng.poisson(np.exp(eta)).astype(np.float64)

        r_no = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), compute_fdr=False)
        r_bk = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), batch_key=batch, compute_fdr=True)
        assert int(r_bk.selected.sum()) == 0, f"{D}x{per} seed={sd} 2-chem null leaked {int(r_bk.selected.sum())} FP"

        w_no_list.append(float(np.mean([abs(r_no.weights[t_i, g_i]) for t_i, g_i in conf_pairs])))
        w_bk_list.append(float(np.mean([abs(r_bk.weights[t_i, g_i]) for t_i, g_i in conf_pairs])))
        w_bg_list.append(float(np.abs(r_bk.weights[bg_mask]).mean()))

    w_no_conf = float(np.mean(w_no_list))
    w_bk_conf = float(np.mean(w_bk_list))
    w_bk_bg = float(np.mean(w_bg_list))
    assert w_bk_conf < 0.50 * w_no_conf, f"{D}x{per}: batch_key did not suppress 2-chem slopes ({w_bk_conf:.2f} vs {w_no_conf:.2f})"
    assert w_bk_conf < 2.2 * w_bk_bg, f"{D}x{per}: residual 2-chem weight too high ({w_bk_conf:.2f} vs bg {w_bk_bg:.2f})"


def test_mixed_large_and_small_batch_design():
    """Mixed large + small batches (2x300 + 60x3) stay finite with high recall and 0 FP across shallow & deep depth."""
    sizes = [300, 300] + [3] * 60
    batch = np.concatenate([np.full(s, b) for b, s in enumerate(sizes)])
    N, D, G, T = len(batch), len(sizes), 200, 16
    truth = np.zeros((T, G), dtype=bool)
    truth[np.arange(T), np.arange(T, 2 * T)] = True

    for log_depth, min_tp in ((float(np.log(3.0)), 8), (float(np.log(300.0)), 15)):
        rng = np.random.default_rng(701 if log_depth < 2.0 else 702)
        z = rng.normal(size=(N, G))
        z[:, T : 2 * T] = 0.7 * z[:, :T] + (0.51 ** 0.5) * z[:, T : 2 * T]
        eta = (
            log_depth
            + rng.normal(0.0, 0.7, G)
            + 0.5 * z
            + rng.normal(0.0, 0.2, (D, G))[batch]
            + rng.normal(0.0, 0.25, (N, 1))
        )
        X = rng.poisson(np.exp(eta)).astype(np.float64)
        res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), batch_key=batch, compute_fdr=True)
        assert np.all(np.isfinite(res.weights))
        assert int(res.diagnostics["K_conf"]) == 0
        assert int((res.selected & ~truth).sum()) == 0
        assert int((res.selected & truth).sum()) >= min_tp


@pytest.mark.parametrize("D,per", [(60, 3), (30, 6)])
def test_small_batch_key_with_perturbation_key(D: int, per: int):
    """batch_key + perturbation_key with small control batches (per=3, 6) recovers planted edges with 0 FP."""
    rng = np.random.default_rng(500 + per)
    G, T = 200, 12
    n_ctrl = D * per
    n_arm = 4
    n_per_arm = 40
    n_tot = n_ctrl + n_arm * n_per_arm
    batch_ctrl = np.repeat(np.arange(D), per)
    batch_trt = np.arange(n_arm * n_per_arm) % D
    batch_all = np.concatenate([batch_ctrl, batch_trt])
    gnames = [f"G{i}" for i in range(G)]
    pert_all = np.array(["control"] * n_ctrl + [gnames[k] for k in range(n_arm) for _ in range(n_per_arm)], dtype=object)

    z = rng.normal(size=(n_tot, G))
    z[:, T : 2 * T] = 0.7 * z[:, :T] + (0.51 ** 0.5) * z[:, T : 2 * T]
    eta = (
        np.log(200.0)
        + rng.normal(0.0, 0.6, G)
        + 0.5 * z
        + rng.normal(0.0, 0.2, (D, G))[batch_all]
        + rng.normal(0.0, 0.25, (n_tot, 1))
    )
    # Apply genuine knockdown to perturbed TFs and their planted targets
    for k in range(n_arm):
        m_arm = pert_all == gnames[k]
        eta[m_arm, k] -= 2.5
        eta[m_arm, T + k] -= 1.2
    X = rng.poisson(np.exp(eta)).astype(np.float64)
    truth = np.zeros((T, G), dtype=bool)
    truth[np.arange(T), np.arange(T, 2 * T)] = True

    model = Nomos(device="cpu", seed=42)
    res = model.fit(
        X,
        tf_names=gnames[:T],
        gene_names=gnames,
        batch_key=batch_all,
        perturbation_key=pert_all,
        control_label="control",
        compute_fdr=True,
    )
    assert np.all(np.isfinite(res.weights))
    assert int(res.diagnostics["K_conf"]) == 0
    assert int((res.selected & ~truth).sum()) == 0
    assert int((res.selected & truth).sum()) >= 9
    shift = model.simulate_perturbation({gnames[0]: -1.0}, as_series=False)
    assert np.all(np.isfinite(shift))


def test_small_batch_key_with_groupby_fdr_and_prior_mask():
    """batch_key + groupby + compute_fdr=True + prior_mask with small per-stratum batches stays finite and calibrated."""
    X_a, b_a, truth_a = _sim_multibatch_planted(30, 3, seed=31, G=120, T=12)
    X_b, b_b, truth_b = _sim_multibatch_planted(24, 5, seed=32, G=120, T=12)
    X = np.vstack([X_a, X_b])
    batch = np.concatenate([b_a, b_b + 100])
    groups = np.array(["stateA"] * len(b_a) + ["stateB"] * len(b_b))
    gnames = [f"G{i}" for i in range(120)]
    prior_mask = np.ones((12, 120), dtype=bool)
    prior_mask[np.arange(12), np.arange(12)] = False
    # Restrict 20 non-planted background targets to exercise _condition_support with n_dof
    prior_mask[:6, 60:80] = False

    model = Nomos(device="cpu", seed=42)
    res = model.fit(
        X,
        tf_names=gnames[:12],
        gene_names=gnames,
        batch_key=batch,
        groupby=groups,
        prior_mask=prior_mask,
        compute_fdr=True,
    )
    assert np.all(np.isfinite(res.weights))
    assert np.all(np.isfinite(res.evalues))
    for st, truth in (("stateA", truth_a), ("stateB", truth_b)):
        ws = np.asarray(res.cell_state_regulons(st))
        assert np.all(np.isfinite(ws))
        assert float(np.max(np.abs(ws))) > 0.1, f"Stratum {st} collapsed to zero weights"
        assert float(np.max(np.abs(ws[~prior_mask]))) == 0.0
        sh = model.simulate_perturbation({gnames[0]: 1.0}, state=st, as_series=False)
        assert np.all(np.isfinite(sh))
        st_idx = res.state_names.index(st)
        ev_s = np.asarray(res.state_evalues[st_idx])
        sel_s = np.asarray(res.state_selected[st_idx])
        assert np.all(np.isfinite(ev_s))
        assert int((sel_s & ~truth).sum()) == 0


def test_multibatch_small_batch_row_order_and_primal_dual_parity():
    """Verify row-permutation invariance (< 1e-6) and Primal vs Dual parity (< 1e-9) under multi-batch EB activation."""
    import nomos._measurement as _mm
    from nomos._evidence import conditional_ranks, qvalues
    from nomos._response import infer_unified_grn

    # Build N=239 < G=240 multi-batch matrix (39x6 + 1x5) with 4-pair 2-chem signal so EB actively fires
    rng = np.random.default_rng(321)
    n, g, t = 239, 240, 16
    batch = np.concatenate([np.full(6, b, dtype=np.int64) for b in range(39)] + [np.full(5, 39, dtype=np.int64)])
    chem = np.where(batch < 20, 1.0, -1.0)
    depth = rng.normal(0.0, 0.5, size=(n, 1))
    z = rng.normal(size=(n, g))
    z[:, t : 2 * t] = 0.7 * z[:, :t] + (0.51 ** 0.5) * z[:, t : 2 * t]
    eta = np.log(300.0) + rng.normal(0.0, 0.7, g) + 0.45 * z + rng.normal(0.0, 0.2, (40, g))[batch] + depth
    for k in range(4):
        eta[:, k] += 0.75 * chem * depth[:, 0]
        eta[:, t + 20 + k] += 0.75 * chem * depth[:, 0]
    X = rng.poisson(np.exp(eta)).astype(np.float64)

    # (a) Row-permutation invariance
    perm = rng.permutation(n)
    r0 = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t)), batch_key=batch, compute_fdr=True)
    r1 = Nomos(device="cpu", seed=42).fit(X[perm], tf_names=list(range(t)), batch_key=batch[perm], compute_fdr=True)
    assert float(np.max(np.abs(r0.weights - r1.weights))) < 1e-6
    assert int(np.sum(r0.selected != r1.selected)) == 0

    # (b) Dual (natural N < G) vs Forced Primal parity
    dev = host.CPU
    tf = np.arange(t, dtype=np.int64)
    tf_t = host.as_tensor(tf, dtype=host.long, device=dev)
    inc = np.ones((t, g), dtype=bool)
    inc[np.arange(t), tf] = False

    xv_d = _mm._ActiveColumnView(X, np.arange(g, dtype=np.int64))
    zsq_d, zlg_d, ps_d, e_d, sc_d, dim_d, _, _, fb_d = _mm.measure_expression(
        xv_d, batch, dev, chunk_size=8192, compute_fdr=True, tf_idx=tf
    )
    fb_d = fb_d() if callable(fb_d) else fb_d
    w_d, _, _ = infer_unified_grn(zsq_d, zlg_d, ps_d, e_d, sc_d, dim_d, n, tf_t, n_eff=dim_d)
    ev_d = conditional_ranks(fb_d, n, tf, inc, dev, weights_ref=w_d, e_tf_bar=float(e_d[tf_t].mean().item()), e_rel=e_d)
    sel_d = qvalues(ev_d, inc) <= 0.05

    with open(_mm.__file__, encoding="utf-8") as f_m:
        src_m = f_m.read()
    assert "    if n < g:" in src_m
    ns_p = {"__name__": "nomos._measurement", "__package__": "nomos"}
    exec(compile(src_m.replace("    if n < g:", "    if False:"), _mm.__file__, "exec"), ns_p)
    xv_p = ns_p["_ActiveColumnView"](X, np.arange(g, dtype=np.int64))
    zsq_p, zlg_p, ps_p, e_p, sc_p, dim_p, _, _, fb_p = ns_p["measure_expression"](
        xv_p, batch, dev, chunk_size=8192, compute_fdr=True, tf_idx=tf
    )
    fb_p = fb_p() if callable(fb_p) else fb_p
    w_p, _, _ = infer_unified_grn(zsq_p, zlg_p, ps_p, e_p, sc_p, dim_p, n, tf_t, n_eff=dim_p)
    ev_p = conditional_ranks(fb_p, n, tf, inc, dev, weights_ref=w_p, e_tf_bar=float(e_p[tf_t].mean().item()), e_rel=e_p)
    sel_p = qvalues(ev_p, inc) <= 0.05

    assert dim_d == dim_p
    assert fb_d[8]["n_eff_contrast"] == fb_p[8]["n_eff_contrast"]
    assert fb_d[8]["n_eff_ln"] == fb_p[8]["n_eff_ln"]
    assert abs(fb_d[8]["proj_df"] - fb_p[8]["proj_df"]) < 1e-12
    rel_w = float(np.linalg.norm(w_d - w_p) / max(np.linalg.norm(w_p), 1e-12))
    assert rel_w < 1e-9, f"Multi-batch Dual vs Primal rel_W={rel_w:.2e}"
    assert int((sel_d ^ sel_p).sum()) == 0


def test_single_batch_key_matches_batch_key_none_bit_exact():
    """batch_key=None and constant single-batch key take the exact legacy path with 0.0 drift."""
    rng = np.random.default_rng(77)
    X_dense, _, _ = _sim_multibatch_planted(10, 20, seed=7, G=120, T=12)
    X_sparse = rng.poisson(0.3, size=(180, 120)).astype(np.float64)
    X_sparse[:, 12:18] += rng.poisson(0.8, size=(180, 6)) * (X_sparse[:, :6] > 0)

    for X in (X_dense, X_sparse):
        b1 = np.array(["B0"] * X.shape[0], dtype=object)
        r_none = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(12)), compute_fdr=True)
        r_one = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(12)), batch_key=b1, compute_fdr=True)
        assert float(np.max(np.abs(r_none.weights - r_one.weights))) == 0.0
        assert float(np.max(np.abs(r_none.evalues - r_one.evalues))) == 0.0
        assert int(np.sum(r_none.selected != r_one.selected)) == 0
        assert int(r_none.diagnostics["dim"]) == int(r_one.diagnostics["dim"])


def test_oas_tf_rich_small_batch_no_sign_flip_or_cholesky_crash():
    """When T > 3 * n_dof, OAS shrinkage must stay < 1.0 (preserving positive signs & avoiding Cholesky LinAlgError)."""
    from nomos._response import _oas_tf_partial_and_diag

    # (a) Direct OAS Cholesky safety when t >> n_obs
    rng_d = np.random.default_rng(101)
    n_d, g_d, t_d = 8, 60, 40
    z_d = rng_d.normal(size=(n_d, g_d))
    z_d -= z_d.mean(axis=0, keepdims=True)
    z_d /= np.maximum(np.linalg.norm(z_d, axis=0, keepdims=True), 1e-12)
    z_t = host.as_tensor(z_d, dtype=host.float64)
    p_oas, d05 = _oas_tf_partial_and_diag(
        ("dual_factor", z_t), host.ones(g_d, dtype=host.bool), host.arange(t_d, dtype=host.long), 6, host.CPU
    )
    assert bool(host.isfinite(p_oas).all()) and bool(host.isfinite(d05).all())

    # (b) End-to-end TF-rich small-batch panel (30x5, N=150, T=350, G=400, 10 planted positive edges)
    rng = np.random.default_rng(1003)
    D, per, G, T = 30, 5, 400, 350
    N = D * per
    batch = np.repeat(np.arange(D), per)
    z = rng.normal(size=(N, G))
    for k in range(10):
        z[:, T + k] = 0.85 * z[:, k] + (1.0 - 0.85 ** 2) ** 0.5 * z[:, T + k]
    eta = np.log(300.0) + rng.normal(0.0, 0.5, G) + 0.5 * z + rng.normal(0.0, 0.2, (D, G))[batch] + rng.normal(0.0, 0.2, (N, 1))
    X = rng.poisson(np.exp(eta)).astype(np.float64)

    res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), batch_key=batch, compute_fdr=True)
    assert np.all(np.isfinite(res.weights))
    assert np.all(np.isfinite(res.evalues))
    planted_w = np.array([res.weights[k, T + k] for k in range(10)])
    planted_e = np.array([res.evalues[k, T + k] for k in range(10)])
    assert np.all(planted_w > 30.0), f"Planted positive edges flipped or collapsed: {planted_w}"
    assert np.all(planted_e > 0.0), f"Sign mismatch wiped out e-values: {planted_e}"
    truth = np.zeros((T, G), dtype=bool)
    truth[np.arange(10), np.arange(T, T + 10)] = True
    assert int((res.selected & ~truth).sum()) == 0


def test_hierarchical_contrast_rank_deficient_and_large_n_stability():
    """Rank-deficient G_b + extreme rho=1e8 and large n_b=250k stay cancellation-free, PSD, and within rank bounds."""
    from nomos._measurement import _Contrast

    # (a) 2-batch design with rank-1 G_0 (2-value library size in batch 0, smooth in batch 1): df_eff <= 2 + 1 + 4 = 7
    for n0, n1, rho_val in ((200, 200, 1e8), (50_000, 50_000, 1e8), (250_000, 250_000, None)):
        rng = np.random.default_rng(77)
        tot0 = np.where(np.arange(n0) % 2 == 0, 500.0, 1500.0)
        tot1 = np.exp(rng.normal(np.log(1000.0), 0.5, size=n1))
        total = host.as_tensor(np.concatenate([tot0, tot1]), dtype=host.float64)
        det = host.ones_like(total)
        code = host.as_tensor(np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)]), dtype=host.long)

        proj = _Contrast(total, det, code, w_det=0.0)
        rho_modes = ([rho_val] * proj.p_depth) if rho_val is not None else None
        proj.finalize_hierarchical(rho_modes=rho_modes)

        # Mathematical rank bound: 2 intercepts + rank(G_0)=1 + rank(G_1)<=4 => df_eff <= 7.0
        assert math.isfinite(proj.n_satt) and math.isfinite(proj.df_eff)
        assert 0.0 < proj.df_eff <= 7.0 + 1e-4, f"n=({n0},{n1}) rho={rho_val}: df_eff={proj.df_eff:.4f} violated rank bound 7.0"
        ev_ap = np.linalg.eigvalsh(proj.hier_op["A_pinv"].numpy())
        assert float(ev_ap.min()) >= -1e-12, f"A_pinv not PSD: min eig={ev_ap.min():.2e}"

        # Exact dense verification for n=(200, 200), rho=1e8
        if n0 == 200:
            n = n0 + n1
            p = int(proj.z_all.shape[1])
            z_all_np = proj.z_all.numpy()
            P_int = np.zeros((n, n), dtype=np.float64)
            for grp, qi in zip(proj.groups, proj.q_ints):
                g_np = grp.numpy()
                qi_np = qi.numpy()
                P_int[np.ix_(g_np, g_np)] = qi_np @ qi_np.T
            W = np.eye(n, dtype=np.float64) - P_int
            K = np.zeros((n, p), dtype=np.float64)
            A_pool = np.diag(proj.lam_pool.numpy()).copy()
            for grp, m_inv_t in zip(proj.groups, proj.hier_op["M_inv_list"]):
                g_np = grp.numpy()
                m_inv = m_inv_t.numpy()
                Zb = z_all_np[g_np]
                W[np.ix_(g_np, g_np)] -= Zb @ m_inv @ Zb.T
                Kb = Zb - Zb @ (m_inv @ (Zb.T @ Zb))
                K[g_np] = Kb
                A_pool = A_pool + Zb.T @ Kb
            R_dense = W - K @ np.linalg.pinv(0.5 * (A_pool + A_pool.T), rcond=1e-13) @ K.T
            R_dense = 0.5 * (R_dense + R_dense.T)
            R2 = R_dense @ R_dense
            df_ref = float(n) - (float(np.trace(R2)) ** 2) / float((R2 * R2).sum())
            assert abs(proj.df_eff - df_ref) < 1e-6, f"df_eff={proj.df_eff:.6f} vs dense ref={df_ref:.6f}"


def test_small_batch_key_zero_torch_cold_fit():
    """Cold isolated interpreter with NoTorch blocker runs dense and sparse CSR multi-batch fits cleanly without torch."""
    code = textwrap.dedent("""\
        import sys
        sys.path.insert(0, sys.argv[1])

        class NoTorch:
            @classmethod
            def find_spec(cls, name, path=None, target=None):
                if name == 'torch' or name.startswith('torch.'):
                    raise AssertionError('Small-batch host fit attempted to load torch')

        sys.meta_path.insert(0, NoTorch)
        import numpy as np
        from scipy import sparse
        from nomos import Nomos

        for D, per in ((50, 6), (100, 3)):
            rng = np.random.default_rng(10 + per)
            N, G, T = D * per, 240, 20
            batch = np.repeat(np.arange(D), per)
            z = rng.normal(size=(N, G))
            z[:, T : 2 * T] = 0.7 * z[:, :T] + (0.51 ** 0.5) * z[:, T : 2 * T]
            eta = np.log(300.0) + rng.normal(0.0, 0.7, G) + 0.5 * z + rng.normal(0.0, 0.2, (D, G))[batch] + rng.normal(0.0, 0.25, (N, 1))
            X = rng.poisson(np.exp(eta)).astype(np.float64)
            truth = np.zeros((T, G), dtype=bool)
            truth[np.arange(T), np.arange(T, 2 * T)] = True

            r_dense = Nomos(device='cpu', seed=42).fit(X, tf_names=list(range(T)), batch_key=batch, compute_fdr=True)
            r_csr = Nomos(device='cpu', seed=42).fit(sparse.csr_matrix(X), tf_names=list(range(T)), batch_key=batch, compute_fdr=True)
            assert int(r_dense.diagnostics['K_conf']) == 0
            assert int((r_dense.selected & ~truth).sum()) == 0
            assert int((r_dense.selected & truth).sum()) >= 17
            np.testing.assert_allclose(r_csr.weights, r_dense.weights, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(r_csr.evalues, r_dense.evalues, rtol=1e-10, atol=1e-10)
            np.testing.assert_array_equal(r_csr.selected, r_dense.selected)
        assert 'torch' not in sys.modules
    """)
    import nomos

    cand = Path(__file__).resolve().parents[1] / "src"
    src = cand if (cand / "nomos").is_dir() else Path(nomos.__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(src)],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )


def test_hierarchical_contrast_sparse_csr_parity_and_extreme_scale_invariance():
    """Verify dense vs CSR SparseRows parity and 1e-12*X / 1e-40*X extreme scale invariance on tiny multi-batch designs."""
    # (a) Dense vs sparse CSR parity on Primal (50x6, N=300 > G=180) and mixed tiny/singleton (10x20+25x2+50x1, N=300 > G=180)
    X50, b50, _ = _sim_multibatch_planted(50, 6, seed=41, G=180, T=16, log_depth=float(np.log(2.0)))
    r50_d = Nomos(device="cpu", seed=42).fit(X50, tf_names=list(range(16)), batch_key=b50, compute_fdr=True)
    r50_s = Nomos(device="cpu", seed=42).fit(sparse.csr_matrix(X50), tf_names=list(range(16)), batch_key=b50, compute_fdr=True)
    np.testing.assert_allclose(r50_s.weights, r50_d.weights, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r50_s.evalues, r50_d.evalues, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(r50_s.selected, r50_d.selected)

    sizes = [20] * 10 + [2] * 25 + [1] * 50
    b_mix = np.concatenate([np.full(s, b) for b, s in enumerate(sizes)])
    rng = np.random.default_rng(42)
    X_mix = rng.poisson(0.8, size=(len(b_mix), 180)).astype(np.float64)
    rm_d = Nomos(device="cpu", seed=42).fit(X_mix, tf_names=list(range(12)), batch_key=b_mix, compute_fdr=True)
    rm_s = Nomos(device="cpu", seed=42).fit(sparse.csr_matrix(X_mix), tf_names=list(range(12)), batch_key=b_mix, compute_fdr=True)
    np.testing.assert_allclose(rm_s.weights, rm_d.weights, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rm_s.evalues, rm_d.evalues, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(rm_s.selected, rm_d.selected)

    # (b) Extreme 1e-12*X and 1e-40*X scale invariance on tiny batches (150x2, 60x5, 40x8) guarding 1e-300 floors
    rng_sc = np.random.default_rng(2701)
    for D, per in ((150, 2), (60, 5), (40, 8)):
        bs = np.repeat(np.arange(D), per)
        Xs = rng_sc.poisson(0.6, size=(D * per, 60)).astype(np.float64)
        r1 = Nomos(device="cpu", seed=42).fit(Xs, tf_names=list(range(10)), batch_key=bs, compute_fdr=True)
        for factor in (1e-12, 1e-40):
            r2 = Nomos(device="cpu", seed=42).fit(Xs * factor, tf_names=list(range(10)), batch_key=bs, compute_fdr=True)
            np.testing.assert_allclose(r2.weights, r1.weights, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(r2.evalues, r1.evalues, atol=1e-10, rtol=1e-10)
            np.testing.assert_array_equal(r2.selected, r1.selected)


def test_hierarchical_contrast_cuda_parity_when_available():
    """When native CUDA hardware is available, small-batch multi-batch fit matches CPU FP64 to < 1e-10 with 0 flips."""
    if not _backend._cuda_present():
        pytest.skip("An NVIDIA CUDA device is required")
    X, batch, _ = _sim_multibatch_planted(50, 6, seed=16, G=200, T=16)
    r_cpu = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(16)), batch_key=batch, compute_fdr=True)
    r_gpu = Nomos(device="cuda", seed=42).fit(X, tf_names=list(range(16)), batch_key=batch, compute_fdr=True)
    np.testing.assert_allclose(r_gpu.weights, r_cpu.weights, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(r_gpu.evalues, r_cpu.evalues, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(r_gpu.selected, r_cpu.selected)
