"""Unit and regression tests for small-batch hierarchical exposure contrast and DOF propagation (Issue #11)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from nomos import Nomos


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

    total = torch.as_tensor(total_np, dtype=torch.float64)
    detected = torch.as_tensor(det_np, dtype=torch.float64)
    code = torch.as_tensor(code_np, dtype=torch.long)
    Y = torch.as_tensor(rng.normal(size=(n, 12)), dtype=torch.float64)

    for w_det in (0.0, 0.35, 0.85):
        proj = _Contrast(total, detected, code, w_det=w_det)
        p = int(proj.z_all.shape[1])
        for rho_modes in (None, [0.8] * proj.p_depth + ([0.4] if proj.has_det else [])):
            proj.finalize_hierarchical(rho_modes=rho_modes)
            tau_b_list = proj.hier_op["tau_b_list"]

            # Build explicit dense N x N residual operator R = W - K A_pool^+ K^T
            P_int = torch.zeros((n, n), dtype=torch.float64)
            for grp, qi in zip(proj.groups, proj.q_ints):
                P_int[grp[:, None], grp[None, :]] = qi @ qi.T
            W = torch.eye(n, dtype=torch.float64) - P_int
            K = torch.zeros((n, p), dtype=torch.float64)
            A_pool = torch.diag(proj.lam_pool).clone()
            eye_p = torch.eye(p, dtype=torch.float64)
            for grp, tb in zip(proj.groups, tau_b_list):
                Zb = proj.z_all[grp]
                Gb = Zb.T @ Zb
                B_b = (tb[:, None] * Gb * tb[None, :]) + eye_p
                M_inv = (tb[:, None] * torch.linalg.inv(B_b)) * tb[None, :]
                W[grp[:, None], grp[None, :]] -= Zb @ M_inv @ Zb.T
                Kb = Zb - Zb @ (M_inv @ Gb)
                K[grp] = Kb
                A_pool = A_pool + Zb.T @ Kb
            R_dense = W - K @ torch.linalg.pinv(0.5 * (A_pool + A_pool.T), rcond=1e-13) @ K.T
            R_dense = 0.5 * (R_dense + R_dense.T)

            ev_R = torch.linalg.eigvalsh(R_dense)
            assert float(ev_R.min().item()) > -1e-11
            assert float(ev_R.max().item()) < 1.0 + 1e-11

            R2 = R_dense @ R_dense
            tr_r2 = float(torch.diagonal(R2).sum().item())
            tr_r4 = float((R2 * R2).sum().item())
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
            Y_ref = R_dense @ Y
            rel_y = float((Y_fast - Y_ref).abs().max().item() / Y_ref.abs().max().clamp_min(1e-12).item())
            assert rel_y < 1e-11, f"w_det={w_det}, rho={rho_modes}: rel_y={rel_y:.2e}"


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
    """w_multi stays < 0.05 on single-lineage per=2,3 shallow counts while remaining > 0.5 on multi-lineage atlases."""
    # (a) Single-lineage shallow counts at per=2 and per=3 (w_disc > 0.5 exercises w_multi directly)
    for D, per in ((150, 2), (100, 3)):
        X, batch, _ = _sim_multibatch_planted(D, per, seed=200 + per, G=300, T=24, log_depth=float(np.log(3.0)))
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


def test_small_batch_key_with_groupby():
    """batch_key + groupby with small per-stratum batches (per=3 and per=5) stays finite and non-degenerate."""
    X_a, b_a, _ = _sim_multibatch_planted(30, 3, seed=31, G=120, T=12)
    X_b, b_b, _ = _sim_multibatch_planted(24, 5, seed=32, G=120, T=12)
    X = np.vstack([X_a, X_b])
    batch = np.concatenate([b_a, b_b + 100])
    groups = np.array(["stateA"] * len(b_a) + ["stateB"] * len(b_b))
    gnames = [f"G{i}" for i in range(120)]

    model = Nomos(device="cpu", seed=42)
    res = model.fit(X, tf_names=gnames[:12], gene_names=gnames, batch_key=batch, groupby=groups, compute_fdr=False)
    assert np.all(np.isfinite(res.weights))
    for st in ("stateA", "stateB"):
        ws = res.cell_state_regulons(st)
        assert np.all(np.isfinite(ws))
        assert float(np.max(np.abs(ws))) > 0.1, f"Stratum {st} collapsed to zero weights"
        sh = model.simulate_perturbation({gnames[0]: 1.0}, state=st, as_series=False)
        assert np.all(np.isfinite(sh))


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
    dev = torch.device("cpu")
    tf = np.arange(t, dtype=np.int64)
    tf_t = torch.as_tensor(tf, dtype=torch.long, device=dev)
    inc = np.ones((t, g), dtype=bool)
    inc[np.arange(t), tf] = False

    xv_d = _mm._ActiveColumnView(X, np.arange(g, dtype=np.int64))
    zsq_d, zlg_d, ps_d, e_d, sc_d, dim_d, _, _, fb_d = _mm.measure_expression(
        xv_d, batch, dev, chunk_size=8192, compute_fdr=True, tf_idx=tf
    )
    w_d, _, _ = infer_unified_grn(zsq_d, zlg_d, ps_d, e_d, sc_d, dim_d, n, tf_t, n_eff=dim_d)
    ev_d = conditional_ranks(fb_d, n, tf, inc, dev, weights_ref=w_d, e_tf_bar=float(e_d[tf_t].mean().item()), e_rel=e_d)
    sel_d = qvalues(ev_d, inc) <= 0.05

    with open(_mm.__file__, encoding="utf-8") as f_m:
        src_m = f_m.read()
    assert "    if n < g:" in src_m
    ns_p = {}
    exec(compile(src_m.replace("    if n < g:", "    if False:"), _mm.__file__, "exec"), ns_p)
    xv_p = ns_p["_ActiveColumnView"](X, np.arange(g, dtype=np.int64))
    zsq_p, zlg_p, ps_p, e_p, sc_p, dim_p, _, _, fb_p = ns_p["measure_expression"](
        xv_p, batch, dev, chunk_size=8192, compute_fdr=True, tf_idx=tf
    )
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
    z_t = torch.as_tensor(z_d, dtype=torch.float64)
    p_oas, d05 = _oas_tf_partial_and_diag(
        ("dual_factor", z_t), torch.ones(g_d, dtype=torch.bool), torch.arange(t_d, dtype=torch.long), 6, torch.device("cpu")
    )
    assert bool(torch.isfinite(p_oas).all()) and bool(torch.isfinite(d05).all())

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
        total = torch.as_tensor(np.concatenate([tot0, tot1]), dtype=torch.float64)
        det = torch.ones_like(total)
        code = torch.as_tensor(np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)]), dtype=torch.long)

        proj = _Contrast(total, det, code, w_det=0.0)
        rho_modes = ([rho_val] * proj.p_depth) if rho_val is not None else None
        proj.finalize_hierarchical(rho_modes=rho_modes)

        # Mathematical rank bound: 2 intercepts + rank(G_0)=1 + rank(G_1)<=4 => df_eff <= 7.0 (<= 8.0 with slack)
        assert math.isfinite(proj.n_satt) and math.isfinite(proj.df_eff)
        assert 0.0 < proj.df_eff <= 7.0 + 1e-4, f"n=({n0},{n1}) rho={rho_val}: df_eff={proj.df_eff:.4f} violated rank bound 7.0"
        ev_ap = torch.linalg.eigvalsh(proj.hier_op["A_pinv"])
        assert float(ev_ap.min().item()) >= -1e-12, f"A_pinv not PSD: min eig={ev_ap.min().item():.2e}"

        # Exact dense verification for n=(200, 200), rho=1e8
        if n0 == 200:
            n = n0 + n1
            p = int(proj.z_all.shape[1])
            P_int = torch.zeros((n, n), dtype=torch.float64)
            for grp, qi in zip(proj.groups, proj.q_ints):
                P_int[grp[:, None], grp[None, :]] = qi @ qi.T
            W = torch.eye(n, dtype=torch.float64) - P_int
            K = torch.zeros((n, p), dtype=torch.float64)
            A_pool = torch.diag(proj.lam_pool).clone()
            for grp, m_inv in zip(proj.groups, proj.hier_op["M_inv_list"]):
                Zb = proj.z_all[grp]
                W[grp[:, None], grp[None, :]] -= Zb @ m_inv @ Zb.T
                Kb = Zb - Zb @ (m_inv @ (Zb.T @ Zb))
                K[grp] = Kb
                A_pool = A_pool + Zb.T @ Kb
            R_dense = W - K @ torch.linalg.pinv(0.5 * (A_pool + A_pool.T), rcond=1e-13) @ K.T
            R_dense = 0.5 * (R_dense + R_dense.T)
            R2 = R_dense @ R_dense
            df_ref = float(n) - (float(torch.diagonal(R2).sum().item()) ** 2) / float((R2 * R2).sum().item())
            assert abs(proj.df_eff - df_ref) < 1e-6, f"df_eff={proj.df_eff:.6f} vs dense ref={df_ref:.6f}"


@pytest.mark.parametrize(
    "dev_name",
    [
        "cpu",
        pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
    ],
)
def test_hierarchical_contrast_float32_and_mps_fp64_solve_parity(dev_name: str):
    """_Contrast keeps tiny O(B p^3) solves in CPU FP64 so float32 / MPS inputs match CPU FP64 with zero MPS float64 errors."""
    from nomos._measurement import _Contrast

    dev = torch.device(dev_name)
    rng = np.random.default_rng(12345)

    # (a) Unbalanced design (singletons, tiny, mixed-empty, all-empty) with active EB
    sizes = [1, 2, 3, 5, 10, 25, 4]
    code_np = np.concatenate([np.full(sz, b, dtype=np.int64) for b, sz in enumerate(sizes)])
    n = len(code_np)
    tot_np = np.exp(rng.normal(np.log(1000.0), 0.6, size=n))
    tot_np[np.where(code_np == 4)[0][:2]] = 0.0
    tot_np[code_np == 6] = 0.0
    det_np = np.where(tot_np > 0, rng.integers(30, 200, size=n).astype(np.float64), 0.0)
    Y_np = rng.normal(size=(n, 16))
    chem = np.where(code_np < 4, 1.0, -1.0)
    Y_np[:, :4] += 2.0 * (chem * np.log(np.maximum(tot_np, 1.0)))[:, None]

    pc = _Contrast(
        torch.as_tensor(tot_np, dtype=torch.float64),
        torch.as_tensor(det_np, dtype=torch.float64),
        torch.as_tensor(code_np, dtype=torch.long),
        w_det=0.7,
    )
    pm = _Contrast(
        torch.as_tensor(tot_np, dtype=torch.float32, device=dev),
        torch.as_tensor(det_np, dtype=torch.float32, device=dev),
        torch.as_tensor(code_np, dtype=torch.long, device=dev),
        w_det=0.7,
    )
    Yc = torch.as_tensor(Y_np, dtype=torch.float64)
    Ym = torch.as_tensor(Y_np, dtype=torch.float32, device=dev)

    a_c = [[qi.T @ Yc[g] for g, qi in zip(pc.groups, pc.q_ints)]]
    s_c = [[pc.z_all[g].T @ Yc[g] for g in pc.groups]]
    raw_c = Yc.square().sum(dim=0)
    sst_c = (raw_c - sum(a.square().sum(dim=0) for a in a_c[0])).clamp_min(0.0)
    rho_c = pc.estimate_eb_rho(s_c[0], sst_c, raw_c, s_c[0], sst_c, raw_c)
    pc.finalize_hierarchical(rho_modes=rho_c)

    a_m = [[qi.T @ Ym[g] for g, qi in zip(pm.groups, pm.q_ints)]]
    s_m = [[pm.z_all[g].T @ Ym[g] for g in pm.groups]]
    raw_m = Ym.square().sum(dim=0)
    sst_m = (raw_m - sum(a.square().sum(dim=0) for a in a_m[0])).clamp_min(0.0)
    rho_m = pm.estimate_eb_rho(s_m[0], sst_m, raw_m, s_m[0], sst_m, raw_m)
    pm.finalize_hierarchical(rho_modes=rho_m)

    assert int(pm.z_all.shape[1]) == int(pc.z_all.shape[1])
    assert pm.z_all.device.type == dev.type and pm.z_all.dtype == torch.float32
    assert pm.hier_op["A_pinv"].device.type == dev.type and pm.hier_op["A_pinv"].dtype == torch.float32
    assert abs(pm.n_satt - pc.n_satt) < 1e-5
    assert abs(pm.df_eff - pc.df_eff) < 1e-5
    assert max(abs(x - y) for x, y in zip(rho_c, rho_m)) < 1e-5

    Yc_res = Yc.clone()
    for g, bg, cf in pc.build_resolved_blocks(a_c, s_c):
        Yc_res[g] -= bg @ cf[0]
    Ym_res = Ym.clone()
    for g, bg, cf in pm.build_resolved_blocks(a_m, s_m):
        assert bg.device.type == dev.type and bg.dtype == torch.float32
        assert cf[0].device.type == dev.type and cf[0].dtype == torch.float32
        Ym_res[g] -= bg @ cf[0]
    rel_y = float((Yc_res - Ym_res.cpu().double()).abs().max().item() / Yc_res.abs().max().clamp_min(1e-12).item())
    assert rel_y < 1e-5

    # (b) Rank-deficient G_0 with extreme rho=1e8 stays exact in float32 / MPS
    tot_r = np.concatenate([np.where(np.arange(200) % 2 == 0, 500.0, 1500.0), np.exp(rng.normal(np.log(1000.0), 0.5, size=200))])
    det_r = np.ones_like(tot_r)
    cod_r = np.concatenate([np.zeros(200, dtype=np.int64), np.ones(200, dtype=np.int64)])
    Yr_np = rng.normal(size=(400, 6))

    prc = _Contrast(torch.as_tensor(tot_r, dtype=torch.float64), torch.as_tensor(det_r, dtype=torch.float64), torch.as_tensor(cod_r, dtype=torch.long), w_det=0.0)
    prm = _Contrast(torch.as_tensor(tot_r, dtype=torch.float32, device=dev), torch.as_tensor(det_r, dtype=torch.float32, device=dev), torch.as_tensor(cod_r, dtype=torch.long, device=dev), w_det=0.0)
    prc.finalize_hierarchical(rho_modes=[1e8] * prc.p_depth)
    prm.finalize_hierarchical(rho_modes=[1e8] * prm.p_depth)
    assert int(prm.z_all.shape[1]) == int(prc.z_all.shape[1]) == 4
    assert abs(prm.df_eff - prc.df_eff) < 1e-6 and abs(prm.df_eff - 7.0) < 1e-4

    Yrc = torch.as_tensor(Yr_np, dtype=torch.float64)
    Yrm = torch.as_tensor(Yr_np, dtype=torch.float32, device=dev)
    Yrc_res = Yrc.clone()
    for g, bg, cf in prc.build_resolved_blocks([[qi.T @ Yrc[g] for g, qi in zip(prc.groups, prc.q_ints)]], [[prc.z_all[g].T @ Yrc[g] for g in prc.groups]]):
        Yrc_res[g] -= bg @ cf[0]
    Yrm_res = Yrm.clone()
    for g, bg, cf in prm.build_resolved_blocks([[qi.T @ Yrm[g] for g, qi in zip(prm.groups, prm.q_ints)]], [[prm.z_all[g].T @ Yrm[g] for g in prm.groups]]):
        Yrm_res[g] -= bg @ cf[0]
    rel_yr = float((Yrc_res - Yrm_res.cpu().double()).abs().max().item() / Yrc_res.abs().max().clamp_min(1e-12).item())
    assert rel_yr < 1e-5


