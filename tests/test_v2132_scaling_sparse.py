"""Regression tests for NOMOS v2.13.2 wide dual-factor memory cure and sparse >25M/batched paths."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import nomos
from nomos import _backend, _measurement, _response

CPU = _backend.CPU
OPS = _backend.ops_for(CPU)


def test_wide_gt_16m_never_allocates_grambuf_and_matches_primal(monkeypatch):
    """For G > N with N*G > 16M, both Box-Cox and VdW must use dual_factor and never allocate a G x G _GramBuf."""
    rng = np.random.default_rng(21321)
    n, g = 800, 20010
    lat = rng.gamma(2.0, 1.0, size=(n, 5)).astype(np.float32)
    rates = np.clip(0.06 * (lat @ rng.exponential(0.5, size=(5, g)).astype(np.float32)), 0.0, 12.0)
    X_csr = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    act = _measurement.scan_active_columns(X_csr, CPU)
    xv = _measurement._ActiveColumnView(X_csr, act)
    g_a = len(act)
    tf = OPS.as_tensor(np.arange(16, dtype=np.int64), dtype=OPS.long, device=CPU)
    valid = OPS.ones((16, g_a), dtype=OPS.bool, device=CPU)
    valid[OPS.arange(16, device=CPU), tf] = False
    sc = OPS.ones(g_a, dtype=OPS.float64, device=CPU)
    dummy = OPS.zeros((1, g_a), dtype=OPS.float64, device=CPU)

    def _forbid_grambuf(*_args, **_kwargs):
        raise AssertionError("_GramBuf must never be allocated when G > N!")

    monkeypatch.setattr(_response, "_GramBuf", _forbid_grambuf)
    src = _response._UnifiedProfileSource(dummy, xv, 0.0, 0.0, None, CPU)
    bc_out = _response._unclosed_boxcox_and_knockout(dummy, tf, valid, CPU, profile_src=src)
    assert all(np.isfinite(t.numpy()).all() for t in bc_out)
    rv_vdw, ac_vdw, m_vdw = _response._build_vdw_rep(dummy, sc, CPU, profile_src=src)
    assert rv_vdw[0] == "dual_factor"
    assert rv_vdw[1].shape == (n, g_a)
    assert m_vdw == n and bool(ac_vdw.any())

    # Direct dual_factor vs primal_gram exact algebraic parity check on wide G > N panel
    z_sub = rv_vdw[1][:, :64]
    rep_dual = ("dual_factor", z_sub)
    rep_primal = ("primal_gram", _response._symmetric(z_sub.T @ z_sub))
    tf_sub = OPS.as_tensor(np.arange(8, dtype=np.int64), dtype=OPS.long, device=CPU)
    act_sub = OPS.ones(64, dtype=OPS.bool, device=CPU)
    rtt_d, rtg_d, g_d = _response._extract_rtt_rtg(rep_dual, act_sub, tf_sub, CPU)
    rtt_p, rtg_p, g_p = _response._extract_rtt_rtg(rep_primal, act_sub, tf_sub, CPU)
    assert float(np.max(np.abs(rtt_d.numpy() - rtt_p.numpy()))) < 1e-12
    assert float(np.max(np.abs(rtg_d.numpy() - rtg_p.numpy()))) < 1e-12
    assert float(np.max(np.abs(g_d.numpy() - g_p.numpy()))) < 1e-12


def test_dual_store_device_keeps_large_factors_cpu_resident_on_cuda():
    class _FakeCudaDev:
        type = "cuda"

    fake_cuda = _FakeCudaDev()
    assert _response._dual_store_device(CPU, 3000, 20000) is CPU
    assert _response._dual_store_device(fake_cuda, 100, 200) is fake_cuda
    assert _response._dual_store_device(fake_cuda, 3000, 20000) is CPU


def test_remap_gt_25m_csr_row_slice_and_build_active_csc_exact_parity():
    """Verify _csr_remap path (>25M nnz with inactive zero and constant-nonzero columns) stays 100% sparse and 0-diff."""
    rng = np.random.default_rng(21322)
    n, g = 600, 400
    X_d = rng.poisson(0.25, size=(n, g)).astype(np.float32)
    X_d[:, 0] = 0.0
    X_d[:, 1] = 4.0
    X_csr = sp.csr_matrix(X_d)
    act = _measurement.scan_active_columns(X_csr, CPU)
    v_std = _measurement._ActiveColumnView(X_csr, act)
    v_rmp = _measurement._ActiveColumnView(X_csr, act)
    remap = np.full(g, -1, dtype=np.int32)
    remap[act] = np.arange(len(act), dtype=np.int32)
    v_rmp._csr_remap = remap
    v_rmp._csr_indptr = v_rmp._csr_indices = v_rmp._csr_data = None

    assert v_rmp.has_active_csr is True
    csc_std = v_std.build_active_csc()
    csc_rmp = v_rmp.build_active_csc()
    assert csc_std.shape == csc_rmp.shape
    assert (csc_std - csc_rmp).nnz == 0

    for i0, i1 in ((0, 120), (120, 410), (410, n)):
        ip1, ci1, cd1 = v_std.csr_row_slice(i0, i1)
        ip2, ci2, cd2 = v_rmp.csr_row_slice(i0, i1)
        np.testing.assert_array_equal(ip1, ip2)
        np.testing.assert_array_equal(ci1, ci2)
        np.testing.assert_array_equal(cd1, cd2)


def test_batched_sparse_zero_atom_exact_parity_and_no_dense_col_rescans(monkeypatch):
    """Sparse CSR + batch_key must stay sparse (0 col_strip_np rescans) and match dense to <= 1e-9."""
    rng = np.random.default_rng(21323)
    n, g = 1200, 14000
    lat = rng.gamma(2.0, 1.0, size=(n, 5)).astype(np.float32)
    rates = np.clip(0.05 * (lat @ rng.exponential(0.5, size=(5, g)).astype(np.float32)), 0.0, 10.0)
    batches = np.repeat(np.arange(4, dtype=np.int32), n // 4)
    b_sc = np.array([0.65, 1.0, 1.4, 1.9], dtype=np.float32)[batches, None]
    X_d = rng.poisson(rates * b_sc).astype(np.float32)
    X_d[:, 0] = 0.0
    X_csr = sp.csr_matrix(X_d)
    act = _measurement.scan_active_columns(X_csr, CPU)
    xv_sp = _measurement._ActiveColumnView(X_csr, act)
    xv_dn = _measurement._ActiveColumnView(X_d, act)
    g_a = len(act)
    tf = OPS.as_tensor(np.arange(20, dtype=np.int64), dtype=OPS.long, device=CPU)
    valid = OPS.ones((20, g_a), dtype=OPS.bool, device=CPU)
    valid[OPS.arange(20, device=CPU), tf] = False
    sc = OPS.ones(g_a, dtype=OPS.float64, device=CPU)
    dummy = OPS.zeros((1, g_a), dtype=OPS.float64, device=CPU)

    src_sp = _response._UnifiedProfileSource(dummy, xv_sp, 0.0, 0.0, batches, CPU)
    src_dn = _response._UnifiedProfileSource(dummy, xv_dn, 0.0, 0.0, batches, CPU)
    assert src_sp.is_sparse_batch is True
    for a, b in zip(src_sp.batch_harm, src_dn.batch_harm):
        assert float(np.max(np.abs(a - b))) < 1e-12

    def _forbid_strip(*_a, **_kw):
        raise AssertionError("col_strip_np must not be called on sparse batched CSR!")

    monkeypatch.setattr(src_sp, "col_strip_np", _forbid_strip)
    bc_sp = _response._unclosed_boxcox_and_knockout(dummy, tf, valid, CPU, profile_src=src_sp)
    bc_dn = _response._unclosed_boxcox_and_knockout(dummy, tf, valid, CPU, profile_src=src_dn)
    for a, b in zip(bc_sp, bc_dn):
        assert float(np.max(np.abs(a.numpy() - b.numpy()))) < 1e-9

    src_dn.batch_harm = src_sp.batch_harm
    rv_sp, _, _ = _response._build_vdw_rep(dummy, sc, CPU, profile_src=src_sp)
    rv_dn, _, _ = _response._build_vdw_rep(dummy, sc, CPU, profile_src=src_dn)
    assert rv_sp[0] == 'dual_factor' and rv_dn[0] == 'dual_factor'
    assert float(np.max(np.abs(rv_sp[1].numpy() - rv_dn[1].numpy()))) < 1e-11

    tf_s, dp_s = src_sp.tf_and_depth_np(np.arange(20, dtype=np.int64), 0, 500)
    tf_d, dp_d = src_dn.tf_and_depth_np(np.arange(20, dtype=np.int64), 0, 500)
    assert float(np.max(np.abs(tf_s - tf_d))) < 1e-12
    assert float(np.max(np.abs(dp_s - dp_d))) < 1e-10


def test_batched_sparse_null_and_row_permutation_invariance():
    """Batched sparse zero-atom path maintains 0 null false calls and exact row-permutation invariance."""
    rng = np.random.default_rng(21324)
    n, g = 1600, 1200
    batches = np.repeat(np.arange(4, dtype=np.int32), n // 4)
    b_sc = np.array([0.6, 1.0, 1.5, 2.1], dtype=np.float32)[batches, None]
    X_csr = sp.csr_matrix(rng.poisson(np.broadcast_to(0.10 * b_sc, (n, g))).astype(np.float32))
    r0 = nomos.fit(X_csr, tf_names=list(range(20)), batch_key=batches, compute_fdr=True, device="cpu", n_threads=2)
    assert int(r0.selected.sum()) == 0
    perm = rng.permutation(n)
    r1 = nomos.fit(X_csr[perm], tf_names=list(range(20)), batch_key=batches[perm], compute_fdr=False, device="cpu", n_threads=2)
    assert float(np.max(np.abs(r0.weights - r1.weights))) < 1e-11


def test_batched_sparse_vdw_harmonized_exact_zero_matches_dense():
    """Regression test: sparse-batch VdW must assign exact z0_c when harmonized vn == 0.0."""
    rng = np.random.default_rng(21325)
    n2, g2 = 1000, 16500
    b2 = np.repeat(np.arange(2, dtype=np.int32), n2 // 2)
    X2 = rng.poisson(0.04, size=(n2, g2)).astype(np.float32)
    # Construct 10 columns with equal within-batch SD and exact mu_b = [0.0, 2.0], mu_g = 1.0:
    # raw value 1.0 in batch 1 maps to (1.0 - 2.0) * 1.0 + 1.0 == 0.0 EXACTLY, and -1.0 in batch 0 maps to 0.0 EXACTLY!
    for j in range(10):
        c0 = np.zeros(n2 // 2, dtype=np.float32)
        c0[:100] = -1.0
        c0[100:200] = 1.0
        c1 = np.full(n2 // 2, 2.0, dtype=np.float32)
        c1[:100] = 1.0
        c1[100:200] = 3.0
        X2[: n2 // 2, j] = c0
        X2[n2 // 2 :, j] = c1
    X2_csr = sp.csr_matrix(X2)
    act2 = _measurement.scan_active_columns(X2_csr, CPU)
    xv_sp = _measurement._ActiveColumnView(X2_csr, act2)
    xv_dn = _measurement._ActiveColumnView(X2, act2)
    sc2 = OPS.ones(len(act2), dtype=OPS.float64, device=CPU)
    dummy2 = OPS.zeros((1, len(act2)), dtype=OPS.float64, device=CPU)
    src_sp = _response._UnifiedProfileSource(dummy2, xv_sp, 0.0, 0.0, b2, CPU)
    src_dn = _response._UnifiedProfileSource(dummy2, xv_dn, 0.0, 0.0, b2, CPU)
    # Verify exact vn == 0.0 is actually hit on raw nonzeros in col 0!
    blk0 = src_dn.row_block_np(0, n2)[:, 0]
    assert int(np.count_nonzero((X2[:, 0] != 0.0) & (blk0 == 0.0))) == 200
    src_dn.batch_harm = src_sp.batch_harm
    rv_sp, _, _ = _response._build_vdw_rep(dummy2, sc2, CPU, profile_src=src_sp)
    rv_dn, _, _ = _response._build_vdw_rep(dummy2, sc2, CPU, profile_src=src_dn)
    assert rv_sp[0] == "dual_factor" and rv_dn[0] == "dual_factor"
    assert float(np.max(np.abs(rv_sp[1][:, :10].numpy() - rv_dn[1][:, :10].numpy()))) < 1e-11


def test_backend_inference_thread_scope_applies_on_cuda():
    """Regression test: @_backend.inference must enter _numpy.thread_scope(n_threads) on CUDA devices too."""
    from nomos import _numpy

    class _FakeCudaDev:
        type = "cuda"
        native = False

    class _DummyModel:
        def __init__(self, n_threads):
            self.n_threads = n_threads

        def _resolve_device(self):
            return _FakeCudaDev()

        @_backend.inference
        def probe(self):
            return _numpy.active_threads(), _numpy._THREAD_LIMIT.get(), _numpy._THREAD_POOL.get()

    thr, lim, pool = _DummyModel(1).probe()
    assert thr == 1 and lim == 1 and pool is not None
    assert _numpy._THREAD_LIMIT.get() is None
