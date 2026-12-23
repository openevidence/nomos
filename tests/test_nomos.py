import warnings
"""Comprehensive pytest suite for nomos (CPU + CUDA, edge cases, regression suite, streaming, e-BH)."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
import anndata as ad

import nomos


def _make_synthetic_counts(n_cells=600, n_genes=40, n_tfs=6, seed=0):
    rng = np.random.default_rng(seed)
    B = np.zeros((n_genes, n_tfs))
    for t in range(n_tfs):
        tgts = rng.choice(np.arange(n_tfs, n_genes), size=5, replace=False)
        B[tgts, t] = rng.choice([-1.0, 1.0], size=5) * 0.9
    H = rng.normal(0, 1, size=(n_cells, 2))
    Lam = rng.normal(0, 0.7, size=(n_genes, 2))
    Zt = (rng.gamma(1.4, 1.0, size=(n_cells, n_tfs)) - 1.4) / np.sqrt(1.4) + H @ Lam[:n_tfs].T
    Zn = Zt @ B[n_tfs:].T + H @ Lam[n_tfs:].T + 0.5 * rng.normal(size=(n_cells, n_genes - n_tfs))
    Z = np.concatenate([Zt, Zn], axis=1)
    lib = np.exp(0.3 * H[:, 0] + rng.normal(0, 0.2, size=n_cells))
    Y = rng.poisson(lib[:, None] * np.exp(np.clip(0.5 * Z - 0.5, -5, 4))).astype(np.float32)
    genes = [f"TF{i}" if i < n_tfs else f"G{i}" for i in range(n_genes)]
    true_edges = {(t, g) for g in range(n_tfs, n_genes) for t in range(n_tfs) if abs(B[g, t]) > 1e-6}
    return Y, genes, genes[:n_tfs], true_edges


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_counts_anndata_and_determinism(device):
    Y, genes, tfs, true_edges = _make_synthetic_counts(seed=7)
    adata = ad.AnnData(X=sp.csr_matrix(Y))
    adata.var_names = genes

    m1 = nomos.Nomos(device=device, seed=123)
    r1 = m1.fit(adata, tf_names=tfs, compute_fdr=True)
    m2 = nomos.Nomos(device=device, seed=123)
    r2 = m2.fit(adata, tf_names=tfs, compute_fdr=True)

    assert r1.weights.shape == (len(tfs), len(genes))
    assert np.allclose(r1.weights, r2.weights, atol=1e-4)
    assert r1.diagnostics["kappa_shot"] > 0.9
    assert r1.diagnostics["K_conf"] >= 1
    assert r1.qvalues is not None and r1.evalues is not None

    df = r1.regulons(fdr=None, top_k=len(true_edges))
    g2i = {g: i for i, g in enumerate(genes)}
    hits = sum(1 for u, v in zip(df["tf"], df["target"]) if (g2i[u], g2i[v]) in true_edges)
    density = len(true_edges) / (len(tfs) * (len(genes) - 1))
    epr = (hits / len(true_edges)) / density
    assert epr > 3.0, f"Expected EPR > 3.0, got {epr:.2f}"

    shift = m1.simulate_perturbation({"TF0": 2.0})
    assert isinstance(shift, pd.Series) and len(shift) == len(genes)
    assert np.isfinite(shift.values).all()
    assert abs(shift["TF0"] - 2.0) < 1e-4

    act = m1.cell_activity(adata)
    assert act.shape == (Y.shape[0], len(tfs))
    r1.to_anndata(adata)
    assert "nomos" in adata.uns


def test_silent_unexpressed_tf_zero_weights_and_safe_perturbation():
    """Regression test: all-zero count TF must have exact 0 weights and never explode perturbation shifts."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=600, n_genes=40, n_tfs=6, seed=11)
    # Append an all-zero unexpressed regulator column
    Y_aug = np.column_stack([np.zeros(Y.shape[0], dtype=np.float32), Y])
    genes_aug = ["SILENT_TF"] + genes
    tfs_aug = ["SILENT_TF"] + tfs
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = nomos.Nomos(device=dev, seed=42)
    res = m.fit(Y_aug, tf_names=tfs_aug, gene_names=genes_aug, compute_fdr=True)
    assert float(np.max(np.abs(res.weights[0, :]))) == 0.0
    assert float(np.max(np.abs(res.weights[:, 0]))) == 0.0
    assert int(res.selected[0, :].sum()) == 0
    shift = m.simulate_perturbation({"SILENT_TF": 1.0, "TF0": 1.0})
    assert np.isfinite(shift.values).all()
    assert float(np.max(np.abs(shift.values))) < 10.0


def test_epistasis_gate_rejects_pure_null():
    """Regression test: leak-free 2-fold CV epistasis gate must return R_epi == 0 on pure IID noise."""
    rng = np.random.default_rng(123)
    X_noise = rng.normal(0, 1, size=(600, 80)).astype(np.float32)
    res = nomos.Nomos(device="cpu", seed=42).fit(X_noise, tf_names=list(range(20)), compute_fdr=False)
    assert res.diagnostics["R_epi"] == 0


def test_tf_to_tf_leave_self_out_gcv_not_inflated_on_null():
    """Regression test: leave-self-out GCV alpha must not inflate TF->TF weights vs TF->non-TF on null noise."""
    rng = np.random.default_rng(77)
    X_noise = rng.normal(0, 1, size=(500, 60)).astype(np.float32)
    res = nomos.Nomos(device="cpu", seed=42).fit(X_noise, tf_names=list(range(15)), compute_fdr=False)
    W_tt = res.weights[:, :15]
    W_tn = res.weights[:, 15:]
    mean_tt = float(np.mean(np.abs(W_tt[W_tt != 0]))) if np.any(W_tt != 0) else 0.0
    mean_tn = float(np.mean(np.abs(W_tn)))
    assert mean_tt < 3.0 * max(mean_tn, 1e-6), f"TF->TF weights inflated: {mean_tt:.4f} vs {mean_tn:.4f}"


def test_weighted_ebh_evalue_validity_on_null():
    """Regression test: Ren-Barber Mirror e-values + Wang-Ramdas weighted e-BH obey E[e] <= 1 on null."""
    rng = np.random.default_rng(99)
    X_null = rng.normal(0, 1, size=(1000, 30)).astype(np.float32)
    prior = np.zeros((6, 30), dtype=np.float32)
    prior[0, :] = 100.0  # extreme sharp prior
    res = nomos.Nomos(device="cpu", seed=42).fit(X_null, tf_names=list(range(6)), prior=prior, compute_fdr=True, fdr_alpha=0.05)
    assert float(np.mean(res.evalues)) <= 1.0 + 1e-6
    assert int(res.selected.sum()) == 0


def test_compositional_dominant_gene_shuffled_null():
    """Regression test: leave-gene-out exposure prevents dominant genes from triggering false calls on independent NB counts."""
    rng = np.random.default_rng(5)
    N, G = 1500, 50
    means = np.full(G, 0.4)
    means[:3] = 40.0  # 3 dominant genes carrying >85% of UMI counts!
    Y = rng.negative_binomial(n=2.0, p=2.0 / (2.0 + means[None, :]), size=(N, G)).astype(np.float32)
    res = nomos.Nomos(device="cpu", seed=42).fit(Y, tf_names=list(range(10)), compute_fdr=True, fdr_alpha=0.05)
    assert int(res.selected.sum()) <= 3, f"Compositional leak called {int(res.selected.sum())} null edges"


def test_negative_feedback_cycle_directionality():
    rng = np.random.default_rng(42)
    N, G, T = 1500, 12, 4
    B = np.zeros((G, G))
    B[1, 0] = 0.75
    B[0, 1] = -0.75
    B[2, 1] = 0.70
    B[3, 2] = 0.65
    for g in range(T, G):
        B[g, g % T] = 0.75
    eps = (rng.gamma(1.3, 1.0, size=(N, G)) - 1.3) / np.sqrt(1.3)
    Z = (eps @ np.linalg.inv(np.eye(G) - B).T).astype(np.float32)

    res = nomos.Nomos(device="cpu", seed=42).fit(Z, tf_names=list(range(T)), compute_fdr=False)
    assert res.diagnostics["kappa_shot"] < 0.1
    assert res.weights[0, 1] > 0.1 and res.weights[1, 0] < -0.1
    assert abs(res.weights[1, 2]) > abs(res.weights[2, 1])


def test_streaming_matches_inmemory_on_continuous_and_counts():
    """Regression test: chunked-Gram solver agrees tightly across N=32,768 and N=32,769 on BOTH counts and skewed continuous data."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=32769, n_genes=25, n_tfs=5, seed=5)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Counts
    r_mem = nomos.Nomos(device=dev, seed=42).fit(Y[:32768], tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    r_str = nomos.Nomos(device=dev, seed=42, chunk_size=8192).fit(Y, tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    corr_c = float(np.corrcoef(r_mem.weights.ravel(), r_str.weights.ravel())[0, 1])
    assert corr_c > 0.99, f"Counts streaming corr too low: {corr_c:.4f}"

    # 2. Skewed continuous (tests StreamingCopulaMapper!)
    X_cont = np.log1p(Y * 10.0)
    rc_mem = nomos.Nomos(device=dev, seed=42).fit(X_cont[:32768], tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    rc_str = nomos.Nomos(device=dev, seed=42, chunk_size=8192).fit(X_cont, tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    corr_cont = float(np.corrcoef(rc_mem.weights.ravel(), rc_str.weights.ravel())[0, 1])
    assert corr_cont > 0.985, f"Continuous streaming copula corr too low: {corr_cont:.4f}"


def test_defensive_api_validation_and_rng_isolation():
    """Verify COO sparse support, missing layer KeyError, missing FDR ValueError, and caller RNG isolation."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=100, n_genes=20, n_tfs=4, seed=3)
    # Direct COO sparse input must work cleanly
    res_coo = nomos.Nomos(device="cpu", seed=42).fit(sp.coo_matrix(Y), tf_names=list(range(4)), gene_names=genes, compute_fdr=False)
    assert np.isfinite(res_coo.weights).all()
    adata = ad.AnnData(X=sp.csr_matrix(Y))
    adata.var_names = genes

    np.random.seed(999)
    before = np.random.rand()
    np.random.seed(999)
    _ = np.random.rand()
    # Fit must NOT disturb global np.random state
    np.random.seed(999)
    res = nomos.Nomos(device="cpu", seed=42).fit(adata, tf_names=tfs, compute_fdr=False)
    after = np.random.rand()
    assert abs(before - after) < 1e-12

    with pytest.raises(KeyError):
        nomos.Nomos(device="cpu").fit(adata, tf_names=tfs, layer="nonexistent_layer")
    with pytest.raises(ValueError):
        res.regulons(fdr=0.05)
    with pytest.raises(ValueError):
        nomos.Nomos(device="cpu").fit(adata, tf_names=tfs, pseudotime=np.zeros(5))


def test_tf_shuffled_and_all_shuffled_skewed_counts_null():
    """v1.1.0 regression: collider-free exposure + centered non-TF epistasis CV yield 0 calls & R_epi=0 on skewed shuffled counts."""
    rng = np.random.default_rng(123)
    N, G, T = 2000, 120, 12
    # Realistic depth-coupled NB counts with heavy right-skewed gene means (like Perturb-seq controls!)
    lib = np.exp(rng.normal(0, 0.45, size=(N, 1)))
    H = rng.normal(0, 1, size=(N, 3))
    Lam = rng.normal(0, 0.5, size=(G, 3))
    base_mu = np.exp(rng.normal(-1.5, 1.4, size=(1, G)))
    Y = rng.poisson(lib * base_mu * np.exp(np.clip(H @ Lam.T, -2.5, 2.5))).astype(np.float32)

    # 1. All genes independently shuffled -> 0 FDR calls, R_epi == 0, rho_lib == 0!
    Y_all = Y.copy()
    for g in range(G):
        Y_all[:, g] = Y_all[rng.permutation(N), g]
    r_all = nomos.Nomos(device="cpu", seed=42).fit(Y_all, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    assert r_all.diagnostics["rho_lib"] == 0.0
    assert int(r_all.selected.sum()) == 0
    assert r_all.diagnostics["R_epi"] == 0

    # 2. Only TFs shuffled (non-TFs keep strong depth + 3 latent programs!) -> 0 FDR calls, R_epi == 0!
    Y_tf = Y.copy()
    for t in range(T):
        Y_tf[:, t] = Y_tf[rng.permutation(N), t]
    r_tf = nomos.Nomos(device="cpu", seed=42).fit(Y_tf, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    assert r_tf.diagnostics["rho_lib"] > 0.3
    assert int(r_tf.selected.sum()) == 0
    assert r_tf.diagnostics["R_epi"] == 0


def test_unconfounded_network_fdr_and_scale_invariance():
    """Regression test: CATE-RR preserves nominal FDR (~0.05) & 100% recall on unconfounded linear networks and handles 1e-7 scaling."""
    rng = np.random.default_rng(7)
    N, T, G = 4000, 20, 200
    W_true = np.zeros((T, G), dtype=np.float64)
    true_edges = set()
    for t in range(T):
        tgts = rng.choice(np.arange(T, G), size=10, replace=False)
        W_true[t, tgts] = rng.choice([-1.0, 1.0], size=10) * 0.65
        for g in tgts:
            true_edges.add((t, int(g)))
    Zt = rng.normal(0, 1, size=(N, T))
    Zn = Zt @ W_true[:, T:] + rng.normal(0, 1, size=(N, G - T))
    X = np.concatenate([Zt, Zn], axis=1).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    rs, cs = np.where(res.selected)
    tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in true_edges)
    tt_fp = sum(1 for r_i, c_i in zip(rs, cs) if c_i < T)
    fdp = (len(rs) - tp) / max(len(rs), 1)
    recall = tp / len(true_edges)
    assert tt_fp == 0, f"Expected 0 TF->TF collider false positives, got {tt_fp}"
    assert fdp <= 0.12, f"Expected near-nominal FDP <= 0.12 on unconfounded network, got {fdp:.4f}"
    assert recall >= 0.95, f"Expected recall >= 0.95, got {recall:.4f}"

    # Tiny-magnitude scale invariance (X * 1e-7)
    res_tiny = nomos.Nomos(device=dev, seed=42).fit((X * 1e-7).astype(np.float32), tf_names=list(range(T)), compute_fdr=False)
    assert np.allclose(res.weights, res_tiny.weights, atol=1e-3)


def test_gamma_skewed_unconfounded_inmemory_and_streaming_no_collider():
    """Regression test: skewed Gamma unconfounded network must not open TF-TF colliders even when K_conf > 0."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for N_cells in [5000, 34000]:
        rng = np.random.default_rng(0)
        T, G = 20, 200
        W_t = np.zeros((T, G), dtype=np.float64)
        te = set()
        for t in range(T):
            tgts = rng.choice(np.arange(T, G), size=10, replace=False)
            W_t[t, tgts] = rng.choice([-1.0, 1.0], size=10) * 0.6
            for g in tgts:
                te.add((t, int(g)))
        Zt = rng.gamma(1.0, 1.0, size=(N_cells, T)) - 1.0
        Zn = Zt @ W_t[:, T:] + rng.normal(0, 1, size=(N_cells, G - T))
        X = np.concatenate([Zt, Zn], axis=1).astype(np.float32)
        res = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
        rs, cs = np.where(res.selected)
        tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in te)
        tt_fp = sum(1 for r_i, c_i in zip(rs, cs) if c_i < T)
        fdp = (len(rs) - tp) / max(len(rs), 1)
        assert tt_fp <= 5, f"N={N_cells}: unexpected TF->TF collider FPs: {tt_fp}"
        assert fdp <= 0.12, f"N={N_cells}: FDP inflated to {fdp:.4f}"
        assert tp / len(te) >= 0.98


def test_cate_rr_confounded_hidden_factors_fdr():
    """v1.2.0 regression: CATE-RR Huber-initialized Cauchy Mirror e-BH controls FDP even with strong hidden factors (H != 0)."""
    rng = np.random.default_rng(100)
    N, T, G = 6000, 20, 200
    B = np.zeros((G, T), dtype=np.float64)
    te = set()
    for t in range(T):
        tg = rng.choice(np.arange(T, G), size=10, replace=False)
        B[tg, t] = rng.choice([-1.0, 1.0], size=10) * 0.65
        for g in tg:
            te.add((t, int(g)))
    H = rng.normal(size=(N, 3))
    Lt = rng.normal(0, 0.6, size=(T, 3))
    Ln = rng.normal(0, 0.6, size=(G - T, 3))
    Zt = rng.normal(size=(N, T)) + H @ Lt.T
    Zn = Zt @ B[T:].T + H @ Ln.T + rng.normal(size=(N, G - T))
    X = np.concatenate([Zt, Zn], axis=1).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    rs, cs = np.where(res.selected)
    tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in te)
    fdp = (len(rs) - tp) / max(len(rs), 1)
    assert fdp <= 0.15, f"Expected CATE-RR confounded FDP <= 0.15, got {fdp:.4f}"
    assert tp / len(te) >= 0.95, f"Expected recall >= 0.95, got {tp / len(te):.4f}"


def test_silent_genes_invariance_in_deconfounding_and_fdr():
    """Regression test: appending >50% all-zero silent genes must not disable deconfounding or inflate FDP."""
    rng = np.random.default_rng(100)
    N, T, G = 4000, 15, 120
    B = np.zeros((G, T), dtype=np.float64)
    te = set()
    for t in range(T):
        tg = rng.choice(np.arange(T, G), size=8, replace=False)
        B[tg, t] = rng.choice([-1.0, 1.0], size=8) * 0.65
        for g in tg:
            te.add((t, int(g)))
    H = rng.normal(size=(N, 3))
    Zt = rng.normal(size=(N, T)) + H @ rng.normal(0, 0.6, size=(T, 3)).T
    Zn = Zt @ B[T:].T + H @ rng.normal(0, 0.6, size=(G - T, 3)).T + rng.normal(size=(N, G - T))
    X_clean = np.concatenate([Zt, Zn], axis=1).astype(np.float32)
    X_padded = np.concatenate([X_clean, np.zeros((N, 150), dtype=np.float32)], axis=1)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r0 = nomos.Nomos(device=dev, seed=42).fit(X_clean, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    r1 = nomos.Nomos(device=dev, seed=42).fit(X_padded, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    assert r0.diagnostics["K_conf"] == r1.diagnostics["K_conf"]
    assert np.allclose(r0.weights, r1.weights[:, :G], atol=1e-4)
    rs, cs = np.where(r1.selected)
    tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in te)
    fdp = (len(rs) - tp) / max(len(rs), 1)
    assert fdp <= 0.15, f"Silent-gene padding inflated FDP to {fdp:.4f}"


def test_streaming_epistasis_collider_free_and_intermediate_kappa_parity():
    """Regression tests: streaming epistasis rejects dominant-TF null counts; intermediate-kappa streaming matches CPU."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(77)
    # 1. Dominant independent TFs at N=34,000 -> streaming epistasis R_epi must stay 0!
    N, G, T = 34000, 30, 6
    means = np.full(G, 2.0); means[:3] = 150.0
    Y = rng.negative_binomial(2.0, 2.0 / (2.0 + means[None, :]), size=(N, G)).astype(np.float32)
    res = nomos.Nomos(device=dev, seed=42).fit(Y, tf_names=list(range(T)), compute_fdr=False)
    assert res.diagnostics["R_epi"] == 0, f"Spurious streaming compositional epistasis: R_epi={res.diagnostics['R_epi']}"

    # 2. Underdispersed Binomial(2) counts (0.5 < kappa < 0.999): transform_chunk_torch matches transform_chunk!
    from nomos._canonical import StreamingCanonicalTransform
    # Smooth fractional-count test (0 < kappa < 1): transform_chunk_torch matches transform_chunk bit-for-bit!
    Xb = (rng.binomial(2, 0.35, size=(500, 20)) + rng.uniform(0.0, 0.15, size=(500, 20))).astype(np.float32)
    tr = StreamingCanonicalTransform(seed=42).fit(Xb, tf_indices=np.arange(4))
    assert 0.05 < tr.kappa_shot < 0.99
    z_cpu, _ = tr.transform_chunk(Xb, 0, 500, apply_copula=True, return_pert=False)
    z_gpu = tr.transform_chunk_torch(Xb, 0, 500, torch.device(dev), apply_copula=True, return_pert=False).cpu().numpy()
    assert float(np.max(np.abs(z_cpu - z_gpu))) < 1e-5


def test_zero_cliff_monotonicity_and_affine_pseudotime_invariance():
    """Verify zero non-monotone spectral jumps, smooth kappa interpolation, and affine pseudotime invariance."""
    # 1. Live strictly monotone spectral contraction in simulate_perturbation() across eig_max ~ 0.90!
    rng_m = np.random.default_rng(42)
    eps_m = rng_m.normal(0.0, 1.0, (3000, 12))
    z_m = np.random.default_rng(777).normal(0.0, 1.0, (3000, 1))
    names_m = [f"TF{i}" for i in range(12)]
    norms_m = []
    for s in [0.4500, 0.4505, 0.45075, 0.4510]:
        Xm = eps_m.copy()
        Xm[:, :6] = s * 3.0 * z_m + np.sqrt(1.0 - 0.2 * s) * eps_m[:, :6]
        mm = nomos.Nomos(device="cpu", seed=42)
        mm.fit(Xm.astype(np.float32), tf_names=names_m, gene_names=names_m, compute_fdr=False)
        norms_m.append(float(np.linalg.norm(mm.simulate_perturbation({"TF0": 1.0}, n_steps=5, as_series=False))))
    assert all(norms_m[i] < norms_m[i + 1] for i in range(len(norms_m) - 1)), f"Non-monotone rollout: {norms_m}"

    # 2. Affine pseudotime invariance: pt and 100*pt + 50 must produce identical weights!
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=300, n_genes=20, n_tfs=5, seed=9)
    pt = np.linspace(0.0, 1.0, 300)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r1 = nomos.Nomos(device=dev, seed=42).fit(Y, tf_names=tfs, gene_names=genes, pseudotime=pt, compute_fdr=False)
    r2 = nomos.Nomos(device=dev, seed=42).fit(Y, tf_names=tfs, gene_names=genes, pseudotime=100.0 * pt + 50.0, compute_fdr=False)
    assert np.allclose(r1.weights, r2.weights, atol=1e-5)

    # 3. Smooth kappa continuity across jittered integers (zero cliff at kappa=0.5!)
    base, genes_j, tfs_j, _ = _make_synthetic_counts(n_cells=600, n_genes=25, n_tfs=5, seed=11)
    u_fix = np.random.default_rng(11).uniform(0.0, 1.0, size=base.shape).astype(np.float32)
    ws = []
    kappas = []
    for eps in [0.18, 0.21, 0.24, 0.27]:
        Xj = np.where(base > 0, base + eps * u_fix, 0.0).astype(np.float32)
        res = nomos.Nomos(device=dev, seed=42).fit(Xj, tf_names=tfs_j, gene_names=genes_j, compute_fdr=False)
        kappas.append(res.diagnostics["kappa_shot"])
        ws.append(res.weights)
    # Verify kappas cross 0.5 smoothly and adjacent weight matrices stay highly correlated (no regime cliff!)
    assert min(kappas) < 0.5 < max(kappas), f"Expected kappas to span 0.5, got {kappas}"
    for i in range(len(ws) - 1):
        c = float(np.corrcoef(ws[i].ravel(), ws[i + 1].ravel())[0, 1])
        assert c > 0.95, f"Discontinuous cliff across kappa={kappas[i]}->{kappas[i+1]}: corr={c:.4f}"


def test_cyclic_boundary_32768_32769_and_sym2_epistasis_invariance():
    """Verify zero cyclic cliff across N=32,768->32,769 and zero epistasis cliff across T=32->33 or silent genes."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Cyclic negative-feedback parity across 32,768 -> 32,769
    N, G, T = 32769, 12, 4
    B = np.zeros((G, G))
    B[1, 0] = 0.75; B[0, 1] = -0.75; B[2, 1] = 0.70; B[3, 2] = 0.65
    for g in range(T, G):
        B[g, g % T] = 0.75
    ep = (np.random.default_rng(42).gamma(1.3, 1.0, size=(N, G)) - 1.3) / np.sqrt(1.3)
    Zc = (ep @ np.linalg.inv(np.eye(G) - B).T).astype(np.float32)
    ra = nomos.Nomos(device=dev, seed=42).fit(Zc[:32768], tf_names=list(range(T)), compute_fdr=False)
    rb = nomos.Nomos(device=dev, seed=42).fit(Zc[:32769], tf_names=list(range(T)), compute_fdr=False)
    assert abs(ra.diagnostics["lam_cyc"] - rb.diagnostics["lam_cyc"]) < 0.02
    assert float(np.max(np.abs(ra.weights[:, :T] - rb.weights[:, :T]))) < 0.02

    # 2. Orthogonally invariant Sym^2 epistasis across T=32 -> 33 and appended silent TF + 100 silent non-TFs
    rng = np.random.default_rng(0)
    Ne, Ge = 2000, 80
    Z0 = rng.normal(size=(Ne, Ge))
    Z0[:, 1] = 0.85 * Z0[:, 0] + np.sqrt(1.0 - 0.85 ** 2) * rng.normal(size=Ne)
    Z0[:, 33:50] += (2.0 * np.tanh(Z0[:, 0]) * np.tanh(Z0[:, 1]))[:, None]
    Z0 = Z0.astype(np.float32)
    r32 = nomos.Nomos(device=dev, seed=42).fit(Z0, tf_names=list(range(32)), compute_fdr=False)
    r33 = nomos.Nomos(device=dev, seed=42).fit(Z0, tf_names=list(range(33)), compute_fdr=False)
    Z_sil = np.hstack([Z0[:, :32], np.zeros((Ne, 1), dtype=np.float32), Z0[:, 32:], np.zeros((Ne, 100), dtype=np.float32)])
    rsil = nomos.Nomos(device=dev, seed=42).fit(Z_sil, tf_names=list(range(33)), compute_fdr=False)
    assert r32.diagnostics["R_epi"] >= 1 and r33.diagnostics["R_epi"] >= 1
    assert rsil.diagnostics["R_epi"] == r32.diagnostics["R_epi"]
    assert abs(rsil.diagnostics["gamma_epi"] - r32.diagnostics["gamma_epi"]) < 1e-3


def test_degenerate_constant_rank1_and_small_n_fdr():
    """Verify constant matrices, exact rank-1 collinear matrices, and N=39 small-sample FDR never crash."""
    # Constant matrix
    X_const = np.full((200, 20), 2.0, dtype=np.float32)
    rc = nomos.Nomos(device="cpu", seed=42).fit(X_const, tf_names=list(range(5)))
    assert np.all(rc.weights == 0.0) and np.all(np.isfinite(rc.weights))

    # Exact rank-1 collinear matrix
    rng = np.random.default_rng(42)
    X_r1 = (rng.uniform(0, 10, (500, 1)) @ rng.uniform(0.5, 2.0, (1, 30))).astype(np.float32)
    rr1 = nomos.Nomos(device="cpu", seed=42).fit(X_r1, tf_names=list(range(8)))
    assert np.all(np.isfinite(rr1.weights))

    # N=39 small-sample FDR produces valid qvalues & selected (no silent None cliff at N=40)
    X_n = rng.standard_normal((39, 30)).astype(np.float32) + 5.0
    r39 = nomos.Nomos(device="cpu", seed=42).fit(X_n, tf_names=list(range(8)), compute_fdr=True)
    assert r39.selected is not None and r39.qvalues is not None


def test_log1p_sparse_kconf_and_vuong_stability():
    """Verify unit-variance copula keeps K_conf bounded on sparse log1p(CP10K) counts and Vuong flow is stable under 1-cell drops."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(19)
    N, G, T = 1500, 300, 10
    H = rng.normal(size=(N, 3))
    Lam = rng.normal(0.0, 0.5, size=(G, 3))
    Y_raw = rng.poisson(np.exp(np.clip(H @ Lam.T - 1.8, -4.0, 2.5))).astype(np.float32)
    lib = np.maximum(Y_raw.sum(axis=1, keepdims=True), 1.0)
    X_log1p = np.log1p(Y_raw * (1e4 / lib)).astype(np.float32)
    res_raw = nomos.Nomos(device=dev, seed=42).fit(Y_raw, tf_names=list(range(T)), compute_fdr=False)
    res_log = nomos.Nomos(device=dev, seed=42).fit(X_log1p, tf_names=list(range(T)), compute_fdr=False)
    # Unit-variance copula prevents sparse tied-zero K_conf explosion (must stay close to raw-count K_conf!)
    assert res_log.diagnostics["K_conf"] <= max(res_raw.diagnostics["K_conf"] * 3, 15), (
        f"Sparse log1p K_conf exploded: {res_log.diagnostics['K_conf']} vs raw {res_raw.diagnostics['K_conf']}"
    )
    # Stabilized Vuong cyclic flow stays consistent across 1-cell drops
    r_drop = nomos.Nomos(device=dev, seed=42).fit(X_log1p[:-1], tf_names=list(range(T)), compute_fdr=False)
    assert abs(res_log.diagnostics["lam_cyc"] - r_drop.diagnostics["lam_cyc"]) < 0.05


def test_copula_row_independence_t1_ipr_and_tiny_positive_scale():
    """Verify copula row-independence (1-cell activity & sorted-chunk invariance), T=1 IPR silent-TF invariance, and tiny positive scale invariance."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Row-independent copula: 1-cell cell_activity matches batch & sorted 2-cell-type N=16,384 is chunk-invariant!
    rng = np.random.default_rng(77)
    N_c, G_c, T_c = 16384, 30, 6
    X_a = rng.normal(0.0, 1.0, size=(N_c // 2, G_c))
    X_b = rng.normal(0.0, 1.0, size=(N_c // 2, G_c))
    X_a[:, :10] -= 0.7; X_b[:, :10] += 0.7
    X_sorted = np.vstack([X_a, X_b]).astype(np.float32)
    m_8k = nomos.Nomos(device=dev, seed=42, chunk_size=8192)
    r_8k = m_8k.fit(X_sorted, tf_names=list(range(T_c)), compute_fdr=False)
    r_16k = nomos.Nomos(device=dev, seed=42, chunk_size=16384).fit(X_sorted, tf_names=list(range(T_c)), compute_fdr=False)
    rel_chunk = float(np.linalg.norm(r_8k.weights - r_16k.weights) / max(np.linalg.norm(r_16k.weights), 1e-8))
    assert rel_chunk < 1e-3, f"Sorted continuous chunk-size discrepancy: {rel_chunk}"
    act_full = m_8k.cell_activity(X_sorted[:32])
    act_one = m_8k.cell_activity(X_sorted[:1])
    assert np.allclose(act_one.to_numpy()[0], act_full.to_numpy()[0], atol=1e-4)

    # 2. T=1 IPR silent-TF invariance (no len(tf_idx) >= 2 cliff!)
    X_t1 = rng.normal(size=(600, 40)).astype(np.float32)
    X_t1[:, 2:20] += 0.7 * X_t1[:, [0]]
    X_t1[:, 1] = 0.0
    r_t1 = nomos.Nomos(device=dev, seed=42).fit(X_t1, tf_names=[0], compute_fdr=False)
    r_t2_sil = nomos.Nomos(device=dev, seed=42).fit(X_t1, tf_names=[0, 1], compute_fdr=False)
    assert np.allclose(r_t1.weights[0], r_t2_sil.weights[0], atol=1e-3)

    # 3. Tiny positive float scale robustness (1e-13 * abs(X) must NOT wipe active_mask or produce NaN!)
    X_pos = np.abs(rng.normal(size=(400, 25))).astype(np.float32) + 0.1
    X_pos[:, 5:] += 0.6 * X_pos[:, :5] @ rng.normal(0, 0.5, size=(5, 20)).astype(np.float32)
    X_pos = np.maximum(X_pos, 1e-3).astype(np.float32)
    r_base = nomos.Nomos(device="cpu", seed=42).fit(X_pos, tf_names=list(range(5)), compute_fdr=False)
    r_tiny = nomos.Nomos(device="cpu", seed=42).fit((X_pos * 1e-13).astype(np.float64), tf_names=list(range(5)), compute_fdr=False)
    assert np.all(np.isfinite(r_tiny.weights)) and np.linalg.norm(r_tiny.weights) > 0.1
    assert float(np.corrcoef(r_base.weights.ravel(), r_tiny.weights.ravel())[0, 1]) > 0.90
    # Signed continuous data is strictly scale-invariant down to 1e-13!
    X_sgn = (X_pos - X_pos.mean(axis=0, keepdims=True)).astype(np.float64)
    r_s1 = nomos.Nomos(device="cpu", seed=42).fit(X_sgn, tf_names=list(range(5)), compute_fdr=False)
    r_s2 = nomos.Nomos(device="cpu", seed=42).fit(X_sgn * 1e-13, tf_names=list(range(5)), compute_fdr=False)
    assert np.allclose(r_s1.weights, r_s2.weights, atol=1e-5)


def test_cell_activity_aligns_genes_by_name():
    """cell_activity() aligns AnnData and DataFrame columns by gene name rather than position."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    N, G, T = 240, 24, 4
    tf = rng.normal(0.0, 1.0, size=(N, T))
    W = np.zeros((T, G), dtype=np.float64)
    W[np.arange(T), np.arange(T)] = 1.0
    for g in range(T, G):
        W[rng.integers(T), g] = rng.choice([-1.0, 1.0]) * 0.8
    genes = [f"g{i}" for i in range(G)]
    counts = rng.poisson(np.exp(1.0 + 0.6 * (tf @ W) + rng.normal(0.0, 0.2, size=(N, G)))).astype(np.float32)
    df = pd.DataFrame(counts, columns=genes)

    model = nomos.Nomos(device="cpu", seed=0)
    model.fit(df, tf_names=genes[:T], compute_fdr=False)
    act_ref = model.cell_activity(df)

    perm = list(rng.permutation(genes))
    act_df_perm = model.cell_activity(df[perm])
    assert np.allclose(act_df_perm.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    adata = ad.AnnData(X=sp.csr_matrix(counts), var=pd.DataFrame(index=genes))
    act_ad_perm = model.cell_activity(adata[:, perm].copy())
    assert np.allclose(act_ad_perm.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    df_extra = df[perm].copy()
    df_extra["extra_gene"] = 1.0
    act_df_extra = model.cell_activity(df_extra)
    assert np.allclose(act_df_extra.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    adata_extra = ad.AnnData(
        X=df_extra.to_numpy(dtype=np.float32),
        var=pd.DataFrame(index=list(df_extra.columns)),
    )
    act_ad_extra = model.cell_activity(adata_extra)
    assert np.allclose(act_ad_extra.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    with pytest.raises(KeyError):
        model.cell_activity(df[genes[:-1]])


def test_duplicate_tf_names_are_deduplicated():
    """Duplicate TF names or equivalent integer indices must not duplicate predictor columns."""
    Y, genes, tfs, _ = _make_synthetic_counts(seed=7)
    r1 = nomos.Nomos(device="cpu", seed=1).fit(Y, gene_names=genes, tf_names=tfs, compute_fdr=False)
    r2 = nomos.Nomos(device="cpu", seed=1).fit(Y, gene_names=genes, tf_names=tfs + [tfs[0], 0], compute_fdr=False)
    assert list(r2.tf_names) == list(r1.tf_names)
    np.testing.assert_allclose(r2.weights, r1.weights)


def test_dataframe_prior_aligns_by_name_and_validates_labels():
    """Labeled DataFrame priors must align by TF row and gene column name, not position."""
    import pandas as pd

    Y, genes, tfs, _ = _make_synthetic_counts(seed=11)
    rng = np.random.default_rng(11)
    T, G = len(tfs), len(genes)
    P_raw = rng.uniform(0.1, 3.0, size=(T, G)).astype(np.float64)
    P_df = pd.DataFrame(P_raw, index=tfs, columns=genes)

    # Permute both TF rows and gene columns (e.g., alphabetical export vs unsorted adata.var_names)
    row_perm = list(rng.permutation(tfs))
    col_perm = list(rng.permutation(genes))
    P_perm = P_df.loc[row_perm, col_perm]

    # Superset DataFrame with extra TFs and extra genes
    P_super = P_perm.copy()
    P_super["EXTRA_GENE"] = 5.0
    P_super.loc["EXTRA_TF"] = 2.0

    r_arr = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_raw, compute_fdr=True)
    r_df = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_df, compute_fdr=True)
    r_perm = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_perm, compute_fdr=True)
    r_super = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_super, compute_fdr=True)

    for res in (r_df, r_perm, r_super):
        np.testing.assert_allclose(res.weights, r_arr.weights, atol=1e-6)
        np.testing.assert_array_equal(res.selected, r_arr.selected)
        np.testing.assert_allclose(res.qvalues, r_arr.qvalues, atol=1e-6)

    # Missing TF row label -> clear ValueError
    with pytest.raises(ValueError, match="absent from prior index"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_df.iloc[:-1, :], compute_fdr=False)

    # Missing gene column label -> clear ValueError
    with pytest.raises(ValueError, match="absent from prior columns"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_df.iloc[:, :-1], compute_fdr=False)

    # Duplicate row or column labels -> clear ValueError
    P_dup_row = pd.concat([P_df, P_df.iloc[:1, :]], axis=0)
    with pytest.raises(ValueError, match="duplicate row labels"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_dup_row, compute_fdr=False)

    P_dup_col = pd.concat([P_df, P_df.iloc[:, :1]], axis=1)
    with pytest.raises(ValueError, match="duplicate column labels"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_dup_col, compute_fdr=False)


def test_state_weights_preserve_tf_to_tf_and_groupby_and_assign_states():
    """Cell-state regulons preserve TF->TF edges, support groupby labels & assign_states()."""
    rng = np.random.default_rng(101)
    N, G, T = 1200, 60, 8
    Zt = rng.normal(size=(N, T))
    # True directed TF->TF chain: TF0 -> TF1 -> TF2 -> TF3
    Zt[:, 1] += 0.8 * Zt[:, 0]
    Zt[:, 2] += 0.8 * Zt[:, 1]
    Zt[:, 3] += 0.8 * Zt[:, 2]
    Zn = Zt @ rng.normal(0, 0.3, size=(T, G - T)) + rng.normal(size=(N, G - T))
    X = np.hstack([Zt, Zn]).astype(np.float32)
    labels = np.array(["TypeA"] * (N // 2) + ["TypeB"] * (N - N // 2))
    genes = [f"G{i}" for i in range(G)]

    # 1. Unsupervised landmarks: TF->TF chain edges must NOT be crushed 900x!
    m = nomos.Nomos(device="cpu", seed=42)
    r = m.fit(X, tf_names=genes[:T], gene_names=genes, compute_fdr=False)
    chain_glob = np.mean([abs(r.weights[0, 1]), abs(r.weights[1, 2]), abs(r.weights[2, 3])])
    chain_loc = float(np.max([np.mean([abs(w[0, 1]), abs(w[1, 2]), abs(w[2, 3])]) for w in r.state_weights]))
    assert chain_loc > 0.25 * chain_glob, f"state_weights TF->TF collapsed ({chain_loc} vs {chain_glob})"
    st = m.assign_states(X[:50])
    assert len(st) == 50 and set(st).issubset(set(r.state_names))

    # 2. Labeled groupby cell-type regulons + state-targeted simulate_perturbation
    m2 = nomos.Nomos(device="cpu", seed=42)
    r2 = m2.fit(X, tf_names=genes[:T], gene_names=genes, groupby=labels, compute_fdr=False)
    assert r2.state_names == ["TypeA", "TypeB"]
    df_a = r2.cell_state_regulons("TypeA")
    assert df_a.shape == (T, G)
    chain_grp = np.mean([abs(df_a.iloc[0, 1]), abs(df_a.iloc[1, 2]), abs(df_a.iloc[2, 3])])
    assert chain_grp > 0.5 * chain_glob
    sh_a = m2.simulate_perturbation({"G0": 1.0}, state="TypeA")
    assert sh_a.shape == (G,) and np.all(np.isfinite(sh_a.to_numpy()))


def test_backed_sparse_h5ad_and_csc_and_fractional_counts(tmp_path):
    """Backed sparse log1p h5ad, CSC->CSR parity, and fractional counts."""
    import anndata as ad
    import scipy.sparse as sp

    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=600, n_genes=40, n_tfs=6, seed=9)
    lib = np.maximum(Y.sum(axis=1, keepdims=True), 1.0)
    X_log = sp.csr_matrix(np.log1p(Y * (1e4 / lib)).astype(np.float32))
    adata = ad.AnnData(X=X_log, var=pd.DataFrame(index=genes))
    p_h5 = tmp_path / "backed_log1p.h5ad"
    adata.write_h5ad(p_h5)

    # 1. Backed sparse h5ad + log1p must NOT crash at _canonical.py!
    ab = ad.read_h5ad(p_h5, backed="r")
    try:
        r_mem = nomos.Nomos(device="cpu", seed=42).fit(adata, tf_names=tfs, compute_fdr=False)
        r_bck = nomos.Nomos(device="cpu", seed=42).fit(ab, tf_names=tfs, compute_fdr=False)
        np.testing.assert_allclose(r_bck.weights, r_mem.weights, atol=1e-5)
    finally:
        ab.file.close()

    # 2. CSC matches CSR identically
    r_csr = nomos.Nomos(device="cpu", seed=42).fit(sp.csr_matrix(Y), gene_names=genes, tf_names=tfs, compute_fdr=False)
    r_csc = nomos.Nomos(device="cpu", seed=42).fit(sp.csc_matrix(Y), gene_names=genes, tf_names=tfs, compute_fdr=False)
    np.testing.assert_allclose(r_csc.weights, r_csr.weights, atol=1e-6)

    # 3. Fractional EM / SoupX counts (0 < kappa < 1) run cleanly with finite weights
    rng = np.random.default_rng(9)
    Y_frac = np.where(Y > 0, Y + rng.uniform(0.0, 0.25, size=Y.shape), 0.0).astype(np.float32)
    r_fr = nomos.Nomos(device="cpu", seed=42).fit(Y_frac, gene_names=genes, tf_names=tfs, compute_fdr=False)
    assert 0.0 < r_fr.diagnostics["kappa_shot"] < 1.0
    assert float(np.corrcoef(r_fr.weights.ravel(), r_csr.weights.ravel())[0, 1]) > 0.90


def test_t1_deconfounding_and_contractive_cyclic_flow():
    """T=1 deconfounds shared non-TF factors and cyclic flow stays strictly contractive (rho < 1)."""
    rng = np.random.default_rng(31)
    # 1. T=1 with 5 strong shared non-TF confounders must shrink confounders (NOT psi=0!)
    N, G = 2000, 150
    H = rng.normal(size=(N, 5))
    tf0 = rng.normal(size=(N, 1)) + H @ rng.normal(0, 0.4, size=(1, 5)).T
    Zn = H @ rng.normal(0, 0.7, size=(G - 1, 5)).T + rng.normal(size=(N, G - 1))
    Zn[:, :20] += 0.7 * tf0
    X = np.hstack([tf0, Zn]).astype(np.float32)
    r1 = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=[0], compute_fdr=False)
    assert r1.diagnostics["K_conf"] >= 3
    # True targets 1..20 must rank sharply above confounded non-targets 21..149!
    true_w = np.mean(np.abs(r1.weights[0, 1:21]))
    null_w = np.mean(np.abs(r1.weights[0, 21:]))
    assert true_w > 3.0 * null_w, f"T=1 failed to separate true targets from confounders: {true_w} vs {null_w}"

    # 2. Contractive cyclic flow at T=50 must NEVER produce spectral radius >= 1!
    from nomos._solver import _cyclic_nongaussian_core
    Z50 = (rng.gamma(1.5, 1.0, size=(2000, 50)) - 1.5).astype(np.float32)
    W_cyc, lam_cyc = _cyclic_nongaussian_core(Z50, np.ones(50, dtype=bool), torch.device("cpu"), seed=42)
    rho = float(np.max(np.abs(np.linalg.eigvals(W_cyc))))
    assert rho < 1.0, f"cyclic flow returned unstable W with spectral radius {rho:.3f} >= 1!"


def test_matrix_free_boundary_2048_2049_continuity():
    """Exact materialized (G=2,048) vs matrix-free randomized-subspace (G=2,049) continuity."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(55)
    N, T, G = 1500, 12, 2049
    H = rng.normal(size=(N, 4)).astype(np.float32)
    Zt = (rng.normal(size=(N, T)) + H @ rng.normal(0, 0.5, size=(T, 4)).T).astype(np.float32)
    W_true = np.zeros((T, G - T), dtype=np.float32)
    for t in range(T):
        W_true[t, t * 20 : (t + 1) * 20] = 0.65
    Zn = (Zt @ W_true + H @ rng.normal(0, 0.5, size=(G - T, 4)).T + rng.normal(size=(N, G - T))).astype(np.float32)
    X = np.hstack([Zt, Zn])

    r_ex = nomos.Nomos(device=dev, seed=42).fit(X[:, :2048], tf_names=list(range(T)), compute_fdr=True)
    r_mf = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True)
    corr_w = float(np.corrcoef(r_ex.weights.ravel(), r_mf.weights[:, :2048].ravel())[0, 1])
    assert abs(r_ex.diagnostics["K_conf"] - r_mf.diagnostics["K_conf"]) <= 1
    assert corr_w > 0.99, f"Matrix-free boundary cliff across G=2048->2049: corr={corr_w:.4f}"


def test_batch_donor_downdate_perturbation_fusion_prior_mask_and_exact_ko():
    """donor_key downdate, perturbation_key fusion, prior_mask, unit-invariant prior, and exact steady-state KO solve."""
    rng = np.random.default_rng(88)
    N, G, T = 1200, 60, 6
    donors = np.repeat(np.arange(4), N // 4)
    donor_eff = rng.normal(0, 2.5, size=(4, G))  # huge donor shift!
    Zt = rng.normal(size=(N, T))
    Zn = np.zeros((N, G - T))
    Zn[:, :6] = 0.7 * Zt  # 1 true target per TF
    Zn += rng.normal(size=(N, G - T))
    X = (np.hstack([Zt, Zn]) + donor_eff[donors]).astype(np.float32)
    genes = [f"G{i}" for i in range(G)]

    # 1. Exact within-donor Gram downdate recovers true targets cleanly despite massive donor shifts
    m_d = nomos.Nomos(device="cpu", seed=42)
    r_d = m_d.fit(X, gene_names=genes, tf_names=genes[:T], donor_key=donors, compute_fdr=True)
    diag_true = np.mean([abs(r_d.weights[t, T + t]) for t in range(T)])
    off_null = np.mean([abs(r_d.weights[t, g]) for t in range(T) for g in range(T, G) if g != T + t])
    assert diag_true > 5.0 * off_null

    # 2. Unit-invariant prior (prior * 100.0 gives identical weights!) + hard prior_mask zeros disallowed edges
    P = rng.uniform(0.0, 1.0, size=(T, G))
    M = np.zeros((T, G), dtype=bool)
    for t in range(T):
        M[t, T + t] = True
        M[t, T + ((t + 1) % T)] = True
    r_p1 = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:T], donor_key=donors, prior=P, prior_mask=M, compute_fdr=True)
    r_p100 = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:T], donor_key=donors, prior=P * 100.0, prior_mask=M, compute_fdr=True)
    np.testing.assert_allclose(r_p1.weights, r_p100.weights, atol=1e-6)
    assert np.all(r_p1.weights[~M] == 0.0) and np.all(~r_p1.selected[~M])

    # 3. Exact clamped steady-state solve matches 100-step discrete propagation to < 1e-5!
    s_exact = m_d.simulate_perturbation({"G0": -1.5}, n_steps=None, as_series=False)
    s_100 = m_d.simulate_perturbation({"G0": -1.5}, n_steps=100, as_series=False)
    np.testing.assert_allclose(s_exact, s_100, atol=1e-5)

    # 4. Interventional perturbation_key fusion lifts perturbed TF's true target strongly!
    X_ctrl = rng.normal(size=(600, G)).astype(np.float32)
    X_pert = rng.normal(size=(80, G)).astype(np.float32)
    X_pert[:, 0] -= 2.5   # CRISPRi knockdown of G0
    X_pert[:, 15] -= 2.0  # downstream target G15 drops strongly under G0 KD
    X_all = np.vstack([X_ctrl, X_pert])
    p_lbl = np.array(["NT"] * 600 + ["G0"] * 80)
    r_int = nomos.Nomos(device="cpu", seed=42).fit(
        X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=p_lbl, control_label="NT", compute_fdr=False
    )
    assert r_int.weights[0, 15] > 0.05 and int(np.argmax(np.abs(r_int.weights[0]))) == 15


def test_fast_regulons_lowrank_propagator_and_multithread_cpu_cholesky():
    """Vectorized regulons(), low-rank (G x T) propagator, and multi-thread CPU ridge solve."""
    import time as _time
    rng = np.random.default_rng(12)
    # 1. Multi-thread CPU Cholesky at T=200 must complete fast without hanging (SPD Cholesky)
    X = rng.normal(size=(800, 260)).astype(np.float32)
    X[:, 200:] += 0.5 * X[:, :60]
    m = nomos.Nomos(device="cpu", seed=42)
    res = m.fit(X, tf_names=list(range(200)), compute_fdr=False)
    assert res.weights.shape == (200, 260) and np.all(np.isfinite(res.weights))
    # 2. Low-rank (G x T) propagator shape (NOT G x G!)
    A_cols, A_tt = m._prep_propagator()
    assert A_cols.shape == (260, 200) and A_tt.shape == (200, 200)
    # 3. Vectorized regulons() speed & exactness on T=100 x G=2,000
    W_big = rng.normal(size=(100, 2000)).astype(np.float32)
    r_big = nomos.GRNResult(weights=W_big, tf_names=[f"G{i}" for i in range(100)], gene_names=[f"G{i}" for i in range(2000)])
    t0 = _time.perf_counter()
    df_top = r_big.regulons(fdr=None, top_k=500)
    dt = _time.perf_counter() - t0
    assert len(df_top) == 500 and dt < 0.5, f"regulons() too slow: {dt:.2f}s"
    assert df_top["abs_weight"].is_monotonic_decreasing


def test_perturbation_fusion_continuous_under_weak_and_noisy_guides():
    """Verify perturbation_key fusion never blows up or flips signs when on-target TF shift is tiny or pure noise."""
    rng = np.random.default_rng(202)
    N_ctrl, N_pert, G, T = 800, 100, 40, 6
    genes = [f"G{i}" for i in range(G)]
    X_ctrl = rng.normal(size=(N_ctrl, G)).astype(np.float32)
    r_ctrl = nomos.Nomos(device="cpu", seed=42).fit(X_ctrl, gene_names=genes, tf_names=genes[:T], compute_fdr=False)
    for tf_shift in [-0.01, 0.0, 0.003]:
        X_pert = rng.normal(size=(N_pert, G)).astype(np.float32)
        X_pert[:, 0] += tf_shift
        X_pert[:, 15] -= 2.0
        X_all = np.vstack([X_ctrl, X_pert])
        p_lbl = np.array(["NT"] * N_ctrl + ["G0"] * N_pert)
        m = nomos.Nomos(device="cpu", seed=42)
        r = m.fit(X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=p_lbl, control_label="NT", compute_fdr=False)
        # No blowup or sign-flip: noisy guide (|t_tf| < 3) leaves weights identical to observational controls!
        np.testing.assert_allclose(r.weights, r_ctrl.weights, atol=1e-6)
        sh = m.simulate_perturbation({"G0": 1.0}, as_series=False)
        assert float(np.max(np.abs(sh))) < 5.0


def test_matrix_free_adaptive_rank_doubling_above_128_factors():
    """Verify matrix-free randomized subspace auto-expands rank 128 -> 256 when > 128 hidden factors exist."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(303)
    N, G, T, K_true = 4000, 2100, 12, 135
    H = rng.normal(size=(N, K_true)).astype(np.float32)
    L_n = rng.normal(0, 0.35, size=(G - T, K_true)).astype(np.float32)
    L_t = rng.normal(0, 0.35, size=(T, K_true)).astype(np.float32)
    Zt = (rng.normal(size=(N, T)).astype(np.float32) + H @ L_t.T)
    Zn = (H @ L_n.T + rng.normal(size=(N, G - T)).astype(np.float32))
    for t in range(T):
        Zn[:, t * 10 : (t + 1) * 10] += 0.8 * Zt[:, [t]]
    X = np.hstack([Zt, Zn])
    r = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=False)
    assert r.diagnostics["K_conf"] > 128, f"Matrix-free rank failed to expand past 128: K_conf={r.diagnostics['K_conf']}"


def test_donor_key_split_half_parity_across_2048_2049():
    """Verify donor_key/batch_key split-half centering is identical across materialized (G=2048) and matrix-free (G=2049)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(404)
    N, T, G, D = 2400, 10, 2049, 8
    donors = np.repeat(np.arange(D), N // D)
    donor_eff = rng.normal(0, 1.8, size=(D, G)).astype(np.float32)
    Zt = rng.normal(size=(N, T)).astype(np.float32)
    Zn = rng.normal(size=(N, G - T)).astype(np.float32)
    for t in range(T):
        Zn[:, t * 8 : (t + 1) * 8] += 0.75 * Zt[:, [t]]
    X = np.hstack([Zt, Zn]) + donor_eff[donors]
    r_ex = nomos.Nomos(device=dev, seed=42).fit(X[:, :2048], tf_names=list(range(T)), donor_key=donors, compute_fdr=True)
    r_mf = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), donor_key=donors, compute_fdr=True)
    sel_ex = r_ex.selected
    sel_mf = r_mf.selected[:, :2048]
    jacc = float((sel_ex & sel_mf).sum() / max((sel_ex | sel_mf).sum(), 1))
    q_corr = float(np.corrcoef(r_ex.qvalues.ravel(), r_mf.qvalues[:, :2048].ravel())[0, 1])
    assert jacc >= 0.98, f"donor_key 2048->2049 Jaccard drop: {jacc:.4f}"
    assert q_corr >= 0.99, f"donor_key 2048->2049 q-value corr drop: {q_corr:.4f}"


def test_weighted_mirror_ebh_consistency_and_correlated_prior_fdr():
    """Regression: pre-threshold mirror weighting keeps selected == (qvalues <= alpha) and controls FDP under correlated priors."""
    from nomos._canonical import mirror_fdr_ebh
    rng = np.random.default_rng(7)
    fdps = []
    for _ in range(30):
        T, G = 10, 500
        W1 = rng.normal(0.0, 1.0, size=(T, G))
        W2 = rng.normal(0.0, 1.0, size=(T, G))
        is_true = np.zeros((T, G), dtype=bool)
        is_true[0, 10:40] = True
        W1[is_true] += 4.0
        W2[is_true] += 4.0
        prior = np.full((T, G), 0.01, dtype=np.float64)
        prior[0, 10:110] = 100.0  # shared high prior across 30 true + 70 null
        out = mirror_fdr_ebh(W1, W2, np.arange(T), prior_weights=prior, alpha=0.05)
        sel = out["selected"]
        np.testing.assert_array_equal(sel, out["qvalues"] <= 0.05)
        if sel.sum() > 0:
            fdps.append(float((sel & ~is_true).sum()) / float(sel.sum()))
        else:
            fdps.append(0.0)
    assert float(np.mean(fdps)) <= 0.10, f"Inflated mean FDP under correlated prior: {np.mean(fdps):.4f}"


def test_smooth_contractive_W_contracts_skew_symmetric_cycle():
    """Regression: zero-row-sum skew-symmetric cycle must be strictly contracted (sigma_max < 1.0)."""
    from nomos._solver import _smooth_contractive_W
    W_skew = torch.tensor([[0.0, 2.0, -2.0], [-2.0, 0.0, 2.0], [2.0, -2.0, 0.0]], dtype=torch.float32)
    off = 1.0 - torch.eye(3)
    W_eff = _smooth_contractive_W(W_skew, off)
    smax = float(torch.linalg.svdvals(W_eff).max().item())
    assert smax < 1.0, f"Skew-symmetric cycle not contracted: sigma_max={smax:.4f}"


def test_velocity_operator_zero_diagonal_under_ties_and_affine_slope():
    """Regression: centered leave-self-out velocity operator has strictly zero diagonal even under exact ties."""
    from nomos._solver import _build_sparse_velocity_operator
    rng = np.random.default_rng(13)
    Nv = 400
    pt = np.sort(rng.beta(0.5, 2.0, size=Nv))
    pt[:20] = 0.0
    coords = pt[:, None].astype(np.float32)
    L = _build_sparse_velocity_operator(coords, pt, torch.device("cpu"))
    assert float(np.max(np.abs(L.diagonal()))) == 0.0
    assert float(np.max(np.abs(np.asarray(L.sum(axis=1)).ravel()))) < 1e-4
    # On a pure linear ramp Z = 3*t + 1 away from ties, L @ Z recovers slope ~3.0
    slope = L @ (3.0 * pt + 1.0)
    assert abs(float(np.median(slope[40:-40])) - 3.0) < 0.05


def test_prior_mask_enforced_inside_regression():
    """Regression: a collinear TF excluded by prior_mask must not steal weight from the allowed TF."""
    rng = np.random.default_rng(29)
    N, G, T = 2000, 30, 6
    Zt = rng.normal(size=(N, T))
    Zt[:, 1] = 0.99 * Zt[:, 0] + np.sqrt(1.0 - 0.99 ** 2) * rng.normal(size=N)  # near-duplicate of TF0
    Zn = rng.normal(size=(N, G - T))
    Zn[:, 0] += 1.0 * Zt[:, 0]
    X = np.hstack([Zt, Zn]).astype(np.float32)
    mask = np.ones((T, G), dtype=bool)
    mask[1, T] = False  # disallow TF1 -> G6
    r_masked = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), prior_mask=mask, compute_fdr=False)
    r_unmasked = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), compute_fdr=False)
    assert r_masked.weights[1, T] == 0.0
    # When TF1 is excluded inside ridge, TF0 recovers the full effect (~2x larger than when split with TF1)
    assert r_masked.weights[0, T] > 1.4 * r_unmasked.weights[0, T]

    # The inferred states use different local weights. Only target T is restricted.
    masked = np.stack(r_masked.state_weights)
    full = np.stack(r_unmasked.state_weights)
    assert len(masked) > 1
    assert np.all(masked[:, 1, T] == 0)
    assert not np.allclose(masked[:, 0, T], full[:, 0, T])
    np.testing.assert_allclose(masked[:, :, T + 1:], full[:, :, T + 1:], atol=1e-5)


def test_grouped_regulons_ignore_excluded_predictor():
    rng = np.random.default_rng(31)
    a, y, noise = rng.normal(size=(3, 800))
    y += 0.5 * a
    excluded = a + y + 0.4 * noise
    mask = np.zeros((2, 3), dtype=bool)
    mask[0, 2] = True
    groups = np.repeat(["A", "B"], 400)

    def fit(z):
        x = np.column_stack([a, z, y]).astype(np.float32)
        result = nomos.Nomos(device="cpu", seed=0).fit(
            x, tf_names=[0, 1], prior_mask=mask, groupby=groups, compute_fdr=False,
        )
        assert result.state_names == ["A", "B"]
        return np.stack(result.state_weights)

    # Only the excluded predictor changes. The allowed predictor and target stay fixed.
    observed = fit(excluded)
    shuffled = fit(rng.permutation(excluded))
    assert np.all(observed[:, ~mask] == 0)
    np.testing.assert_allclose(observed, shuffled, atol=1e-5)
    assert np.all(observed[:, 0, 2] > 0)


def test_mutilated_sem_cascade_separation_and_no_double_propagation():
    """Regression: mutilated-SEM fusion isolates direct C->D edge and keeps indirect A->D near zero under do(A, C=0)."""
    rng = np.random.default_rng(23)
    G, T = 35, 5
    genes = [f"G{i}" for i in range(G)]

    def sim(n, clamp=None):
        eps = rng.normal(size=(n, G))
        Z = eps.copy()
        if clamp and 0 in clamp:
            Z[:, 0] = clamp[0] + 0.3 * eps[:, 0]
        Z[:, 1] = 0.8 * Z[:, 0] + eps[:, 1]
        if clamp and 1 in clamp:
            Z[:, 1] = clamp[1] + 0.3 * eps[:, 1]
        Z[:, 2] = 0.8 * Z[:, 1] + eps[:, 2]
        if clamp and 2 in clamp:
            Z[:, 2] = clamp[2] + 0.3 * eps[:, 2]
        Z[:, 10] = 0.8 * Z[:, 2] + eps[:, 10]
        return Z.astype(np.float32)

    X_all = np.vstack([sim(800), sim(150, {0: -3.0}), sim(150, {1: -3.0}), sim(150, {2: -3.0})])
    pl = np.array(["NT"] * 800 + ["G0"] * 150 + ["G1"] * 150 + ["G2"] * 150)
    m = nomos.Nomos(device="cpu", seed=42)
    r = m.fit(X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=pl, control_label="NT", compute_fdr=False)
    assert abs(r.weights[2, 10]) > 10.0 * max(abs(r.weights[0, 10]), 1e-6)
    sh = m.simulate_perturbation({"G0": -3.0, "G2": 0.0})
    assert abs(float(sh["G10"])) < 0.45, f"Indirect A->D leaked under do(A=-3, C=0): {sh['G10']:.3f}"


def test_batch_stratified_interventional_fusion_and_combinatorial_label():
    """Regression: Mantel-Haenszel batch stratification cancels imbalanced batch shifts in perturbation_key fusion."""
    rng = np.random.default_rng(37)
    G, T = 30, 5
    genes = [f"G{i}" for i in range(G)]
    # Batch 0 and Batch 1 differ by +5.0 on a spurious gene G12
    X_c0 = rng.normal(size=(400, G)); X_c0[:, 12] += 5.0
    X_c1 = rng.normal(size=(400, G))
    # Perturbation G0+G1 is run exclusively in Batch 1 (where G12 is 5.0 lower than Batch 0!)
    X_p1 = rng.normal(size=(120, G))
    X_p1[:, 0] -= 3.0; X_p1[:, 1] -= 3.0; X_p1[:, 15] -= 2.5
    X_all = np.vstack([X_c0, X_c1, X_p1]).astype(np.float32)
    pl = np.array(["NT"] * 800 + ["G0+G1"] * 120)
    bl = np.array(["B0"] * 400 + ["B1"] * 400 + ["B1"] * 120)
    r = nomos.Nomos(device="cpu", seed=42).fit(
        X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=pl, control_label="NT", batch_key=bl, compute_fdr=False
    )
    # Spurious batch-confounded gene G12 must stay near zero while true target G15 is recovered strongly
    assert abs(r.weights[0, 15]) > 5.0 * max(abs(r.weights[0, 12]), 1e-6)
    assert abs(r.weights[0, 12]) < 0.05


def test_smooth_contractive_W_certified_bound_on_random_and_adversarial():
    """Regression: _smooth_contractive_W certifies ||W_eff||_2 < 1 on random, symmetric, and degenerate matrices."""
    from nomos._solver import _smooth_contractive_W
    torch.manual_seed(0)
    for T in (3, 50, 200):
        W = torch.randn((T, T), dtype=torch.float32) * 0.5
        W_sym = 0.5 * (W + W.T)
        off = 1.0 - torch.eye(T)
        for mat in (W, W_sym):
            W_eff = _smooth_contractive_W(mat, off)
            smax = float(torch.linalg.svdvals(W_eff).max().item())
            assert smax < 1.0, f"T={T}: ||W_eff||_2={smax:.6f} >= 1.0"
            sign, _ = torch.linalg.slogdet(torch.eye(T) - W_eff.T)
            assert float(sign.item()) > 0.0
    # Zero and degenerate matrices must produce finite gradients
    W_z = torch.zeros((5, 5), dtype=torch.float32, requires_grad=True)
    loss = _smooth_contractive_W(W_z, 1.0 - torch.eye(5)).pow(2).sum()
    loss.backward()
    assert torch.isfinite(W_z.grad).all()


def test_map_mutilated_sem_unperturbed_tf_matches_bruteforce_schur():
    """Regression: _map_mutilated_sem_update applies exact self-excluded MAP to unperturbed TF target columns."""
    from nomos._solver import _map_mutilated_sem_update
    rng = np.random.default_rng(123)
    T, G, P = 6, 10, 4
    tf_idx = np.arange(T, dtype=int)
    W_obs = rng.normal(0.0, 0.2, size=(T, G))
    np.fill_diagonal(W_obs[:, :T], 0.0)
    Xw = rng.normal(0.0, 2.0, size=(P, T))
    Yw = np.zeros((P, G))
    Yw[:, :T] = Xw  # exact self-identity for unperturbed TF targets
    Yw[:, T:] = Xw @ W_obs[:, T:] + rng.normal(0.0, 0.5, size=(P, G - T))
    # Only TF 0 and TF 1 are perturbed; TFs 2..5 are unperturbed!
    s_pos = [[0], [1], [0], [1]]
    W_out = _map_mutilated_sem_update(W_obs, list(Xw), list(Yw), tf_idx, s_pos)
    for g in range(2, T):
        keep = [k for k in range(T) if k != g]
        Xk = Xw[:, keep]
        rk = Yw[:, g] - Xk @ W_obs[keep, g]
        expected = W_obs[keep, g] + np.linalg.solve(Xk.T @ Xk + np.eye(T - 1), Xk.T @ rk)
        np.testing.assert_allclose(W_out[keep, g], expected, atol=1e-12)
        assert W_out[g, g] == 0.0


def test_batch_key_within_batch_exposure_prevents_depth_collider():
    """Regression: batch_key must estimate exposure shrinkage within-batch to prevent between-batch depth colliders."""
    from nomos._canonical import StreamingCanonicalTransform

    rng = np.random.default_rng(10)
    N, G, T, D = 2400, 180, 14, 12
    batches = np.repeat(np.arange(D), N // D)
    base_mu = np.exp(rng.normal(-1.0, 1.1, size=(1, G)))
    b_depth = np.exp(rng.normal(0.0, 0.8, size=D))
    lib_within = np.exp(rng.normal(0.0, 0.5, size=(N, 1)))
    # Non-TF genes scale with total depth; TFs share between-batch depth shifts only (null within each batch)
    lam_tf = b_depth[batches, None] * base_mu[:, :T]
    lam_ntf = b_depth[batches, None] * lib_within * base_mu[:, T:]
    Y = np.hstack([
        rng.negative_binomial(2.0, 2.0 / (2.0 + lam_tf)),
        rng.negative_binomial(2.0, 2.0 / (2.0 + lam_ntf)),
    ]).astype(np.float32)

    # Brute-force per-batch demeaned OLS reference check for exact within-batch js_b
    tr_cpu = StreamingCanonicalTransform(seed=42).fit(Y, tf_indices=np.arange(T), device=torch.device("cpu"), batch_ids=batches, n_batches=D)
    Y64 = Y.astype(np.float64)
    lp = np.maximum(Y64[:, tr_cpu.pool_mask].sum(axis=1, keepdims=True), 1.0)
    lgo = np.maximum(lp - Y64 * tr_cpu.pool_mask[None, :], 1.0)
    ell_g = np.exp(tr_cpu.rho_lib * (np.log(lgo) - tr_cpu.med_log_lgo[None, :]))
    Y_dm = Y64.copy()
    E_dm = ell_g.copy()
    for b in range(D):
        mb = batches == b
        Y_dm[mb] -= Y_dm[mb].mean(axis=0, keepdims=True)
        E_dm[mb] -= E_dm[mb].mean(axis=0, keepdims=True)
    ev = (E_dm ** 2).sum(axis=0)
    cv = (Y_dm * E_dm).sum(axis=0)
    yv = (Y_dm ** 2).sum(axis=0)
    b_ref = np.where(ev > 1e-8, np.maximum(cv / np.maximum(ev, 1e-8), 0.0), 0.0)
    rss_ref = np.maximum(yv - 2.0 * b_ref * cv + (b_ref ** 2) * ev, 1e-12)
    se_ref = np.sqrt((rss_ref / float(N - D - 1)) / np.maximum(ev, 1e-8))
    t_ref = np.where((ev > 1e-8) & (se_ref > 1e-12), b_ref / np.maximum(se_ref, 1e-12), 0.0)
    js_ref = np.clip(1.0 - 9.0 / np.maximum(t_ref ** 2, 1e-12), 0.0, 1.0)
    np.testing.assert_allclose(tr_cpu.js_b, js_ref, atol=1e-10)
    if torch.cuda.is_available():
        tr_gpu = StreamingCanonicalTransform(seed=42).fit(Y, tf_indices=np.arange(T), device=torch.device("cuda"), batch_ids=batches, n_batches=D)
        np.testing.assert_allclose(tr_gpu.js_b, tr_cpu.js_b, atol=1e-5)

    m = nomos.Nomos(device="cpu", seed=42)
    r = m.fit(Y, tf_names=list(range(T)), batch_key=batches.reshape(-1, 1), compute_fdr=True, fdr_alpha=0.05)
    tf_js_med = float(np.median(m._internal_["transform"].js_b[:T]))
    ntf_js_med = float(np.median(m._internal_["transform"].js_b[T:]))
    assert tf_js_med < 0.1, f"Between-batch depth leaked into TF exposure shrinkage: median js_b={tf_js_med:.3f}"
    assert ntf_js_med > 0.7, f"Within-batch non-TF exposure shrinkage lost: median js_b={ntf_js_med:.3f}"
    assert int(r.selected.sum()) == 0, f"Exposure collider called {int(r.selected.sum())} false null edges"
    assert r.diagnostics["R_epi"] == 0
    assert float(np.max(np.abs(r.weights[:, :T]))) < 0.05


def test_batch_key_centers_cyclic_flow_on_donor_shifts():
    """Regression: Pass 3 cyclic non-Gaussian flow must remove per-batch means when donor_key/batch_key is passed."""
    rng = np.random.default_rng(42)
    N, G, T, D = 2400, 100, 12, 6
    donors = np.repeat(np.arange(D), N // D)
    B = np.zeros((G, G))
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 7), (7, 8), (8, 9), (1, 0)]:
        B[v, u] = 0.55 if (u, v) != (1, 0) else -0.55
    for t in range(T):
        tgts = rng.choice(np.arange(T, G), size=6, replace=False)
        B[tgts, t] = rng.choice([-1.0, 1.0], size=6) * 0.65
    eps = (rng.gamma(1.3, 1.0, size=(N, G)) - 1.3) / np.sqrt(1.3)
    X_clean = (eps @ np.linalg.inv(np.eye(G) - B).T).astype(np.float32)
    d_shift = (np.exp(rng.normal(0.0, 1.1, size=(D, 2))) @ rng.normal(0.0, 2.5, size=(G, 2)).T).astype(np.float32)
    X_donor = (X_clean + d_shift[donors]).astype(np.float32)

    r_donor = nomos.Nomos(device="cpu", seed=42).fit(X_donor, tf_names=list(range(T)), donor_key=donors, compute_fdr=False)
    true_dir = [(1, 2), (2, 3), (3, 4), (4, 5), (6, 7), (7, 8), (8, 9)]
    dir_acc = float(np.mean([1.0 if abs(r_donor.weights[u, v]) > abs(r_donor.weights[v, u]) else 0.0 for u, v in true_dir]))
    assert dir_acc >= 0.85, f"Donor shifts degraded cyclic TF->TF dir_acc to {dir_acc:.3f}"
    assert r_donor.weights[0, 1] > 0.05 and r_donor.weights[1, 0] < -0.05


def test_batch_key_centers_epistasis_rollout_cloud():
    """Regression: Z_log_cloud must be batch-centered to match _fit_cv_epistasis_chunked during simulate_perturbation()."""
    rng = np.random.default_rng(7)
    N, G, T, D = 2000, 80, 10, 4
    donors = np.repeat(np.arange(D), N // D)
    genes = [f"G{i}" for i in range(G)]
    Z0 = rng.normal(size=(N, G))
    Z0[:, 10:25] += (2.5 * np.tanh(Z0[:, 0]) * np.tanh(Z0[:, 1]))[:, None]
    X_clean = Z0.astype(np.float32)
    d_eff = np.zeros((D, G), dtype=np.float32)
    d_eff[0, :T] = 5.0; d_eff[1, :T] = -5.0; d_eff[2, :T] = 3.0; d_eff[3, :T] = -3.0
    X_shift = X_clean + d_eff[donors]

    m_c = nomos.Nomos(device="cpu", seed=42)
    m_c.fit(X_clean, gene_names=genes, tf_names=genes[:T], donor_key=donors, compute_fdr=False)
    s_c = m_c.simulate_perturbation({"G0": 1.5, "G1": 1.5}, as_series=False)

    m_s = nomos.Nomos(device="cpu", seed=42)
    m_s.fit(X_shift, gene_names=genes, tf_names=genes[:T], donor_key=donors, compute_fdr=False)
    s_s = m_s.simulate_perturbation({"G0": 1.5, "G1": 1.5}, as_series=False)

    assert float(np.mean(s_s[10:25])) > 0.30, (
        f"Un-centered Z_log_cloud collapsed epistasis shift: {np.mean(s_s[10:25]):.4f} vs {np.mean(s_c[10:25]):.4f}"
    )
    assert float(np.corrcoef(s_c, s_s)[0, 1]) > 0.80, (
        f"Epistasis rollout correlation degraded under donor shifts: {float(np.corrcoef(s_c, s_s)[0, 1]):.4f}"
    )

    # Exact batch-centering identity on raw integer counts (kappa == 1.0)
    Y_cnt = rng.poisson(np.exp(np.clip(0.5 * Z0[:400] + 1.0 * (donors[:400, None] == 0), -3, 3))).astype(np.float32)
    m_cnt = nomos.Nomos(device="cpu", seed=42)
    m_cnt.fit(Y_cnt, gene_names=genes, tf_names=genes[:T], donor_key=donors[:400], compute_fdr=False)
    # Since N=400 <= 512, Z_log_cloud holds all 400 cells and each donor's column mean is identically 0
    for d in range(D):
        md = donors[:400] == d
        if np.any(md):
            assert float(np.max(np.abs(m_cnt._internal_["Z_log_cloud"][md].mean(axis=0)))) < 1e-5


def test_single_batch_key_preserves_mirror_ebh():
    """Regression: a 1-batch batch_key falls back to cell split-half Mirror e-BH instead of returning qvalues=None."""
    rng = np.random.default_rng(19)
    X = rng.normal(size=(400, 40)).astype(np.float32)
    r_b1 = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(6)), batch_key=np.zeros(400, dtype=int), compute_fdr=True)
    assert r_b1.qvalues is not None and r_b1.selected is not None
    assert int(r_b1.selected.sum()) == 0
    # Explicit 1-group split_key still warns and returns qvalues=None
    with pytest.warns(UserWarning, match="Split-half Mirror e-BH"):
        r_s1 = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(6)), split_key=np.zeros(400, dtype=int), compute_fdr=True)
    assert r_s1.qvalues is None and r_s1.selected is None


def test_perturbation_fusion_small_guide_no_cliff_and_null_safe():
    """Verify perturbation_key fusion operates smoothly down to n_p=2 (no n_p<5 cliff) without small-sample null inflation."""
    rng = np.random.default_rng(123)
    N_ctrl, G, T = 600, 40, 6
    genes = [f"G{i}" for i in range(G)]
    Xc = rng.normal(size=(N_ctrl, G)).astype(np.float32)
    r_ctrl = nomos.Nomos(device="cpu", seed=42).fit(Xc, gene_names=genes, tf_names=genes[:T], compute_fdr=False)

    # Strong knockdown recovers target smoothly at n_p = 2, 3, 4 (previously dropped to 0 for n_p < 5)
    for n_p in (2, 3, 4):
        Xp = rng.normal(0.0, 0.3, size=(n_p, G)).astype(np.float32)
        Xp[:, 0] -= 4.0
        Xp[:, 15] -= 3.5
        rp = nomos.Nomos(device="cpu", seed=42).fit(
            np.vstack([Xc, Xp]),
            gene_names=genes,
            tf_names=genes[:T],
            perturbation_key=np.array(["NT"] * N_ctrl + ["G0"] * n_p),
            control_label="NT",
            compute_fdr=False,
        )
        assert rp.weights[0, 15] > 0.35, f"Small-guide strong KD dropped at n_p={n_p}: {rp.weights[0, 15]:.4f}"

    # Batch-stratified n_p = 4 (2 cells in each of 2 batches) also fuses cleanly
    bl = np.array(["B0"] * (N_ctrl // 2) + ["B1"] * (N_ctrl // 2) + ["B0", "B0", "B1", "B1"])
    Xp4 = rng.normal(0.0, 0.3, size=(4, G)).astype(np.float32)
    Xp4[:, 0] -= 4.0
    Xp4[:, 15] -= 3.5
    rp_b = nomos.Nomos(device="cpu", seed=42).fit(
        np.vstack([Xc, Xp4]),
        gene_names=genes,
        tf_names=genes[:T],
        perturbation_key=np.array(["NT"] * N_ctrl + ["G0"] * 4),
        control_label="NT",
        batch_key=bl,
        compute_fdr=False,
    )
    assert rp_b.weights[0, 15] > 0.35, f"Batch-stratified n_p=4 strong KD dropped: {rp_b.weights[0, 15]:.4f}"

    # Conservative control-variance floor prevents small-sample t-inflation on noisy null guides
    fired = 0
    for sd in range(30):
        rg = np.random.default_rng(900 + sd)
        Xp_null = rg.normal(size=(2, G)).astype(np.float32)
        rn = nomos.Nomos(device="cpu", seed=42).fit(
            np.vstack([Xc, Xp_null]),
            gene_names=genes,
            tf_names=genes[:T],
            perturbation_key=np.array(["NT"] * N_ctrl + ["G0"] * 2),
            control_label="NT",
            compute_fdr=False,
        )
        if float(np.max(np.abs(rn.weights - r_ctrl.weights))) > 1e-6:
            fired += 1
    assert fired <= 1, f"Small-sample null guide inflated false injections at n_p=2: {fired}/30"


def test_v213_batch_key_containing_none():
    """v2.1.3: object batch_key containing None does not raise TypeError."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 40)).astype(np.float32)
    b_none = np.array(["A"] * 90 + ["B"] * 90 + [None] * 20, dtype=object)
    res = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(8)), batch_key=b_none, compute_fdr=True)
    assert np.isfinite(res.weights).all()
    assert int(res.selected.sum()) == 0


def test_v213_tiny_control_batch_no_false_fusion():
    """v2.1.3: tiny 3-cell control batch gives 0/20 false fusions on Gaussian & Poisson while preserving unequal-variance batch power."""
    for dist in ("gauss", "poisson"):
        fused = 0
        for g_sd in range(20):
            rng = np.random.default_rng(700 + g_sd + (1000 if dist == "poisson" else 0))
            N_c, N_p, G = 403, 2, 30
            X = rng.normal(0.0, 1.0, size=(N_c + N_p, G)).astype(np.float32) if dist == "gauss" else rng.poisson(2.0, size=(N_c + N_p, G)).astype(np.float32)
            b_lbl = np.array(["b0"] * 200 + ["b1"] * 200 + ["b_tiny"] * 3 + ["b_tiny"] * N_p)
            p_lbl = np.array(["ctrl"] * N_c + ["G0"] * N_p)
            gnames = [f"G{i}" for i in range(G)]
            r0 = nomos.Nomos(device="cpu", seed=42).fit(
                X[:N_c], gene_names=gnames, tf_names=gnames[:5], batch_key=b_lbl[:N_c], compute_fdr=False
            )
            r1 = nomos.Nomos(device="cpu", seed=42).fit(
                X, gene_names=gnames, tf_names=gnames[:5], batch_key=b_lbl,
                perturbation_key=p_lbl, control_label="ctrl", compute_fdr=False,
            )
            if float(np.max(np.abs(r1.weights[0] - r0.weights[0]))) > 1e-3:
                fused += 1
        max_ok = 0 if dist == "gauss" else 1
        assert fused <= max_ok, f"Expected <= {max_ok} false fusions on tiny 3-cell batch ({dist}), got {fused}/20"

    # Unequal-variance large batches (sd=1 vs sd=3): conjugate EB + Welch-t preserves true-effect fusion power!
    rng_u = np.random.default_rng(123)
    Xu = np.vstack([rng_u.normal(0.0, 1.0, size=(200, 30)), rng_u.normal(0.0, 3.0, size=(200, 30)), rng_u.normal(0.0, 1.0, size=(20, 30))]).astype(np.float32)
    Xu[400:, 0] += 1.5; Xu[400:, 5:9] += 1.2
    bu = np.array(["b_lo"] * 200 + ["b_hi"] * 200 + ["b_lo"] * 20)
    pu = np.array(["ctrl"] * 400 + ["G0"] * 20)
    gn = [f"G{i}" for i in range(30)]
    ru = nomos.Nomos(device="cpu", seed=42).fit(Xu, gene_names=gn, tf_names=gn[:5], batch_key=bu, perturbation_key=pu, control_label="ctrl", compute_fdr=False)
    assert float(np.min(ru.weights[0, 5:9])) > 0.40


def test_v213_tiny_dof_strata_weights_bounded():
    """v2.1.3: batch strata with N - D <= 2 stay bounded across 10 seeds both unmasked and with prior_mask."""
    from nomos._solver import fit_nomos_core

    pm = np.ones((5, 30), dtype=bool)
    pm[4, 5:] = False
    for sd in range(10):
        rng = np.random.default_rng(sd)
        for n_extra in (1, 2):
            X = rng.normal(size=(40, 30)).astype(np.float32)
            D = 40 - n_extra
            b = np.array([f"b{i}" for i in range(D)] + ["b0"] * n_extra)
            for use_pm in (None, pm):
                out = fit_nomos_core(X, np.arange(5), batch_labels=b, prior_mask=use_pm, compute_fdr=False, device="cpu", seed=42)
                assert np.isfinite(out["W"]).all() and float(np.max(np.abs(out["W"]))) < 1.0
                assert np.isfinite(out["W_pert"]).all() and float(np.max(np.abs(out["W_pert"]))) < 3.0


def test_v213_empty_zero_column_input_and_meniscus_empty_latent():
    """v2.1.3: (N, 0) input matrix returns empty zero-edge GRNResult with UserWarning; obsm['X_meniscus']=(N,0) passes cleanly."""
    import anndata as ad

    for data_obj in (np.zeros((100, 0), dtype=np.float32), ad.AnnData(X=np.zeros((100, 0), dtype=np.float32))):
        for tfs in (None, []):
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                res = nomos.Nomos(device="cpu", seed=42).fit(data_obj, tf_names=tfs, compute_fdr=True)
            assert res.weights.shape == (0, 0)
            assert res.selected is not None and res.selected.shape == (0, 0)
            assert res.qvalues is not None and res.qvalues.shape == (0, 0)
            assert any("0 columns" in str(w.message) for w in ws)
            assert res.diagnostics.get("empty_input") is True

    rng = np.random.default_rng(11)
    ad_m = ad.AnnData(
        X=rng.normal(size=(120, 20)).astype(np.float32),
        obsm={"X_meniscus": np.zeros((120, 0), dtype=np.float32)},
    )
    rm = nomos.Nomos(device="cpu", seed=42).fit(ad_m, tf_names=[0, 1, 2], compute_fdr=True)
    assert rm.weights.shape == (3, 20)
    assert int(rm.selected.sum()) == 0


def test_perturbation_key_with_missing_values():
    """Missing values (None, Categorical NaN, nullable string pd.NA, float64 NaN) warn and match clean fits."""
    from nomos._solver import _sanitize_group_labels

    rng = np.random.default_rng(101)
    N_ctrl, N_pert, N_na, G = 80, 40, 20, 12
    X = rng.normal(size=(N_ctrl + N_pert + N_na, G)).astype(np.float32)
    X[N_ctrl : N_ctrl + N_pert, 0] -= 3.5; X[N_ctrl : N_ctrl + N_pert, 5] -= 3.0
    genes, obs_idx = [f"G{i}" for i in range(G)], [f"c{i}" for i in range(N_ctrl + N_pert + N_na)]
    clean_obj = np.array(["NT"] * N_ctrl + ["G0"] * N_pert, dtype=object)
    assert _sanitize_group_labels(clean_obj) is clean_obj
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ref = nomos.Nomos(device="cpu", seed=42).fit(X[: N_ctrl + N_pert], gene_names=genes, tf_names=genes[:3], perturbation_key=clean_obj, control_label="NT", compute_fdr=False)
    assert not [w for w in rec if "perturbation_key" in str(w.message)]
    for col in (
        np.array(["NT"] * N_ctrl + ["G0"] * N_pert + [None] * N_na, dtype=object),
        pd.Categorical(["NT"] * N_ctrl + ["G0"] * N_pert + [np.nan] * N_na),
        pd.Series(["NT"] * N_ctrl + ["G0"] * N_pert + [pd.NA] * N_na, index=obs_idx, dtype="string"),
    ):
        adata = ad.AnnData(X=X.copy(), obs=pd.DataFrame({"pert": col}, index=obs_idx), var=pd.DataFrame(index=genes))
        with pytest.warns(UserWarning, match=f"Skipping {N_na} cells"):
            res = nomos.Nomos(device="cpu", seed=42).fit(adata, tf_names=genes[:3], perturbation_key="pert", control_label="NT", compute_fdr=False)
        np.testing.assert_allclose(res.weights, ref.weights, atol=1e-5)

    f_genes, i_genes = ["1.0"] + genes[1:], ["1"] + genes[1:]
    ref_f = nomos.Nomos(device="cpu", seed=42).fit(X[: N_ctrl + N_pert], gene_names=f_genes, tf_names=f_genes[:3], perturbation_key=np.array([0.0] * N_ctrl + [1.0] * N_pert), control_label=0, compute_fdr=False)
    for col in (np.array([0.0] * N_ctrl + [1.0] * N_pert + [np.nan] * N_na), np.array([0.0] * N_ctrl + [1.0] * N_pert + [None] * N_na, dtype=object)):
        with pytest.warns(UserWarning, match=f"Skipping {N_na} cells"):
            res_f = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=f_genes, tf_names=f_genes[:3], perturbation_key=col, control_label=0, compute_fdr=False)
        np.testing.assert_allclose(res_f.weights, ref_f.weights, atol=1e-5)
    ref_i = nomos.Nomos(device="cpu", seed=42).fit(X[: N_ctrl + N_pert], gene_names=i_genes, tf_names=i_genes[:3], perturbation_key=np.array([0] * N_ctrl + [1] * N_pert), control_label=0.0, compute_fdr=False)
    with pytest.warns(UserWarning, match=f"Skipping {N_na} cells"):
        res_i = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=i_genes, tf_names=i_genes[:3], perturbation_key=np.array([0] * N_ctrl + [1] * N_pert + [None] * N_na, dtype=object), control_label=0.0, compute_fdr=False)
    np.testing.assert_allclose(res_i.weights, ref_i.weights, atol=1e-5)
    for bad_ctrl in (np.nan, pd.NA):
        with pytest.raises(ValueError, match="missing"):
            nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:3], perturbation_key=np.array(["NT"] * N_ctrl + ["G0"] * N_pert + [None] * N_na, dtype=object), control_label=bad_ctrl, compute_fdr=False)


def test_float_nan_and_pd_na_split_batch_keys_preserve_missing_stratum():
    """float64 NaN and nullable pd.NA split_key/batch_key match an explicit string missing stratum."""
    rng = np.random.default_rng(102)
    genes = [f"G{i}" for i in range(25)]
    X = rng.normal(size=(180, 25)).astype(np.float32)
    for j in range(21):
        X[:, 4 + j] += 2.0 * X[:, j % 4]
    sp_ref = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:4], split_key=np.array(["__nomos_missing__"] * 100 + ["1.0"] * 80), compute_fdr=True)
    assert sp_ref.qvalues is not None and sp_ref.selected is not None and int(sp_ref.selected.sum()) >= 10
    for sp_col in (np.array([np.nan] * 100 + [1.0] * 80, dtype=np.float64), pd.Series([pd.NA] * 100 + ["1.0"] * 80, dtype="string")):
        res_sp = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:4], split_key=sp_col, compute_fdr=True)
        np.testing.assert_allclose(res_sp.weights, sp_ref.weights, atol=1e-5)
        np.testing.assert_allclose(res_sp.qvalues, sp_ref.qvalues, atol=1e-5)
        np.testing.assert_array_equal(res_sp.selected, sp_ref.selected)

    X_bp = rng.normal(size=(160, 12)).astype(np.float32)
    X_bp[40:80, 0] -= 3.5; X_bp[40:80, 5] -= 3.0
    pert = np.array(["NT"] * 40 + ["G0"] * 40 + ["NT"] * 40 + ["G0"] * 40)
    r_str = nomos.Nomos(device="cpu", seed=42).fit(X_bp, gene_names=genes[:12], tf_names=genes[:3], batch_key=np.array(["missing"] * 80 + ["1.0"] * 80), perturbation_key=pert, control_label="NT", compute_fdr=False)
    for bk_col in (np.array([np.nan] * 80 + [1.0] * 80, dtype=np.float64), pd.Series([pd.NA] * 80 + ["1.0"] * 80, dtype="string")):
        r_na = nomos.Nomos(device="cpu", seed=42).fit(X_bp, gene_names=genes[:12], tf_names=genes[:3], batch_key=bk_col, perturbation_key=pert, control_label="NT", compute_fdr=False)
        assert r_na.weights[0, 5] > 0.35
        np.testing.assert_allclose(r_na.weights, r_str.weights, atol=1e-5)


def test_pseudotime_object_and_nullable_pd_na():
    """Pseudotime columns containing pd.NA or None coerce missing entries to NaN without raising TypeError."""
    rng = np.random.default_rng(103)
    N, G = 120, 10
    genes, obs_idx = [f"G{i}" for i in range(G)], [f"c{i}" for i in range(N)]
    X = rng.normal(size=(N, G)).astype(np.float32)
    pt_vals = np.linspace(0.0, 1.0, N)
    pt_ref = pt_vals.copy(); pt_ref[-5:] = np.nan
    ref = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:3], pseudotime=pt_ref, compute_fdr=False)
    for col in (
        pd.Series(list(pt_vals[:-5]) + [pd.NA] * 5, index=obs_idx, dtype=object),
        pd.Series(list(pt_vals[:-5]) + [pd.NA] * 5, index=obs_idx, dtype="Float64"),
        np.array(list(pt_vals[:-5]) + [None] * 5, dtype=object),
    ):
        adata = ad.AnnData(X=X.copy(), obs=pd.DataFrame({"pt": col}, index=obs_idx), var=pd.DataFrame(index=genes))
        res = nomos.Nomos(device="cpu", seed=42).fit(adata, tf_names=genes[:3], pseudotime="pt", compute_fdr=False)
        np.testing.assert_allclose(res.weights, ref.weights, atol=1e-5)
    res_raw = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:3], pseudotime=np.array(list(pt_vals[:-5]) + [pd.NA] * 5, dtype=object), compute_fdr=False)
    np.testing.assert_allclose(res_raw.weights, ref.weights, atol=1e-5)


def test_canonical_row_fingerprints_and_order():
    """Single-pass fingerprints and canonical order are invariant to shuffles, storage, duplicates, and batch_ids."""
    from nomos._canonical import _gene_name_keys, canonical_row_fingerprints, canonical_row_order

    rng = np.random.default_rng(7)
    X = rng.poisson(1.5, size=(120, 35)).astype(np.float32)
    # Leading, middle, and trailing empty rows plus exact duplicate rows
    X = np.vstack([
        np.zeros((2, 35), dtype=np.float32),
        X[:50],
        np.zeros((3, 35), dtype=np.float32),
        X[50:],
        X[:15],
        np.zeros((2, 35), dtype=np.float32),
    ])
    N, G = X.shape
    rperm, cperm = rng.permutation(N), rng.permutation(G)
    genes = [f"gene_{j}" for j in range(G)]
    ck = _gene_name_keys(genes, G)
    ck_p = _gene_name_keys([genes[j] for j in cperm], G)

    fp1_d, fp2_d = canonical_row_fingerprints(X, chunk_size=37)
    fp1_s, fp2_s = canonical_row_fingerprints(sp.csr_matrix(X), chunk_size=53)
    fp1_c, fp2_c = canonical_row_fingerprints(sp.csc_matrix(X), chunk_size=29)
    fp1_coo, fp2_coo = canonical_row_fingerprints(sp.coo_matrix(X), chunk_size=41)
    X_neg0 = X.astype(np.float64)
    X_neg0[X_neg0 == 0.0] = -0.0
    fp1_n0, fp2_n0 = canonical_row_fingerprints(X_neg0, chunk_size=41)
    for a1, a2 in ((fp1_s, fp2_s), (fp1_c, fp2_c), (fp1_coo, fp2_coo), (fp1_n0, fp2_n0)):
        np.testing.assert_array_equal(fp1_d, a1)
        np.testing.assert_array_equal(fp2_d, a2)

    # Explicit zeros and non-canonical CSR with duplicate (row, col) indices (without mutating caller)
    X_ez = sp.csr_matrix(X)
    X_ez.data[:4] = 0.0
    fp1_ez, fp2_ez = canonical_row_fingerprints(X_ez, chunk_size=31)
    fp1_ez_d, fp2_ez_d = canonical_row_fingerprints(X_ez.toarray(), chunk_size=31)
    np.testing.assert_array_equal(fp1_ez, fp1_ez_d)
    np.testing.assert_array_equal(fp2_ez, fp2_ez_d)

    coo_base = sp.coo_matrix(X)
    dup_rows = np.concatenate([coo_base.row, np.array([3, 3, 5, 5], dtype=coo_base.row.dtype)])
    dup_cols = np.concatenate([coo_base.col, np.array([2, 2, 4, 4], dtype=coo_base.col.dtype)])
    dup_data = np.concatenate([coo_base.data, np.array([2.0, -2.0, 1.5, 2.5], dtype=coo_base.data.dtype)])
    X_noncanon = sp.csr_matrix((dup_data, (dup_rows, dup_cols)), shape=(N, G))
    X_noncanon._has_canonical_format = False
    nnz_before = X_noncanon.nnz
    fp1_nc, fp2_nc = canonical_row_fingerprints(X_noncanon, chunk_size=43, col_keys=ck)
    assert X_noncanon.nnz == nnz_before
    fp1_nc_d, fp2_nc_d = canonical_row_fingerprints(X_noncanon.toarray(), chunk_size=43, col_keys=ck)
    np.testing.assert_array_equal(fp1_nc, fp1_nc_d)
    np.testing.assert_array_equal(fp2_nc, fp2_nc_d)

    # Column-shuffle invariance (both without col_keys and with gene_names-derived col_keys)
    fp1_cp, fp2_cp = canonical_row_fingerprints(X[:, cperm], chunk_size=47)
    np.testing.assert_array_equal(fp1_d, fp1_cp)
    np.testing.assert_array_equal(fp2_d, fp2_cp)
    fp1_ck, fp2_ck = canonical_row_fingerprints(X, chunk_size=37, col_keys=ck)
    fp1_ck_s, fp2_ck_s = canonical_row_fingerprints(sp.csr_matrix(X[:, cperm]), chunk_size=47, col_keys=ck_p)
    np.testing.assert_array_equal(fp1_ck, fp1_ck_s)
    np.testing.assert_array_equal(fp2_ck, fp2_ck_s)

    # Row-shuffle invariance and canonical batch_ids mixing
    batch_ids = np.arange(N, dtype=np.int64) % 3
    fp1_b, fp2_b = canonical_row_fingerprints(X, chunk_size=37, col_keys=ck, batch_ids=batch_ids)
    fp1_bp, fp2_bp = canonical_row_fingerprints(X[rperm], chunk_size=43, col_keys=ck, batch_ids=batch_ids[rperm])
    np.testing.assert_array_equal(fp1_b[rperm], fp1_bp)
    np.testing.assert_array_equal(fp2_b[rperm], fp2_bp)
    # Two all-zero rows in different batches get distinct fingerprints
    assert (fp1_b[0], fp2_b[0]) != (fp1_b[1], fp2_b[1])

    h1_0 = canonical_row_order(fp1_b, fp2_b, 3)[: N // 2]
    h1_p = canonical_row_order(fp1_bp, fp2_bp, 3)[: N // 2]
    np.testing.assert_array_equal(np.sort(fp1_b[h1_0]), np.sort(fp1_bp[h1_p]))
    np.testing.assert_array_equal(np.sort(fp2_b[h1_0]), np.sort(fp2_bp[h1_p]))


def test_row_order_invariance_mirror_fdr(tmp_path):
    """Row permutations preserve Mirror e-BH FDR calls across seeds, counts, continuous, duplicates, and backed h5ad."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=1400, n_genes=180, n_tfs=18, seed=11)
    N, G = Y.shape

    for sd in (0, 1, 3):
        perm = np.random.default_rng(100 + sd).permutation(N)
        r0 = nomos.fit(sp.csr_matrix(Y), tf_names=tfs, gene_names=genes, device="cpu", seed=sd, compute_fdr=True)
        rp = nomos.fit(sp.csr_matrix(Y[perm]), tf_names=tfs, gene_names=genes, device="cpu", seed=sd, compute_fdr=True)
        assert int(r0.selected.sum()) >= 15
        np.testing.assert_array_equal(r0.selected, rp.selected)
        np.testing.assert_allclose(r0.weights, rp.weights, atol=1e-5)

    for X_case in (np.log1p(Y * 4.0).astype(np.float32), np.vstack([Y, Y[:100], np.zeros((10, G), dtype=np.float32)])):
        perm = np.random.default_rng(202).permutation(X_case.shape[0])
        r0 = nomos.fit(X_case, tf_names=tfs, gene_names=genes, device="cpu", seed=5, compute_fdr=True)
        rp = nomos.fit(X_case[perm], tf_names=tfs, gene_names=genes, device="cpu", seed=5, compute_fdr=True)
        assert int(r0.selected.sum()) >= 15
        np.testing.assert_array_equal(r0.selected, rp.selected)
        np.testing.assert_allclose(r0.weights, rp.weights, atol=1e-5)

    p0, p1 = tmp_path / "orig.h5ad", tmp_path / "shuf.h5ad"
    perm_b = np.random.default_rng(303).permutation(N)
    ad.AnnData(X=sp.csr_matrix(Y), var=pd.DataFrame(index=genes)).write_h5ad(p0)
    ad.AnnData(X=sp.csr_matrix(Y[perm_b]), var=pd.DataFrame(index=genes)).write_h5ad(p1)
    a0, a1 = ad.read_h5ad(p0, backed="r"), ad.read_h5ad(p1, backed="r")
    try:
        rb0 = nomos.fit(a0, tf_names=tfs, device="cpu", seed=0, compute_fdr=True)
        rb1 = nomos.fit(a1, tf_names=tfs, device="cpu", seed=0, compute_fdr=True)
        np.testing.assert_array_equal(rb0.selected, rb1.selected)
        np.testing.assert_allclose(rb0.weights, rb1.weights, atol=1e-5)
    finally:
        a0.file.close()
        a1.file.close()

    cperm = np.random.default_rng(404).permutation(G)
    inv_c = np.argsort(cperm)
    rc0 = nomos.fit(Y, tf_names=tfs, gene_names=genes, device="cpu", seed=0, compute_fdr=True)
    rc1 = nomos.fit(Y[:, cperm], tf_names=tfs, gene_names=[genes[i] for i in cperm], device="cpu", seed=0, compute_fdr=True)
    np.testing.assert_array_equal(rc0.selected, rc1.selected[:, inv_c])
    np.testing.assert_allclose(rc0.weights, rc1.weights[:, inv_c], atol=0.0)


def test_point_estimate_W_deterministic_across_seeds():
    """Point-estimate W, cyclic flow, and copula/cloud subsamples stay invariant across seeds."""
    from nomos._canonical import StreamingCanonicalTransform

    rng = np.random.default_rng(77)
    N, G, T = 700, 30, 5
    # Strongly non-Gaussian cyclic TF feedback loop so cyclic flow (lam_cyc > 0) and cloud subsample (N > 512) both engage
    E = rng.laplace(scale=1.0, size=(N, T))
    W_cyc_true = np.zeros((T, T), dtype=np.float64)
    W_cyc_true[0, 1] = 0.55
    W_cyc_true[1, 2] = 0.55
    W_cyc_true[2, 0] = -0.45
    W_cyc_true[3, 4] = 0.50
    Z_tf = E @ np.linalg.inv(np.eye(T) - W_cyc_true)
    X = np.zeros((N, G), dtype=np.float32)
    X[:, :T] = Z_tf.astype(np.float32)
    B_tg = rng.normal(0.0, 0.4, size=(T, G - T))
    X[:, T:] = (Z_tf @ B_tg + rng.normal(0.0, 0.7, size=(N, G - T))).astype(np.float32)
    genes = [f"G{i}" for i in range(G)]
    tfs = genes[:T]

    r0 = nomos.fit(X, tf_names=tfs, gene_names=genes, device="cpu", seed=0, compute_fdr=False)
    r42 = nomos.fit(X, tf_names=tfs, gene_names=genes, device="cpu", seed=42, compute_fdr=False)
    assert r0.diagnostics["lam_cyc"] > 0.0
    assert r0.diagnostics["lam_cyc"] == pytest.approx(r42.diagnostics["lam_cyc"], abs=1e-6)
    assert float(np.max(np.abs(r0.weights - r42.weights))) <= 1e-6

    # Copula knot subsampling (N > 8192) also uses a fixed salt independent of seed
    X_big = rng.normal(size=(8300, 12)).astype(np.float32)
    t0 = StreamingCanonicalTransform(seed=0).fit(X_big)
    t42 = StreamingCanonicalTransform(seed=42).fit(X_big)
    np.testing.assert_array_equal(t0.copula_mapper.q_x, t42.copula_mapper.q_x)


def test_lazy_fingerprints_and_zero_pinned_arrays(monkeypatch):
    """Fingerprints run lazily at most once per fit, skip when unnecessary, and never pin arrays on transform."""
    import nomos._canonical as _canon
    import nomos._solver as _solver

    calls = []
    orig_fp = _canon.canonical_row_fingerprints

    def _spy_fp(*args, **kwargs):
        calls.append(1)
        return orig_fp(*args, **kwargs)

    monkeypatch.setattr(_canon, "canonical_row_fingerprints", _spy_fp)
    monkeypatch.setattr(_solver, "canonical_row_fingerprints", _spy_fp)

    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=200, n_genes=30, n_tfs=5, seed=19)

    # 1. compute_fdr=False, N <= 512, balanced grouped split_key -> 0 fingerprint calls
    grp = np.array(["A"] * 100 + ["B"] * 100)
    m_grp = nomos.Nomos(device="cpu", seed=0)
    m_grp.fit(Y, tf_names=tfs, gene_names=genes, split_key=grp, compute_fdr=False)
    assert len(calls) == 0

    # 2. compute_fdr=False, N <= 512, ungrouped with single TF (no cyclic/epistasis CV) -> 0 calls
    calls.clear()
    m_1tf = nomos.Nomos(device="cpu", seed=0)
    m_1tf.fit(Y, tf_names=tfs[:1], gene_names=genes, compute_fdr=False)
    assert len(calls) == 0

    # 3. compute_fdr=True, N <= 512, ungrouped -> exactly 1 cached call across Mirror/cyclic/epistasis
    calls.clear()
    m_fdr = nomos.Nomos(device="cpu", seed=0)
    m_fdr.fit(Y, tf_names=tfs, gene_names=genes, compute_fdr=True)
    assert len(calls) == 1

    # 4. StreamingCanonicalTransform never pins fingerprint arrays (small or large N)
    tr_fit = m_fdr._internal_["transform"]
    assert not hasattr(tr_fit, "_row_fp1") and not hasattr(tr_fit, "_row_fp2")
    assert not any(
        isinstance(v, np.ndarray) and v.dtype == np.uint64 and v.size == Y.shape[0]
        for v in vars(tr_fit).values()
    )

    calls.clear()
    tr_small = _canon.StreamingCanonicalTransform(seed=0).fit(Y)
    assert len(calls) == 0
    assert not hasattr(tr_small, "_row_fp1") and not hasattr(tr_small, "_row_fp2")

    calls.clear()
    X_big = np.random.default_rng(5).normal(size=(8300, 10)).astype(np.float32)
    tr_big = _canon.StreamingCanonicalTransform(seed=0).fit(X_big)
    assert len(calls) == 1
    assert not hasattr(tr_big, "_row_fp1") and not hasattr(tr_big, "_row_fp2")
    assert not any(
        isinstance(v, np.ndarray) and v.dtype == np.uint64 and v.size == X_big.shape[0]
        for v in vars(tr_big).values()
    )


def test_small_group_cv_fallback_row_invariance():
    """Single-group and <10-cell cv_group_mask fallbacks in cyclic & epistasis are row-order invariant."""
    from nomos._canonical import StreamingCanonicalTransform
    from nomos._solver import _cyclic_nongaussian_core, _fit_cv_epistasis_chunked

    rng = np.random.default_rng(91)
    N, T, G = 600, 5, 30
    E = rng.laplace(scale=1.0, size=(N, T))
    W_true = np.zeros((T, T), dtype=np.float64)
    W_true[0, 1] = 0.55
    W_true[1, 2] = 0.55
    W_true[2, 0] = -0.45
    W_true[3, 4] = 0.50
    Z_tf = (E @ np.linalg.inv(np.eye(T) - W_true)).astype(np.float32)
    active_tf = np.ones(T, dtype=bool)
    dev = torch.device("cpu")
    perm = rng.permutation(N)

    for bad_mask in (np.zeros(N, dtype=bool), np.arange(N) < 5):
        W0, lam0 = _cyclic_nongaussian_core(Z_tf, active_tf, dev, seed=0, split_mask=bad_mask)
        Wp, lamp = _cyclic_nongaussian_core(Z_tf[perm], active_tf, dev, seed=0, split_mask=bad_mask[perm])
        W42, lam42 = _cyclic_nongaussian_core(Z_tf, active_tf, dev, seed=42, split_mask=bad_mask)
        assert lam0 > 0.0
        assert lam0 == pytest.approx(lamp, abs=1e-5)
        assert lam0 == pytest.approx(lam42, abs=1e-6)
        np.testing.assert_allclose(W0, Wp, atol=1e-5)
        np.testing.assert_allclose(W0, W42, atol=1e-6)

    # Epistasis direct fallback under single-group and <10-cell split masks
    X_epi = np.zeros((N, G), dtype=np.float32)
    X_epi[:, :T] = Z_tf
    inter1 = np.tanh(Z_tf[:, 0]) * np.tanh(Z_tf[:, 1])
    inter2 = np.tanh(Z_tf[:, 2]) * np.tanh(Z_tf[:, 3])
    X_epi[:, T:] = (
        Z_tf @ rng.normal(0.0, 0.3, size=(T, G - T))
        + rng.normal(0.0, 0.6, size=(N, G - T))
    ).astype(np.float32)
    X_epi[:, T : T + 10] += (inter1[:, None] * 0.9 + inter2[:, None] * -0.8).astype(np.float32)
    tf_idx = np.arange(T, dtype=int)
    tr0 = StreamingCanonicalTransform(seed=0).fit(X_epi, tf_indices=tf_idx, device=dev)
    trp = StreamingCanonicalTransform(seed=0).fit(X_epi[perm], tf_indices=tf_idx, device=dev)

    for bad_mask in (np.zeros(N, dtype=bool), np.arange(N) < 5):
        e0 = _fit_cv_epistasis_chunked(X_epi, tr0, tf_idx, tr0.active_mask, dev, seed=7, cv_split_mask=bad_mask)
        ep = _fit_cv_epistasis_chunked(X_epi[perm], trp, tf_idx, trp.active_mask, dev, seed=7, cv_split_mask=bad_mask[perm])
        assert e0["gamma_epi"] > 0.1
        assert e0["gamma_epi"] == pytest.approx(ep["gamma_epi"], abs=1e-5)
        assert e0["r2_val"] == pytest.approx(ep["r2_val"], abs=1e-5)

    # End-to-end nomos.fit with single-group and <10-cell split_key
    genes = [f"G{i}" for i in range(G)]
    tfs = genes[:T]
    for sk in (np.array(["only_group"] * N), np.array(["tiny"] * 5 + ["rest"] * (N - 5))):
        r0 = nomos.fit(X_epi, tf_names=tfs, gene_names=genes, split_key=sk, device="cpu", seed=7, compute_fdr=False)
        rp = nomos.fit(X_epi[perm], tf_names=tfs, gene_names=genes, split_key=sk[perm], device="cpu", seed=7, compute_fdr=False)
        assert r0.diagnostics["lam_cyc"] > 0.0
        assert r0.diagnostics["gamma_epi"] > 0.1
        np.testing.assert_allclose(r0.weights, rp.weights, atol=1e-5)
        assert r0.diagnostics["lam_cyc"] == pytest.approx(rp.diagnostics["lam_cyc"], abs=1e-5)
        assert r0.diagnostics["gamma_epi"] == pytest.approx(rp.diagnostics["gamma_epi"], abs=1e-5)



def test_batch_key_lava_scale_and_state_parity_across_2048_2049():
    """Dense (G=2048) and matrix-free (G=2049) batch_key fits share exact standardization and Lava DOF."""
    from nomos._solver import _lava_from_gram, fit_nomos_core

    rng = np.random.default_rng(42)
    N, D, T = 200, 50, 8
    u = rng.standard_normal((N, 2)).astype(np.float32)
    v = rng.standard_normal((2, 2048)).astype(np.float32) * 0.6
    X_small = rng.standard_normal((N, 2048)).astype(np.float32) + u @ v
    # Plant 32 strong TF -> non-TF edges so Mirror e-BH selection reaches q <= 0.05
    n_planted = 32
    for k in range(n_planted):
        X_small[:, T + k] += 2.2 * X_small[:, k % T]
    X_big = np.concatenate([X_small, np.zeros((N, 1), dtype=np.float32)], axis=1)
    batches = np.arange(N) % D
    rng.shuffle(batches)
    groups = (np.arange(N) % 3).astype(str)
    tf_idx = np.arange(T, dtype=np.int64)

    r1 = fit_nomos_core(X_small, tf_idx, batch_labels=batches, group_labels=groups, compute_fdr=True, device="cpu", seed=42)
    r2 = fit_nomos_core(X_big, tf_idx, batch_labels=batches, group_labels=groups, compute_fdr=True, device="cpu", seed=42)

    assert r1["K_conf"] == 2 and r2["K_conf"] == 2
    np.testing.assert_allclose(r1["W"], r2["W"][:, :2048], atol=1e-4)
    np.testing.assert_allclose(r1["W_pert"], r2["W_pert"][:, :2048], atol=1e-4)
    np.testing.assert_allclose(r1["fdr"]["mirror"], r2["fdr"]["mirror"][:, :2048], atol=1e-4)
    sel1 = r1["fdr"]["selected"]
    sel2 = r2["fdr"]["selected"][:, :2048]
    assert int(sel1.sum()) >= 20
    assert sum(bool(sel1[k % T, T + k]) for k in range(n_planted)) >= 20
    assert np.array_equal(sel1, sel2)
    for w1_loc, w2_loc in zip(r1["W_local"], r2["W_local"]):
        np.testing.assert_allclose(w1_loc, w2_loc[:, :2048], atol=1e-4)

    # Direct _lava_from_gram contract: N standardizes diag, n_eff governs rank/skip
    Z = torch.from_numpy((X_small[:100, :64] - X_small[:100, :64].mean(axis=0, keepdims=True)).astype(np.float64))
    G_full = Z.T @ Z
    ntf = np.arange(T, 64, dtype=np.int64)
    _, _, d_n, _, _, _, _, k_skip = _lava_from_gram(G_full, 100, ntf, tf_idx=tf_idx, n_eff=2)
    assert k_skip == 0
    np.testing.assert_allclose(d_n.numpy(), np.full(64, 100.0, dtype=np.float32), atol=1e-4)


def _independent_lstsq_gcv_ridge_oracle(
    Z: np.ndarray,
    tf_idx: np.ndarray,
    n_eff: float,
    batch_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Independent NumPy lstsq-residualization + direct GCV ridge oracle (zero _solver calls)."""
    Z64 = Z.astype(np.float64)
    N, G = Z64.shape
    if batch_labels is None:
        Z_res = Z64 - Z64.mean(axis=0, keepdims=True)
    else:
        uniq, inv = np.unique(batch_labels, return_inverse=True)
        B = np.zeros((N, len(uniq)), dtype=np.float64)
        B[np.arange(N), inv] = 1.0
        coef, *_ = np.linalg.lstsq(B, Z64, rcond=None)
        Z_res = Z64 - B @ coef

    sd = np.sqrt(np.maximum((Z_res ** 2).sum(axis=0) / float(N), 0.0))
    inv_sd = np.where(sd > 1e-6, 1.0 / np.maximum(sd, 1e-6), 0.0)
    Z_u = Z_res * inv_sd[None, :]
    X = Z_u[:, tf_idx]
    T = len(tf_idx)
    XtX = X.T @ X
    ev, _ = np.linalg.eigh(0.5 * (XtX + XtX.T))
    s2 = np.maximum(ev, 0.0)
    pos = s2 > 1e-8
    s_pos = np.sort(s2[pos])
    s_med2 = float(s_pos[(len(s_pos) - 1) // 2]) if len(s_pos) else 1.0
    alphas = np.logspace(-2.5, 3.0, 24) * s_med2

    def solve_cols(X_sub: np.ndarray, Y_sub: np.ndarray) -> np.ndarray:
        G_sub = Y_sub.shape[1]
        G_xx = X_sub.T @ X_sub
        G_xy = X_sub.T @ Y_sub
        y2 = (Y_sub ** 2).sum(axis=0)
        e_s, V_s = np.linalg.eigh(0.5 * (G_xx + G_xx.T))
        s2_s = np.maximum(e_s, 0.0)
        vtxy = V_s.T @ G_xy
        p_s = s2_s > 1e-8
        uty2 = np.zeros_like(vtxy)
        uty2[p_s] = (vtxy[p_s] ** 2) / s2_s[p_s, None]
        perp2 = np.maximum(y2 - uty2.sum(axis=0), 0.0)
        gcv = np.empty((len(alphas), G_sub), dtype=np.float64)
        for ki, a in enumerate(alphas):
            shrink2 = (a / (s2_s + a)) ** 2
            rss = perp2 + (shrink2[:, None] * uty2).sum(axis=0)
            df = float((s2_s / (s2_s + a)).sum())
            gap = 1.0 - df / max(float(n_eff), 1.0)
            gcv[ki] = rss / (max(gap, 1e-3) ** 2) if gap > 1e-6 else (1e30 - ki * 1e20)
        bi = np.argmin(gcv, axis=0)
        log_a = np.log(alphas)
        step = float(log_a[1] - log_a[0])
        ar = np.arange(G_sub)
        g0 = gcv[bi, ar]
        gm = gcv[np.maximum(bi - 1, 0), ar]
        gp = gcv[np.minimum(bi + 1, len(alphas) - 1), ar]
        denom = gm - 2.0 * g0 + gp
        interior = (bi > 0) & (bi < len(alphas) - 1) & (denom > 1e-12)
        delta = np.where(interior, np.clip(0.5 * (gm - gp) / np.where(interior, denom, 1.0), -0.5, 0.5), 0.0)
        a_star = np.exp(log_a[bi] + delta * step)
        W_sub = np.empty((X_sub.shape[1], G_sub), dtype=np.float64)
        for j in range(G_sub):
            W_sub[:, j] = np.linalg.solve(G_xx + a_star[j] * np.eye(X_sub.shape[1]), G_xy[:, j])
        return W_sub

    W = np.zeros((T, G), dtype=np.float64)
    tf_set = set(tf_idx.tolist())
    non_tf = [g for g in range(G) if g not in tf_set]
    W[:, non_tf] = solve_cols(X, Z_u[:, non_tf])
    for p, g in enumerate(tf_idx):
        keep = [i for i in range(T) if i != p]
        W[keep, g] = solve_cols(X[:, keep], Z_u[:, [g]])[:, 0]
    return W.astype(np.float32)


def test_batch_key_absolute_dof_oracle_with_cross_batch_split_key():
    """Dense and matrix-free batch_key fits match explicit lstsq dummy-regression ridge with exact N-D and per-half DOF."""
    from nomos._canonical import mirror_fdr_ebh
    from nomos._solver import _balanced_group_split, fit_nomos_core

    rng = np.random.default_rng(77)
    N, D, T, G = 120, 36, 11, 64
    batches = np.sort(np.arange(N) % D)
    # split_key cuts across batches: 0..9 only in S0, 10..21 split across S0/S1, 22..35 only in S1
    split_labels = np.empty(N, dtype=object)
    for b in range(D):
        idx = np.where(batches == b)[0]
        if b < 10:
            split_labels[idx] = "S0"
        elif b < 22:
            split_labels[idx[: len(idx) // 2]] = "S0"
            split_labels[idx[len(idx) // 2 :]] = "S1"
        else:
            split_labels[idx] = "S1"

    X = rng.standard_normal((N, G)).astype(np.float32)
    for k in range(28):
        X[:, T + k] = 1.2 * X[:, k % T] + 0.5 * rng.standard_normal(N).astype(np.float32)
    X += rng.standard_normal((D, G)).astype(np.float32)[batches] * 3.0
    X_mf = np.concatenate([X, np.zeros((N, 2049 - G), dtype=np.float32)], axis=1)
    tf_idx = np.arange(T, dtype=np.int64)

    r_d = fit_nomos_core(X, tf_idx, batch_labels=batches, split_labels=split_labels, compute_fdr=True, device="cpu", seed=42)
    r_m = fit_nomos_core(X_mf, tf_idx, batch_labels=batches, split_labels=split_labels, compute_fdr=True, device="cpu", seed=42)
    assert r_d["K_conf"] == 0 and r_m["K_conf"] == 0

    Z = r_d["transform"].transform_chunk_torch(X, 0, N, torch.device("cpu"), apply_copula=True).numpy().astype(np.float64)
    W_oracle = _independent_lstsq_gcv_ridge_oracle(Z, tf_idx, n_eff=N - D, batch_labels=batches)
    W_wrong_N = _independent_lstsq_gcv_ridge_oracle(Z, tf_idx, n_eff=N, batch_labels=batches)

    h1 = _balanced_group_split(split_labels)
    h2 = ~h1
    D_h1 = len(np.unique(batches[h1]))
    D_h2 = len(np.unique(batches[h2]))
    assert D_h1 < D and D_h2 < D and D_h1 != D_h2
    W1_o = _independent_lstsq_gcv_ridge_oracle(Z[h1], tf_idx, n_eff=int(h1.sum()) - D_h1, batch_labels=batches[h1])
    W2_o = _independent_lstsq_gcv_ridge_oracle(Z[h2], tf_idx, n_eff=int(h2.sum()) - D_h2, batch_labels=batches[h2])
    M_oracle = mirror_fdr_ebh(W1_o, W2_o, tf_idx)["mirror"]

    W1_wrong_nh = _independent_lstsq_gcv_ridge_oracle(Z[h1], tf_idx, n_eff=int(h1.sum()), batch_labels=batches[h1])
    W2_wrong_nh = _independent_lstsq_gcv_ridge_oracle(Z[h2], tf_idx, n_eff=int(h2.sum()), batch_labels=batches[h2])
    M_wrong_nh = mirror_fdr_ebh(W1_wrong_nh, W2_wrong_nh, tf_idx)["mirror"]

    W1_wrong_D = _independent_lstsq_gcv_ridge_oracle(Z[h1], tf_idx, n_eff=int(h1.sum()) - D, batch_labels=batches[h1])
    W2_wrong_D = _independent_lstsq_gcv_ridge_oracle(Z[h2], tf_idx, n_eff=int(h2.sum()) - D, batch_labels=batches[h2])
    M_wrong_D = mirror_fdr_ebh(W1_wrong_D, W2_wrong_D, tf_idx)["mirror"]

    # Confirm the oracle discriminates N-D vs N and per-half Nh-D_h vs Nh / Nh-D
    assert float(np.max(np.abs(W_oracle - W_wrong_N))) > 0.05
    assert float(np.max(np.abs(M_oracle - M_wrong_nh))) > 0.05
    assert float(np.max(np.abs(M_oracle - M_wrong_D))) > 0.05

    np.testing.assert_allclose(r_d["W"], W_oracle, atol=1e-4)
    np.testing.assert_allclose(r_m["W"][:, :G], W_oracle, atol=1e-4)
    np.testing.assert_allclose(r_d["fdr"]["mirror"], M_oracle, atol=1e-4)
    np.testing.assert_allclose(r_m["fdr"]["mirror"][:, :G], M_oracle, atol=1e-4)


def test_tiny_dof_batch_strata_parity_across_2048_2049():
    """Tiny-DOF noise strata stay bounded/consistent; planted N-D>=3 strata avoid matrix-free W_pert collapse."""
    from nomos._solver import fit_nomos_core

    tf_idx = np.arange(8, dtype=np.int64)
    # 1- and 2-DOF pure noise: check finiteness, boundedness, and dense/matrix-free parity only
    for D in (98, 99):
        rng = np.random.default_rng(42 + D)
        X_small = rng.standard_normal((100, 2048)).astype(np.float32)
        X_big = np.concatenate([X_small, np.zeros((100, 1), dtype=np.float32)], axis=1)
        batches = np.arange(100) % D
        rng.shuffle(batches)

        r1 = fit_nomos_core(X_small, tf_idx, batch_labels=batches, compute_fdr=True, device="cpu", seed=42)
        r2 = fit_nomos_core(X_big, tf_idx, batch_labels=batches, compute_fdr=True, device="cpu", seed=42)

        assert np.isfinite(r1["W"]).all() and float(np.max(np.abs(r1["W"]))) < 1.0
        assert np.isfinite(r2["W"]).all() and float(np.max(np.abs(r2["W"]))) < 1.0
        assert np.isfinite(r1["W_pert"]).all() and float(np.max(np.abs(r1["W_pert"]))) < 5.0
        assert np.isfinite(r2["W_pert"]).all() and float(np.max(np.abs(r2["W_pert"]))) < 5.0
        np.testing.assert_allclose(r1["W"], r2["W"][:, :2048], atol=1e-4)
        np.testing.assert_allclose(r1["W_pert"], r2["W_pert"][:, :2048], atol=1e-4)
        np.testing.assert_allclose(r1["fdr"]["mirror"], r2["fdr"]["mirror"][:, :2048], atol=1e-4)
        assert np.array_equal(r1["fdr"]["selected"], r2["fdr"]["selected"][:, :2048])

    # Planted signal with N - D = 4 (>= 3, <= T + 2): matrix-free W_pert must not collapse to 0
    rng = np.random.default_rng(138)
    N, D = 100, 96
    X_small = rng.standard_normal((N, 2048)).astype(np.float32)
    for k in range(30):
        X_small[:, 8 + k] = 1.5 * X_small[:, k % 8] + 0.3 * rng.standard_normal(N).astype(np.float32)
    X_big = np.concatenate([X_small, np.zeros((N, 1), dtype=np.float32)], axis=1)
    batches = np.arange(N) % D
    rng.shuffle(batches)

    r1 = fit_nomos_core(X_small, tf_idx, batch_labels=batches, compute_fdr=True, device="cpu", seed=42)
    r2 = fit_nomos_core(X_big, tf_idx, batch_labels=batches, compute_fdr=True, device="cpu", seed=42)

    assert np.isfinite(r1["W_pert"]).all() and float(np.max(np.abs(r1["W_pert"]))) > 0.05
    assert np.isfinite(r2["W_pert"]).all() and float(np.max(np.abs(r2["W_pert"]))) > 0.05
    np.testing.assert_allclose(r1["W"], r2["W"][:, :2048], atol=1e-4)
    np.testing.assert_allclose(r1["W_pert"], r2["W_pert"][:, :2048], atol=1e-4)
    np.testing.assert_allclose(r1["fdr"]["mirror"], r2["fdr"]["mirror"][:, :2048], atol=1e-4)
    assert np.array_equal(r1["fdr"]["selected"], r2["fdr"]["selected"][:, :2048])


def test_no_batch_underdetermined_n_lt_2t_nullspace_cleanup():
    """When batch_key=None and N < 2T, null-space eigenvalue zeroing keeps split-half weights aligned to float64."""
    from nomos._canonical import canonical_row_fingerprints, canonical_row_order, mirror_fdr_ebh
    from nomos._solver import fit_nomos_core

    T, G = 32, 64
    tf_idx = np.arange(T, dtype=np.int64)
    for N in (40, 24):
        rng = np.random.default_rng(200 + N)
        X = rng.standard_normal((N, G)).astype(np.float32) + 5.0
        for k in range(24):
            X[:, T + k] += 1.5 * X[:, k % T]
        X_mf = np.concatenate([X, np.zeros((N, 2049 - G), dtype=np.float32)], axis=1)

        r_d = fit_nomos_core(X, tf_idx, batch_labels=None, compute_fdr=True, device="cpu", seed=42)
        r_m = fit_nomos_core(X_mf, tf_idx, batch_labels=None, compute_fdr=True, device="cpu", seed=42)
        assert r_d["K_conf"] == 0 and r_m["K_conf"] == 0

        np.testing.assert_allclose(r_d["W"], r_m["W"][:, :G], atol=1e-3)
        np.testing.assert_allclose(r_d["W_pert"], r_m["W_pert"][:, :G], atol=1e-3)
        np.testing.assert_allclose(r_d["fdr"]["mirror"], r_m["fdr"]["mirror"][:, :G], atol=1e-3)

        Z = r_d["transform"].transform_chunk_torch(X, 0, N, torch.device("cpu"), apply_copula=True).numpy().astype(np.float64)
        fp1, fp2 = canonical_row_fingerprints(X)
        ord_r = canonical_row_order(fp1, fp2, 42)
        h1 = np.zeros(N, dtype=bool)
        h1[ord_r[: N // 2]] = True
        W1_o = _independent_lstsq_gcv_ridge_oracle(Z[h1], tf_idx, n_eff=int(h1.sum()), batch_labels=None)
        W2_o = _independent_lstsq_gcv_ridge_oracle(Z[~h1], tf_idx, n_eff=int((~h1).sum()), batch_labels=None)
        M_o = mirror_fdr_ebh(W1_o, W2_o, tf_idx)["mirror"]
        np.testing.assert_allclose(r_d["fdr"]["mirror"], M_o, atol=1.5e-2)
        np.testing.assert_allclose(r_m["fdr"]["mirror"][:, :G], M_o, atol=1.5e-2)
