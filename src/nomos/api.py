"""Public scikit-learn and AnnData interface for nomos."""
from __future__ import annotations

import io
import json
import math
import time
import warnings
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from scipy import sparse
from typing import TYPE_CHECKING

from ._backend import CPU, inference, is_torch_tensor, ops_for, resolve_device

if TYPE_CHECKING:
    import pandas as pd
    import torch

from ._evidence import conditional_ranks, qvalues, randomized_response
from ._measurement import (
    _ActiveColumnView,
    _RowSubsetView,
    _is_csr,
    _is_csr_or_csc,
    apply_exposure_link,
    apply_exposure_link_np,
    measure_expression,
    scan_active_columns,
)
from ._pbx import maybe_load_pbx
from ._response import _condition_support, infer_unified_grn
from ._tf_catalogs import resolve_catalog_tfs


def _is_frame(value):
    if not hasattr(value, "columns"):
        return False
    import pandas as pd
    return isinstance(value, pd.DataFrame)


def _ensure_sliceable(X):
    if sparse.issparse(X):
        return X.tocsr() if not _is_csr_or_csc(X) else X
    if hasattr(X, "shape") and hasattr(X, "__getitem__") and not isinstance(X, np.ndarray):
        return X
    return np.asarray(X)


def _subset_rows(X, row_idx: np.ndarray, chunk_size: int = 8192):
    """Slice rows in-memory for ndarray/sparse, or return a zero-materialization _RowSubsetView for backed inputs."""
    idx = np.asarray(row_idx, dtype=np.int64)
    if isinstance(X, np.ndarray) or sparse.issparse(X):
        return X[idx]
    return _RowSubsetView(X, idx, max_read_rows=max(1, int(chunk_size)))


def _sanitize_h5_value(val):
    """Convert diagnostic scalar values to HDF5/JSON-safe Python primitives (returns None to drop unserializable)."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    if isinstance(val, str):
        return val
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, dict):
        sub: Dict[str, object] = {}
        for k, v in val.items():
            sv = _sanitize_h5_value(v)
            if sv is not None:
                sub[str(k)] = sv
        return sub
    if isinstance(val, (list, tuple)):
        items = [_sanitize_h5_value(v) for v in val]
        if any(v is None for v in items):
            return None
        return items
    return str(val)


def _sanitize_diagnostics(diag: Optional[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for k, v in (diag or {}).items():
        sv = _sanitize_h5_value(v)
        if sv is not None:
            out[str(k)] = sv
    return out


def _sanitize_json_value(val):
    """Convert arbitrary diagnostic values into strict RFC-8259 JSON primitives (no NaN/Inf/ndarray)."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    if isinstance(val, str):
        return val
    if isinstance(val, np.ndarray):
        return _sanitize_json_value(val.tolist())
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    return str(val)


def _sanitize_json_diagnostics(diag: Optional[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for k, v in (diag or {}).items():
        sv = _sanitize_json_value(v)
        if sv is not None:
            out[str(k)] = sv
    return out


def _validate_fdr(val: float, name: str = "fdr") -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite float strictly between 0 and 1, not bool.")
    fv = float(val)
    if not math.isfinite(fv) or not (0.0 < fv < 1.0):
        raise ValueError(f"{name} must be a finite float strictly between 0 and 1, got {val!r}.")
    return fv


def _validate_top_k(val: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"top_k must be a positive integer >= 1, got {val!r}.")
    iv = int(val)
    if iv < 1:
        raise ValueError(f"top_k must be a positive integer >= 1, got {val!r}.")
    return iv


def _check_not_complex(X) -> None:
    dt = getattr(X, "dtype", None)
    if dt is not None and np.issubdtype(np.dtype(dt), np.complexfloating):
        raise TypeError(f"Complex-valued expression matrices ({dt}) are not supported; pass real numeric values.")


def _empty_regulons_df():
    import pandas as pd
    return pd.DataFrame({
        "tf": pd.Series([], dtype="object"),
        "target": pd.Series([], dtype="object"),
        "weight": pd.Series([], dtype=np.float64),
        "abs_weight": pd.Series([], dtype=np.float64),
        "qvalue": pd.Series([], dtype=np.float64),
        "evalue": pd.Series([], dtype=np.float64),
        "selected": pd.Series([], dtype=bool),
    })


def _extract_matrix_and_names(
    data,
    gene_names: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
):
    """Accept dense numpy, scipy sparse (CSR/CSC/COO), backed AnnData, pandas DataFrame, or AnnData."""
    if hasattr(data, "X") and hasattr(data, "var_names"):
        if layer is not None:
            if not hasattr(data, "layers") or layer not in data.layers:
                avail = list(data.layers.keys()) if hasattr(data, "layers") else []
                raise KeyError(f"Layer {layer!r} not found in AnnData.layers (available: {avail}).")
            X = data.layers[layer]
        else:
            X = data.X
        _check_not_complex(X)
        gnames = list(map(str, data.var_names)) if gene_names is None else list(map(str, gene_names))
        return _ensure_sliceable(X), gnames
    if _is_frame(data):
        for dt in data.dtypes:
            if np.issubdtype(np.dtype(dt), np.complexfloating):
                raise TypeError(f"Complex-valued expression DataFrames ({dt}) are not supported; pass real numeric values.")
        gnames = list(map(str, data.columns)) if gene_names is None else list(map(str, gene_names))
        return data.to_numpy(dtype=np.float64), gnames
    if layer is not None:
        raise ValueError("`layer` requires an AnnData object with `.layers`.")
    X = _ensure_sliceable(data)
    _check_not_complex(X)
    if len(X.shape) != 2:
        raise ValueError(f"Expected a 2D cells-by-genes matrix, got shape {X.shape}.")
    G = int(X.shape[1])
    gnames = [f"G{i}" for i in range(G)] if gene_names is None else list(map(str, gene_names))
    return X, gnames


def _align_labeled_tf_gene_matrix(
    mat,
    t_names: List[str],
    gnames: List[str],
    arg_name: str,
    dtype,
) -> np.ndarray:
    """Align a DataFrame (or raw ndarray) of shape (n_tfs, n_genes) by TF row and gene column name."""
    if _is_frame(mat) or (
        hasattr(mat, "index") and hasattr(mat, "columns") and hasattr(mat, "iloc")
    ):
        row_labels = list(map(str, mat.index))
        col_labels = list(map(str, mat.columns))
        row_map: Dict[str, int] = {}
        dup_rows = []
        for i, r in enumerate(row_labels):
            if r in row_map:
                dup_rows.append(r)
            else:
                row_map[r] = i
        if dup_rows:
            raise ValueError(f"{arg_name} DataFrame contains duplicate row labels, e.g. {dup_rows[:5]}")
        col_map: Dict[str, int] = {}
        dup_cols = []
        for i, c in enumerate(col_labels):
            if c in col_map:
                dup_cols.append(c)
            else:
                col_map[c] = i
        if dup_cols:
            raise ValueError(f"{arg_name} DataFrame contains duplicate column labels, e.g. {dup_cols[:5]}")
        missing_rows = [t for t in t_names if t not in row_map]
        if missing_rows:
            raise ValueError(f"{len(missing_rows)} fitted TF names absent from {arg_name} index, e.g. {missing_rows[:5]}")
        missing_cols = [g for g in gnames if g not in col_map]
        if missing_cols:
            raise ValueError(f"{len(missing_cols)} fitted gene names absent from {arg_name} columns, e.g. {missing_cols[:5]}")
        row_idx = [row_map[t] for t in t_names]
        col_idx = [col_map[g] for g in gnames]
        arr = np.asarray(mat.iloc[row_idx, col_idx], dtype=dtype)
    else:
        if is_torch_tensor(mat):
            mat = mat.detach().cpu().numpy()
        arr = np.asarray(mat, dtype=dtype)
        if arr.shape != (len(t_names), len(gnames)):
            raise ValueError(
                f"{arg_name} shape {arr.shape} does not match expected (n_tfs={len(t_names)}, n_genes={len(gnames)})."
            )
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{arg_name} must contain only finite values.")
    return arr


def _extract_obs_labels(data, key_or_arr, n_obs: int, arg_name: str) -> Optional[np.ndarray]:
    if key_or_arr is None:
        return None
    import pandas as pd
    if isinstance(key_or_arr, str):
        if not hasattr(data, "obs") or key_or_arr not in data.obs:
            raise KeyError(f"{arg_name} column {key_or_arr!r} not found in adata.obs.")
        arr = data.obs[key_or_arr]
    else:
        arr = key_or_arr
    vals = np.asarray(arr, dtype=object)
    if vals.shape != (n_obs,):
        raise ValueError(f"{arg_name} length {vals.shape} does not match n_obs={n_obs}.")
    out = np.empty(n_obs, dtype=object)
    for i, v in enumerate(vals):
        is_na = v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and math.isnan(float(v)))
        out[i] = "__nomos_missing__" if is_na else str(v)
    return out


def _apply_prior_sign_safe(
    weights: np.ndarray,
    prior_arr: Optional[np.ndarray],
    mask_arr: Optional[np.ndarray],
    tf_idx: np.ndarray,
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sign-preserving chromatin/motif prior fusion (never flips negative repressors under unsigned priors!)."""
    if prior_arr is None:
        return weights
    valid_m = np.ones(weights.shape, dtype=bool)
    valid_m[np.arange(len(tf_idx)), tf_idx] = False
    w_v = (weights if reference is None else reference)[valid_m]
    p_v = prior_arr[valid_m]
    if w_v.size == 0:
        return weights
    w_rms = float(np.sqrt(np.mean(w_v * w_v)))
    p_rms = float(np.sqrt(np.mean(p_v * p_v)))
    if w_rms <= 1e-12 or p_rms <= 1e-12:
        # Never fabricate edges from all-zero expression data!
        return weights
    sign_m = (valid_m & mask_arr) if mask_arr is not None else valid_m
    p_sign_v = prior_arr[sign_m]
    if p_sign_v.size == 0 or float(np.min(p_sign_v)) >= 0.0:
        # Unsigned non-negative chromatin/ATAC/motif binding prior: multiplicative magnitude boost preserving inferred sign!
        boost = 1.0 + (prior_arr / p_rms)
        out = weights * boost
    else:
        # Explicitly signed prior: normalize by nonzero prior scale (never dividing by sparsity) so sparse priors never fabricate large null edges!
        p_nz = p_v[p_v != 0.0]
        p_nz_rms = float(np.sqrt(np.mean(p_nz * p_nz))) if p_nz.size > 0 else p_rms
        out = weights + (w_rms / max(p_nz_rms, 1e-12)) * prior_arr
    if mask_arr is not None:
        out = np.where(mask_arr, out, 0.0)
    out[np.arange(len(tf_idx)), tf_idx] = 0.0
    return out


def _link_sparse_data(dat: np.ndarray, c_link: float, max_val: float) -> np.ndarray:
    return apply_exposure_link_np(dat, c_link, max_val)


def _stream_linked_rates(
    x_view: _ActiveColumnView,
    c_link: float,
    max_val: float,
    device: torch.device,
    chunk_size: int = 8192,
):
    """Stream active-column expression matrix through fitted exposure link (preserving CSR sparsity for in-memory and backed sparse inputs)."""
    torch = ops_for(device)
    n, g = x_view.shape
    if n == 0 or g == 0:
        return np.empty((n, g), dtype=np.float64)
    if sparse.issparse(x_view.base):
        sub_csr = x_view.base.tocsr() if not _is_csr(x_view.base) else x_view.base
        if not x_view.is_identity:
            sub_csr = sub_csr[:, x_view.active_idx].tocsr()
        else:
            sub_csr = sub_csr.copy()
        sub_csr.eliminate_zeros()
        dat = _link_sparse_data(sub_csr.data, c_link, max_val)
        return sparse.csr_matrix((dat, sub_csr.indices.copy(), sub_csr.indptr.copy()), shape=(n, g))

    rb = max(1, int(chunk_size))
    # Detect backed sparse AnnData chunks (CSRDataset / CSCDataset) and stream directly to sparse CSR without dense allocation
    if not isinstance(x_view.base, np.ndarray):
        first_sub = x_view.base[0 : min(n, rb)]
        if sparse.issparse(first_sub):
            sp_parts = []
            for i0 in range(0, n, rb):
                i1 = min(n, i0 + rb)
                sub = first_sub if i0 == 0 else x_view.base[i0:i1]
                sub_csr = sub.tocsr() if not _is_csr(sub) else sub
                if not x_view.is_identity:
                    sub_csr = sub_csr[:, x_view.active_idx].tocsr()
                else:
                    sub_csr = sub_csr.copy()
                sub_csr.eliminate_zeros()
                dat = _link_sparse_data(sub_csr.data, c_link, max_val)
                sp_parts.append(sparse.csr_matrix((dat, sub_csr.indices, sub_csr.indptr), shape=(i1 - i0, g)))
            return sparse.vstack(sp_parts, format="csr") if len(sp_parts) > 1 else sp_parts[0]

    out_dt = np.float32 if (n * g) > 8_000_000 else np.float64
    out = np.empty((n, g), dtype=out_dt)
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        blk = x_view.gpu_chunk_f64(i0, i1, device)
        prof = apply_exposure_link(blk, c_link, max_val)
        out[i0:i1] = prof.to(torch.float32 if out_dt == np.float32 else torch.float64).cpu().numpy()
        del blk, prof
    return out


@dataclass
class GRNResult:
    """Container for signed GRN weights, deterministic e-BH q-values/e-values, and calibrated state regulons."""

    weights: np.ndarray
    tf_names: List[str]
    gene_names: List[str]
    qvalues: Optional[np.ndarray] = None
    evalues: Optional[np.ndarray] = None
    selected: Optional[np.ndarray] = None
    state_weights: Optional[List[np.ndarray]] = None
    state_names: Optional[List[str]] = None
    diagnostics: Optional[Dict[str, object]] = None
    state_qvalues: Optional[List[np.ndarray]] = None
    state_evalues: Optional[List[np.ndarray]] = None
    state_selected: Optional[List[np.ndarray]] = None
    _model: Optional["Nomos"] = field(default=None, repr=False, compare=False)

    @property
    def significant(self) -> Optional[np.ndarray]:
        """Alias for `selected` boolean FDR mask."""
        return self.selected

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the attached fitted `Nomos` model (including this `GRNResult`) to disk."""
        if self._model is None:
            raise RuntimeError("No fitted `Nomos` model attached to this `GRNResult`.")
        return self._model.save(path)

    def simulate_perturbation(
        self,
        perturbations: Dict[Union[str, int], float],
        n_steps: Optional[int] = None,
        as_series: bool = True,
        state: Optional[Union[int, str]] = None,
    ):
        """Delegate counterfactual perturbation simulation to the fitted `Nomos` model."""
        if self._model is None:
            raise RuntimeError("No fitted `Nomos` model attached to this `GRNResult`.")
        return self._model.simulate_perturbation(perturbations, n_steps=n_steps, as_series=as_series, state=state)

    def cell_activity(self, data, layer: Optional[str] = None, as_dataframe: bool = True):
        """Delegate out-of-sample cell regulon activity scoring to the fitted `Nomos` model."""
        if self._model is None:
            raise RuntimeError("No fitted `Nomos` model attached to this `GRNResult`.")
        return self._model.cell_activity(data, layer=layer, as_dataframe=as_dataframe)

    def _resolve_state_idx(self, state: Union[int, str]) -> int:
        if not self.state_weights:
            raise ValueError("No cell-state regulatory matrices stored.")
        if isinstance(state, str):
            if not self.state_names or state not in self.state_names:
                raise KeyError(f"State label {state!r} not found (available: {self.state_names}).")
            return self.state_names.index(state)
        idx = int(state)
        if idx < 0:
            idx += len(self.state_weights)
        if not (0 <= idx < len(self.state_weights)):
            raise IndexError(f"State index {state} out of range for {len(self.state_weights)} stored states.")
        return idx

    def _extract_edge_indices(
        self,
        W: np.ndarray,
        Q: Optional[np.ndarray],
        fdr: Optional[float],
        top_k: Optional[int],
    ):
        mask = W != 0.0
        g_map = {g: i for i, g in enumerate(self.gene_names)}
        for ti, tname in enumerate(self.tf_names):
            gi = g_map.get(tname)
            if gi is not None:
                mask[ti, gi] = False
        if fdr is not None and Q is not None:
            mask &= np.asarray(Q) <= float(fdr)
        rs, cs = np.nonzero(mask)
        if rs.size == 0:
            return rs, cs, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        w_vals = W[rs, cs].astype(np.float64, copy=False)
        abs_w = np.abs(w_vals)
        if top_k is not None and int(top_k) < abs_w.size:
            k = max(int(top_k), 0)
            if k == 0:
                z_i = np.zeros(0, dtype=np.intp)
                z_f = np.zeros(0, dtype=np.float64)
                return z_i, z_i, z_f, z_f
            part = np.argpartition(-abs_w, k - 1)[:k]
            order = part[np.argsort(-abs_w[part], kind="mergesort")]
        else:
            order = np.argsort(-abs_w, kind="mergesort")
        return rs[order], cs[order], w_vals[order], abs_w[order]

    def regulons(
        self,
        fdr: Optional[float] = 0.05,
        top_k: Optional[int] = None,
        state: Optional[Union[int, str]] = None,
    ) -> pd.DataFrame:
        """Return a tidy directed TF -> Target table sorted by absolute regulatory strength."""
        import pandas as pd
        if fdr is not None:
            fdr = _validate_fdr(fdr, "fdr")
        if top_k is not None:
            top_k = _validate_top_k(top_k)
        if state is None:
            W, Q, E, S = self.weights, self.qvalues, self.evalues, self.selected
        else:
            idx = self._resolve_state_idx(state)
            W = self.state_weights[idx]
            Q = self.state_qvalues[idx] if self.state_qvalues is not None else None
            E = self.state_evalues[idx] if self.state_evalues is not None else None
            S = self.state_selected[idx] if self.state_selected is not None else None
        if fdr is not None and Q is None:
            raise ValueError(
                "FDR filtering requested (fdr is not None), but this result was fit with compute_fdr=False. "
                "Pass fdr=None or re-fit with compute_fdr=True."
            )
        rs, cs, w_vals, abs_w = self._extract_edge_indices(np.asarray(W), Q, fdr, top_k)
        if rs.size == 0:
            return _empty_regulons_df()
        tf_arr = np.asarray(self.tf_names, dtype=object)[rs]
        gn_arr = np.asarray(self.gene_names, dtype=object)[cs]
        q_vals = np.asarray(Q)[rs, cs].astype(np.float64, copy=False) if Q is not None else np.full(rs.size, np.nan)
        e_vals = np.asarray(E)[rs, cs].astype(np.float64, copy=False) if E is not None else np.full(rs.size, np.nan)
        s_vals = np.asarray(S, dtype=bool)[rs, cs] if S is not None else np.zeros(rs.size, dtype=bool)
        return pd.DataFrame({
            "tf": tf_arr,
            "target": gn_arr,
            "weight": w_vals,
            "abs_weight": abs_w,
            "qvalue": q_vals,
            "evalue": e_vals,
            "selected": s_vals,
        })

    def cell_state_regulons(
        self,
        state: Union[int, str] = 0,
        fdr: Optional[float] = None,
        as_table: bool = False,
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return the cell-state-specific regulatory matrix (or tidy table when `as_table=True`), with optional FDR filtering."""
        import pandas as pd
        if fdr is not None:
            fdr = _validate_fdr(fdr, "fdr")
        if top_k is not None:
            top_k = _validate_top_k(top_k)
        idx = self._resolve_state_idx(state)
        if as_table:
            return self.regulons(fdr=fdr, top_k=top_k, state=idx)
        W = np.asarray(self.state_weights[idx])
        if fdr is not None:
            if self.state_qvalues is None:
                raise ValueError(
                    "FDR filtering requested (fdr is not None), but this result was fit with compute_fdr=False. "
                    "Pass fdr=None or re-fit with compute_fdr=True."
                )
            W = W.copy()
            keep = np.asarray(self.state_qvalues[idx]) <= float(fdr)
            g_map = {g: i for i, g in enumerate(self.gene_names)}
            for ti, tname in enumerate(self.tf_names):
                gi = g_map.get(tname)
                if gi is not None:
                    keep[ti, gi] = False
            W[~keep] = 0.0
        return pd.DataFrame(W, index=self.tf_names, columns=self.gene_names)

    def to_anndata(
        self,
        adata,
        key: str = "nomos",
        *,
        fdr: Optional[float] = 0.05,
        top_k: Optional[int] = None,
        activity_key: Optional[str] = "X_nomos_activity",
        compute_activity: bool = True,
        layer: Optional[str] = None,
        store_dense: bool = False,
    ) -> None:
        """Attach compact sparse/edge-list GRN to `adata.uns[key]` and per-cell TF activity to `adata.obsm[activity_key]`.

        By default (``store_dense=False``, ``format="sparse_edges_v2"``), stores retained edges in a tidy
        ``edges`` DataFrame (with exact ``qvalue``) plus sparse CSR matrices for ``weights``, ``evalues``,
        ``selected``, and ``neg_log10_qvalues`` (``-log10(max(q, 1e-300))`` so implicit zeros encode ``q = 1.0``
        rather than ``q = 0.0``). Dense ``qvalues`` arrays are stored only when ``store_dense=True``.
        Per-state regulons are also persisted under ``adata.uns[key]["states"]`` when present.
        """
        import pandas as pd
        if fdr is not None:
            fdr = _validate_fdr(fdr, "fdr")
        if top_k is not None:
            top_k = _validate_top_k(top_k)
        W = np.asarray(self.weights)
        T, G = int(W.shape[0]), int(W.shape[1])
        clean_diag = _sanitize_diagnostics(self.diagnostics)

        def _build_sparse_bundle(W_m, Q_m, E_m, S_m, eff_fdr_m, eff_top_k_m):
            rs, cs, w_vals, abs_w = self._extract_edge_indices(np.asarray(W_m), Q_m, eff_fdr_m, eff_top_k_m)
            if rs.size == 0:
                edges_df = _empty_regulons_df()
                w_csr = sparse.csr_matrix((T, G), dtype=np.float32)
                nlq_csr = sparse.csr_matrix((T, G), dtype=np.float64) if Q_m is not None else None
                e_csr = sparse.csr_matrix((T, G), dtype=np.float64) if E_m is not None else None
                s_csr = sparse.csr_matrix((T, G), dtype=bool) if S_m is not None else None
            else:
                tf_arr = np.asarray(self.tf_names, dtype=object)[rs]
                gn_arr = np.asarray(self.gene_names, dtype=object)[cs]
                q_vals = np.asarray(Q_m)[rs, cs].astype(np.float64, copy=False) if Q_m is not None else np.full(rs.size, np.nan)
                e_vals = np.asarray(E_m)[rs, cs].astype(np.float64, copy=False) if E_m is not None else np.full(rs.size, np.nan)
                s_vals = np.asarray(S_m, dtype=bool)[rs, cs] if S_m is not None else np.zeros(rs.size, dtype=bool)
                edges_df = pd.DataFrame({
                    "tf": tf_arr,
                    "target": gn_arr,
                    "weight": w_vals,
                    "abs_weight": abs_w,
                    "qvalue": q_vals,
                    "evalue": e_vals,
                    "selected": s_vals,
                })
                w_csr = sparse.csr_matrix((w_vals.astype(np.float32, copy=False), (rs, cs)), shape=(T, G))
                if Q_m is not None:
                    nlq = -np.log10(np.clip(q_vals, 1e-300, 1.0))
                    nlq_csr = sparse.csr_matrix((nlq, (rs, cs)), shape=(T, G))
                else:
                    nlq_csr = None
                e_csr = (
                    sparse.csr_matrix((e_vals.astype(np.float64, copy=False), (rs, cs)), shape=(T, G))
                    if E_m is not None else None
                )
                if S_m is not None:
                    sel_mask = s_vals
                    s_csr = sparse.csr_matrix(
                        (np.ones(int(sel_mask.sum()), dtype=bool), (rs[sel_mask], cs[sel_mask])),
                        shape=(T, G),
                    )
                else:
                    s_csr = None
            return edges_df, w_csr, nlq_csr, e_csr, s_csr

        if store_dense:
            payload: Dict[str, object] = {
                "format": "dense_v1",
                "weights": W,
                "tf_names": list(self.tf_names),
                "gene_names": list(self.gene_names),
                "diagnostics": clean_diag,
            }
            if self.qvalues is not None:
                payload["qvalues"] = self.qvalues
            if self.evalues is not None:
                payload["evalues"] = self.evalues
            if self.selected is not None:
                payload["selected"] = self.selected
        else:
            eff_fdr = fdr if self.qvalues is not None else None
            eff_top_k = top_k
            if eff_fdr is None and eff_top_k is None:
                nnz_est = int(np.count_nonzero(W))
                if nnz_est > 250_000:
                    eff_top_k = 250_000
                    warnings.warn(
                        f"to_anndata() on unfiltered result ({nnz_est} nonzero entries) retained top {eff_top_k} edges "
                        "to keep .h5ad compact; pass compute_fdr=True, top_k=..., or store_dense=True to override.",
                        UserWarning,
                        stacklevel=2,
                    )
            edges, w_csr, nlq_csr, e_csr, s_csr = _build_sparse_bundle(
                W, self.qvalues, self.evalues, self.selected, eff_fdr, eff_top_k
            )
            payload = {
                "format": "sparse_edges_v2",
                "edges": edges,
                "weights": w_csr,
                "tf_names": list(self.tf_names),
                "gene_names": list(self.gene_names),
                "diagnostics": clean_diag,
            }
            if nlq_csr is not None:
                payload["neg_log10_qvalues"] = nlq_csr
            if e_csr is not None:
                payload["evalues"] = e_csr
            if s_csr is not None:
                payload["selected"] = s_csr
            if eff_fdr is not None:
                payload["fdr"] = float(eff_fdr)

        if self.state_names is not None:
            payload["state_names"] = list(self.state_names)
            if self.state_weights is not None and len(self.state_weights) == len(self.state_names):
                states_payload: Dict[str, Dict[str, object]] = {}
                for s_i, s_name in enumerate(self.state_names):
                    sw = np.asarray(self.state_weights[s_i])
                    sq = self.state_qvalues[s_i] if (self.state_qvalues is not None and s_i < len(self.state_qvalues)) else None
                    se = self.state_evalues[s_i] if (self.state_evalues is not None and s_i < len(self.state_evalues)) else None
                    ss = self.state_selected[s_i] if (self.state_selected is not None and s_i < len(self.state_selected)) else None
                    if store_dense:
                        s_entry: Dict[str, object] = {"weights": sw}
                        if sq is not None:
                            s_entry["qvalues"] = np.asarray(sq)
                        if se is not None:
                            s_entry["evalues"] = np.asarray(se)
                        if ss is not None:
                            s_entry["selected"] = np.asarray(ss, dtype=bool)
                    else:
                        s_eff_fdr = fdr if sq is not None else None
                        s_eff_top_k = top_k if (s_eff_fdr is not None or top_k is not None) else 250_000
                        _, sw_csr, snlq_csr, se_csr, ss_csr = _build_sparse_bundle(sw, sq, se, ss, s_eff_fdr, s_eff_top_k)
                        s_entry = {"weights": sw_csr}
                        if snlq_csr is not None:
                            s_entry["neg_log10_qvalues"] = snlq_csr
                        if se_csr is not None:
                            s_entry["evalues"] = se_csr
                        if ss_csr is not None:
                            s_entry["selected"] = ss_csr
                    states_payload[str(s_name)] = s_entry
                payload["states"] = states_payload

        if compute_activity and activity_key is not None:
            if self._model is not None:
                act = self._model.cell_activity(adata, layer=layer, as_dataframe=False)
                adata.obsm[str(activity_key)] = np.asarray(act, dtype=np.float32)
                payload["activity_key"] = str(activity_key)
            else:
                warnings.warn(
                    "to_anndata() skipped adata.obsm activity because no fitted Nomos model is attached.",
                    UserWarning,
                    stacklevel=2,
                )

        adata.uns[key] = payload



class Nomos:
    """Zero-tuning Gene Regulatory Network inference engine (deterministic closed-form observational & perturbation inference).

    Observational e-BH q-values test conditional association under stated identifiability assumptions
    (absent rotational-twin unmeasured confounders); supply ``perturbation_key`` for interventional evidence.
    Inference is fully deterministic (``seed`` is validated and retained for API compatibility with zero seed variance).
    """

    def __init__(
        self,
        device: str = "auto",
        seed: int = 42,
        chunk_size: int = 8192,
        n_threads: Optional[int] = None,
    ):
        self.device = device
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if n_threads is not None:
            if isinstance(n_threads, (bool, np.bool_)):
                raise TypeError("n_threads must be a positive integer or None, not bool.")
            n_threads = int(n_threads)
            if n_threads <= 0:
                raise ValueError("n_threads must be a positive integer.")
        self.n_threads: Optional[int] = n_threads
        self.result_: Optional[GRNResult] = None
        self._tf_indices_: Optional[np.ndarray] = None
        self._gene_to_idx_: Optional[Dict[str, int]] = None
        self._col_sd_: Optional[np.ndarray] = None
        self._active_: Optional[np.ndarray] = None
        self._beta_std_: Optional[np.ndarray] = None
        self._c_link_: float = 0.0
        self._max_val_: float = 1.0
        self._state_centroids_: Optional[np.ndarray] = None
        self._A_cols_: Optional[np.ndarray] = None
        self._A_tt_: Optional[np.ndarray] = None

    def _resolve_device(self) -> torch.device:
        return resolve_device(self.device)

    @inference
    def fit(
        self,
        data,
        tf_names: Optional[Union[str, Sequence[Union[str, int]]]] = None,
        gene_names: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
        pseudotime: Optional[Union[str, np.ndarray]] = None,
        batch_key: Optional[str] = None,
        donor_key: Optional[str] = None,
        split_key: Optional[Union[str, np.ndarray]] = None,
        groupby: Optional[str] = None,
        perturbation_key: Optional[str] = None,
        control_label: Optional[str] = "control",
        prior: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        prior_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        compute_fdr: bool = True,
        fdr_alpha: float = 0.05,
    ) -> GRNResult:
        """Fit a directed, signed GRN; observational e-BH tests conditional association and perturbation_key adds interventional evidence."""
        t0 = time.perf_counter()
        fdr_alpha = _validate_fdr(fdr_alpha, "fdr_alpha")
        data = maybe_load_pbx(data)
        X, gnames = _extract_matrix_and_names(data, gene_names=gene_names, layer=layer)
        N, G = int(X.shape[0]), int(X.shape[1])

        if N == 0 or G == 0:
            warnings.warn(
                f"Input matrix is empty ({N}, {G}); returning empty zero-edge GRNResult.",
                UserWarning,
                stacklevel=2,
            )
            z0 = np.zeros((0, G), dtype=np.float64)
            res = GRNResult(
                weights=z0,
                tf_names=[],
                gene_names=gnames,
                qvalues=np.ones((0, G), dtype=np.float64) if compute_fdr else None,
                evalues=np.zeros((0, G), dtype=np.float64) if compute_fdr else None,
                selected=np.zeros((0, G), dtype=bool) if compute_fdr else None,
                state_weights=[],
                state_names=[],
                state_qvalues=[] if compute_fdr else None,
                state_evalues=[] if compute_fdr else None,
                state_selected=[] if compute_fdr else None,
                diagnostics={"empty_input": True, "time_s": 0.0},
            )
            res._model = self
            self.result_ = res
            self._tf_indices_ = np.zeros(0, dtype=np.int64)
            self._gene_to_idx_ = {g: i for i, g in enumerate(gnames)}
            self._active_idx_ = np.zeros(0, dtype=np.int64)
            self._col_sd_ = np.zeros(G, dtype=np.float64)
            self._active_ = np.zeros(G, dtype=bool)
            self._beta_std_ = np.zeros((0, G), dtype=np.float64)
            self._c_link_ = 0.0
            self._max_val_ = 0.0
            self._state_centroids_ = None
            self._A_cols_ = np.zeros((G, 0), dtype=np.float64)
            self._A_tt_ = np.zeros((0, 0), dtype=np.float64)
            return res

        if len(gnames) != G or len(set(gnames)) != G:
            raise ValueError("gene_names must be unique and match the number of columns.")
        gene_to_idx = {g: i for i, g in enumerate(gnames)}

        tf_source = "explicit"
        if tf_names is None:
            if G > 4096:
                matched_tfs, sp_hit = resolve_catalog_tfs("auto", gnames)
                if not matched_tfs:
                    raise ValueError(
                        f"tf_names=None found no matching bundled human/mouse TF symbols for G={G} > 4,096. "
                        "Pass an explicit list via `tf_names=[...]`, or pass HGNC/MGI gene symbols with "
                        "`tf_names='human'` or `tf_names='mouse'`."
                    )
                warnings.warn(
                    f"tf_names=None on G={G} panel: auto-selected {len(matched_tfs)} bundled {sp_hit} TFs. "
                    "Pass `tf_names=...` explicitly to override.",
                    UserWarning,
                    stacklevel=2,
                )
                tf_idx = np.asarray([gene_to_idx[t] for t in matched_tfs], dtype=np.int64)
                t_names = list(matched_tfs)
                tf_source = f"auto:{sp_hit}"
            else:
                tf_idx = np.arange(G, dtype=np.int64)
                t_names = list(gnames)
                tf_source = "all_genes"
        elif isinstance(tf_names, str):
            matched_tfs, sp_hit = resolve_catalog_tfs(tf_names, gnames)
            if not matched_tfs:
                raise ValueError(
                    f"Bundled {tf_names!r} TF catalog matched 0 of {G} gene_names. "
                    "Ensure gene_names use HGNC/Ensembl IDs (human) or MGI symbols (mouse), "
                    "or pass an explicit list via `tf_names=[...]`."
                )
            tf_idx = np.asarray([gene_to_idx[t] for t in matched_tfs], dtype=np.int64)
            t_names = list(matched_tfs)
            tf_source = f"catalog:{sp_hit}"
        else:
            tf_idx_list, t_names, dropped_tfs = [], [], []
            seen_tf: set[int] = set()
            for t in tf_names:
                if isinstance(t, (bool, np.bool_)):
                    raise TypeError("tf_names entries must be gene names (str) or integer column indices, not bool.")
                if isinstance(t, (int, np.integer)):
                    ti = int(t)
                    if 0 <= ti < G:
                        if ti not in seen_tf:
                            seen_tf.add(ti)
                            tf_idx_list.append(ti)
                            t_names.append(gnames[ti])
                    else:
                        dropped_tfs.append(t)
                elif str(t) in gene_to_idx:
                    ti = gene_to_idx[str(t)]
                    if ti not in seen_tf:
                        seen_tf.add(ti)
                        tf_idx_list.append(ti)
                        t_names.append(str(t))
                else:
                    dropped_tfs.append(t)
            if not tf_idx_list:
                raise ValueError("None of the supplied tf_names matched the expression matrix genes.")
            if dropped_tfs:
                sample = dropped_tfs[:5]
                warnings.warn(
                    f"{len(dropped_tfs)} supplied tf_names did not match expression matrix genes and were ignored (e.g. {sample}).",
                    UserWarning,
                    stacklevel=2,
                )
            tf_idx = np.asarray(tf_idx_list, dtype=np.int64)

        T = len(tf_idx)
        prior_arr = _align_labeled_tf_gene_matrix(prior, t_names, gnames, "prior", np.float64) if prior is not None else None
        mask_arr = _align_labeled_tf_gene_matrix(prior_mask, t_names, gnames, "prior_mask", bool) if prior_mask is not None else None

        if pseudotime is not None:
            pt_raw = _extract_obs_labels(data, pseudotime, N, "pseudotime")
            try:
                pt_arr = np.asarray(pt_raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("`pseudotime` must be numeric and finite.") from exc
            if not np.all(np.isfinite(pt_arr)):
                raise ValueError("`pseudotime` must contain only finite numeric values.")
            warnings.warn(
                "`pseudotime` is deprecated and unused (directionality is inferred directly).",
                UserWarning,
                stacklevel=2,
            )
        if split_key is not None:
            _extract_obs_labels(data, split_key, N, "split_key")
            warnings.warn(
                "`split_key` is deprecated and unused (e-values are deterministic without sample splitting).",
                UserWarning,
                stacklevel=2,
            )
        if batch_key is not None and donor_key is not None:
            raise ValueError("Pass either `batch_key` or `donor_key`, not both.")
        batch_arr = _extract_obs_labels(data, batch_key if batch_key is not None else donor_key, N, "batch_key/donor_key")
        if batch_arr is None:
            batch_arr = np.zeros(N, dtype=int)
        group_arr = _extract_obs_labels(data, groupby, N, "groupby")
        pert_arr = _extract_obs_labels(data, perturbation_key, N, "perturbation_key")

        dev = self._resolve_device()
        torch = ops_for(dev)

        control = np.ones(N, dtype=bool)
        if pert_arr is not None:
            ctrl_str = str(control_label if control_label is not None else "control")
            control = pert_arr == ctrl_str
            if not np.any(control):
                raise ValueError(f"No control observations matched control_label={ctrl_str!r}.")

        if pert_arr is not None and not np.all(control):
            ctrl_idx = np.where(control)[0]
            X_obs = _subset_rows(X, ctrl_idx, chunk_size=self.chunk_size)
            batch_obs = batch_arr[control]
        else:
            X_obs = X
            batch_obs = batch_arr
        n_obs = int(X_obs.shape[0])

        # Entry active-column compaction: strips all-zero and constant columns before link, measurement, response, and FDR
        # so adding arbitrary constant or zero columns yields exact 0.0 difference across all outputs!
        active_idx = scan_active_columns(X_obs, dev, chunk_size=self.chunk_size)
        g_act = int(len(active_idx))
        orig_to_act = np.full(G, -1, dtype=np.int64)
        orig_to_act[active_idx] = np.arange(g_act, dtype=np.int64)

        tf_in_act_mask = orig_to_act[tf_idx] >= 0
        tf_act_rows = np.where(tf_in_act_mask)[0]
        tf_act_cols = orig_to_act[tf_idx[tf_in_act_mask]]

        weights = np.zeros((T, G), dtype=np.float64)
        beta_std = np.zeros((T, G), dtype=np.float32 if (T * G) > 8_000_000 else np.float64)
        scale_full = np.zeros(G, dtype=np.float64)
        col_sd_full = np.zeros(G, dtype=np.float64)
        included = np.zeros((T, G), dtype=bool)
        included[np.ix_(tf_act_rows, active_idx)] = True
        included[np.arange(T), tf_idx] = False
        eligible = included.copy()
        if mask_arr is not None:
            included = eligible & mask_arr
        obs_included = included.copy()
        reference = feedback = None

        c_link, max_val, dim = 0.0, 0.0, max(1, n_obs - 1)
        diag_resp = {"K_conf": 0, "f_mp": 1.0, "f_raw": 1.0, "f_bio": 1.0, "f_eff": 1.0, "nu_h": 2.0, "nu_mp": 2.0}
        e_vals: Optional[np.ndarray] = None
        centroid = np.zeros(G, dtype=np.float64)

        if g_act >= 2 and len(tf_act_cols) >= 1:
            x_act_view = _ActiveColumnView(X_obs, active_idx)
            n_batches_obs = int(len(np.unique(batch_obs)))
            z_sq, z_lg, profile_sub_act, e_rel, scale_act, dim, c_link, max_val, fdr_bundle = measure_expression(
                x_act_view, batch_obs, dev, chunk_size=self.chunk_size, compute_fdr=compute_fdr, tf_idx=tf_act_cols
            )
            mask_act = mask_arr[np.ix_(tf_act_rows, active_idx)] if mask_arr is not None else None
            tf_act_t = torch.as_tensor(tf_act_cols, dtype=torch.long, device=dev)
            n_dof_obs = dim if n_batches_obs > 1 else n_obs
            w_act, beta_act, diag_resp = infer_unified_grn(
                z_sq, z_lg, profile_sub_act, e_rel, scale_act, dim, n_obs, tf_act_t,
                x_view=x_act_view, batch_ids=batch_obs, c_link=c_link, max_val=max_val,
                chunk_size=self.chunk_size,
                n_eff=(dim if n_batches_obs > 1 else None),
            )
            if mask_act is not None and (prior_arr is not None or pert_arr is not None):
                complete = g_act == G and len(tf_act_rows) == T
                reference = np.zeros((T, G), dtype=w_act.dtype if complete else weights.dtype)
                reference[np.ix_(tf_act_rows, active_idx)] = w_act
                if pert_arr is not None:
                    dtype = beta_act.dtype if complete else beta_std.dtype
                    feedback = np.zeros((T, T), dtype=dtype)
                    feedback[np.ix_(tf_act_rows, tf_act_rows)] = beta_act[:, tf_act_cols]
            _condition_support(w_act, beta_act, z_sq, scale_act, tf_act_t, n_dof_obs, mask_act)
            del z_sq, z_lg

            if g_act == G and len(tf_act_rows) == T:
                del weights, beta_std
                weights = w_act
                beta_std = beta_act
                del beta_act
                w_ref_fdr = weights
            else:
                weights[np.ix_(tf_act_rows, active_idx)] = w_act
                beta_std[np.ix_(tf_act_rows, active_idx)] = beta_act
                del beta_act
                w_ref_fdr = w_act
            scale_full[active_idx] = scale_act.cpu().numpy()

            if x_act_view._csr_indptr is not None:
                c_idx = x_act_view._csr_indices
                c_raw = x_act_view._csr_data
                nnz_c = int(c_raw.size)
                sd_s1_np = np.zeros(g_act, dtype=np.float64)
                sd_s2_np = np.zeros(g_act, dtype=np.float64)
                step = torch.tile_rows(1) if dev is CPU else dev.cache_bytes // np.dtype(float).itemsize if getattr(dev, "native", False) else 16_000_000
                if dev is CPU and torch.active_threads() > 1 and nnz_c >= 262_144:
                    p_step = max(262_144, min(step, (nnz_c + 127) // 128))
                    p_slices = [slice(p0, min(nnz_c, p0 + p_step)) for p0 in range(0, nnz_c, p_step)]
                    def _sd_slice(sl):
                        cd = np.asarray(c_raw[sl], dtype=np.float64)
                        ci = c_idx[sl]
                        return (
                            np.bincount(ci, weights=cd, minlength=g_act),
                            np.bincount(ci, weights=cd * cd, minlength=g_act),
                        )
                    for s1_c, s2_c in torch.parallel_columns(_sd_slice, p_slices):
                        sd_s1_np += s1_c
                        sd_s2_np += s2_c
                else:
                    for p0 in range(0, nnz_c, step):
                        p1 = min(nnz_c, p0 + step)
                        cd = np.asarray(c_raw[p0:p1], dtype=np.float64)
                        ci = c_idx[p0:p1]
                        sd_s1_np += np.bincount(ci, weights=cd, minlength=g_act)
                        sd_s2_np += np.bincount(ci, weights=cd * cd, minlength=g_act)
                n_inv = 1.0 / float(max(n_obs, 1))
                sd_mu_np = sd_s1_np * n_inv
                col_sd_full[active_idx] = np.sqrt(np.maximum(sd_s2_np * n_inv - sd_mu_np * sd_mu_np, 0.0))
                del sd_s1_np, sd_s2_np, sd_mu_np
            else:
                rb_sd = max(1, min(int(self.chunk_size), max(512, (8 * 1024 * 1024) // max(g_act, 1))))
                if dev is CPU:
                    rb_sd = min(rb_sd, torch.tile_rows(g_act))
                sd_s1 = torch.zeros(g_act, dtype=torch.float64, device=dev)
                sd_s2 = torch.zeros(g_act, dtype=torch.float64, device=dev)
                for s0 in range(0, n_obs, rb_sd):
                    blk_sd = x_act_view.gpu_chunk_f64(s0, min(n_obs, s0 + rb_sd), dev)
                    sd_s1 += blk_sd.sum(dim=0)
                    sd_s2 += blk_sd.square().sum(dim=0)
                    del blk_sd
                sd_mu = sd_s1 / float(max(n_obs, 1))
                col_sd_full[active_idx] = torch.clamp(sd_s2 / float(max(n_obs, 1)) - sd_mu * sd_mu, min=0.0).sqrt().cpu().numpy()
                del sd_s1, sd_s2, sd_mu
            x_act_view.clear_gpu_cache()

            if group_arr is None:
                # The global state stores only one centroid. Do not expand
                # the profile to all genes or hold it through calibration.
                ps_dt = np.float32 if (int(profile_sub_act.shape[0]) * G) > 20_000_000 else np.float64
                centroid = np.zeros(G, dtype=ps_dt)
                profile = profile_sub_act.cpu().numpy().astype(ps_dt, order="C", copy=False)
                centroid[active_idx] = profile.mean(axis=0)
                del profile
            del profile_sub_act

            e_tf_bar_val = float(e_rel[tf_act_t].mean().clamp(0.0, 1.0).item())
            if compute_fdr:
                if g_act == G and len(tf_act_rows) == T:
                    e_vals = conditional_ranks(
                        fdr_bundle, n_obs, tf_act_cols, included, dev, weights_ref=w_ref_fdr, e_tf_bar=e_tf_bar_val, e_rel=e_rel
                    )
                else:
                    inc_act = included[np.ix_(tf_act_rows, active_idx)]
                    e_act = conditional_ranks(
                        fdr_bundle, n_obs, tf_act_cols, inc_act, dev, weights_ref=w_act, e_tf_bar=e_tf_bar_val, e_rel=e_rel
                    )
                    e_vals = np.zeros((T, G), dtype=np.float64)
                    e_vals[np.ix_(tf_act_rows, active_idx)] = e_act
                    del e_act
            del fdr_bundle, w_act, w_ref_fdr

        if compute_fdr and e_vals is None:
            e_vals = np.zeros((T, G), dtype=np.float64)

        weights = _apply_prior_sign_safe(weights, prior_arr, mask_arr, tf_idx, reference)

        if pert_arr is not None:
            # Scan active columns across ALL cells (control + perturbed) for perturbation displacement
            act_all = scan_active_columns(X, dev, chunk_size=self.chunk_size)
            if len(act_all) > 0:
                view_all = _ActiveColumnView(X, act_all)
                o2a_all = np.full(G, -1, dtype=np.int64)
                o2a_all[act_all] = np.arange(len(act_all), dtype=np.int64)
                tf_m_all = o2a_all[tf_idx] >= 0
                tf_r_all = np.where(tf_m_all)[0]
                tf_c_all = o2a_all[tf_idx[tf_m_all]]
                if len(tf_c_all) > 0:
                    rate_all_act = _stream_linked_rates(view_all, c_link, max_val, dev, chunk_size=self.chunk_size)
                    obs_eff_act, rel_pert_act, e_pert_act, avail_act = randomized_response(
                        rate_all_act, batch_arr, control, pert_arr, tf_c_all, [t_names[i] for i in tf_r_all], float(fdr_alpha), compute_fdr=compute_fdr, device=dev
                    )
                    del rate_all_act

                    # Batch-stratified control mean and variance in native input coordinates
                    u_batches, batch_ids = np.unique(batch_arr, return_inverse=True)
                    n_b = len(u_batches)
                    c_sum = np.zeros((n_b, G), dtype=np.float64)
                    c_sq = np.zeros((n_b, G), dtype=np.float64)
                    c_cnt = np.zeros(n_b, dtype=np.int64)
                    ctrl_rows = np.where(control)[0]
                    rb_p = max(1, int(self.chunk_size))
                    view_full_x = _ActiveColumnView(X, np.arange(G, dtype=np.int64))
                    for p0 in range(0, len(ctrl_rows), rb_p):
                        r_sl = ctrl_rows[p0 : p0 + rb_p]
                        bc_np = np.asarray(view_full_x.gather_dense(r_sl), dtype=np.float64)
                        b_sl = batch_ids[r_sl]
                        for b_id in np.unique(b_sl):
                            m_b = b_sl == b_id
                            sub_c = bc_np[m_b]
                            c_sum[b_id] += sub_c.sum(axis=0)
                            c_sq[b_id] += (sub_c * sub_c).sum(axis=0)
                            c_cnt[b_id] += int(m_b.sum())
                    c_mean = c_sum / np.maximum(c_cnt[:, None], 1)
                    c_var = np.maximum(c_sq / np.maximum(c_cnt[:, None], 1) - c_mean * c_mean, 0.0)
                    # Well-conditioned all-cell std across controls + perturbed (prevents 100x conditioning distortion on unexpressed CRISPRa TFs)
                    all_s1 = c_sum.sum(axis=0)
                    all_s2 = c_sq.sum(axis=0)
                    non_ctrl_rows = np.where(~control)[0]
                    for p0 in range(0, len(non_ctrl_rows), rb_p):
                        r_sl = non_ctrl_rows[p0 : p0 + rb_p]
                        bn_np = np.asarray(view_full_x.gather_dense(r_sl), dtype=np.float64)
                        all_s1 += bn_np.sum(axis=0)
                        all_s2 += (bn_np * bn_np).sum(axis=0)
                    n_tot_x = float(max(len(ctrl_rows) + len(non_ctrl_rows), 1))
                    all_mu = all_s1 / n_tot_x
                    all_sd = np.sqrt(np.maximum(all_s2 / n_tot_x - all_mu * all_mu, 0.0))
                    sd_ctrl_safe = np.where(col_sd_full > 1e-12, col_sd_full, np.where(scale_full > 1e-12, scale_full, 1.0))
                    sd_safe = np.where(all_sd > 1e-6, all_sd, sd_ctrl_safe)
                    beta_std = beta_std * (sd_safe[tf_idx, None] / sd_ctrl_safe[tf_idx, None]) * (sd_ctrl_safe[None, :] / sd_safe[None, :])
                    col_sd_full = sd_safe

                    if reference is None:
                        reference = weights
                    else:
                        reference = _apply_prior_sign_safe(reference, prior_arr, None, tf_idx)
                    w_inc = reference[eligible]
                    del reference
                    if feedback is not None:
                        feedback = (feedback * (sd_safe[tf_idx, None] / sd_ctrl_safe[tf_idx, None])
                                    * (sd_ctrl_safe[None, tf_idx] / sd_safe[None, tf_idx]))
                    w_ref_rms = max(float(np.sqrt(np.mean(w_inc * w_inc))) if w_inc.size > 0 else 1.0, 1.0)
                    measured_pert_rows = np.zeros(T, dtype=bool)

                    act_all_mask = np.zeros(G, dtype=bool)
                    act_all_mask[act_all] = True
                    eff_sq_sum = 0.0
                    eff_sq_cnt = 0
                    pert_trt_cache = {}
                    for loc_k, r_i in enumerate(tf_r_all):
                        trt_rows = np.where((pert_arr == t_names[r_i]) & ~control)[0]
                        pert_trt_cache[loc_k] = trt_rows
                        if len(trt_rows) > 0 and avail_act[loc_k]:
                            p_elig = act_all_mask.copy()
                            p_elig[tf_idx[r_i]] = False
                            eligible[r_i] |= p_elig
                            p_inc = (p_elig & mask_arr[r_i]) if mask_arr is not None else p_elig
                            included[r_i] |= p_inc
                            if rel_pert_act[loc_k] > 0:
                                eff_full = np.zeros(G, dtype=np.float64)
                                eff_full[act_all] = obs_eff_act[loc_k]
                                vals_p = eff_full[eligible[r_i]]
                                eff_sq_sum += float(np.dot(vals_p, vals_p))
                                eff_sq_cnt += int(vals_p.size)
                    eff_global_rms = math.sqrt(eff_sq_sum / max(eff_sq_cnt, 1)) if eff_sq_cnt > 0 else 0.0
                    eff_scale_den = max(eff_global_rms, 1.0 / math.sqrt(max(n_obs, 1)))

                    for loc_k, r_i in enumerate(tf_r_all):
                        trt_rows = pert_trt_cache[loc_k]
                        if len(trt_rows) > 0 and avail_act[loc_k]:
                            if rel_pert_act[loc_k] > 0 and eff_global_rms > 1e-12:
                                eff_full = np.zeros(G, dtype=np.float64)
                                eff_full[act_all] = obs_eff_act[loc_k]
                                eff_full[tf_idx[r_i]] = 0.0
                                scaled_eff = eff_full * ((w_ref_rms / eff_scale_den) * (1.0 + rel_pert_act[loc_k]))
                                has_obs_row = obs_included[r_i]
                                weights[r_i] = np.where(
                                    has_obs_row,
                                    (1.0 - rel_pert_act[loc_k]) * weights[r_i] + rel_pert_act[loc_k] * scaled_eff,
                                    rel_pert_act[loc_k] * scaled_eff,
                                )

                            src_c = int(tf_idx[r_i])
                            bt_b_ids = batch_ids[trt_rows]
                            d_num = np.zeros(G, dtype=np.float64)
                            se2_src_num = 0.0
                            se2_null_src_num = 0.0
                            w_tot = 0.0
                            for b_id in np.unique(bt_b_ids):
                                if c_cnt[b_id] <= 0:
                                    continue
                                r_tb = trt_rows[bt_b_ids == b_id]
                                n_tb = float(len(r_tb))
                                n_cb = float(c_cnt[b_id])
                                w_b = (n_tb * n_cb) / (n_tb + n_cb)
                                v_cb_src = float(c_var[b_id, src_c])
                                if len(r_tb) <= rb_p:
                                    bt_b = np.asarray(view_full_x.gather_dense(r_tb), dtype=np.float64)
                                    m_tb = bt_b.mean(axis=0)
                                    v_tb_src = float(bt_b[:, src_c].var(ddof=1)) if len(r_tb) >= 2 else v_cb_src
                                else:
                                    sum_tb = np.zeros(G, dtype=np.float64)
                                    src_vals = np.empty(len(r_tb), dtype=np.float64)
                                    for q0 in range(0, len(r_tb), rb_p):
                                        q1 = min(len(r_tb), q0 + rb_p)
                                        blk_tb = np.asarray(view_full_x.gather_dense(r_tb[q0:q1]), dtype=np.float64)
                                        sum_tb += blk_tb.sum(axis=0)
                                        src_vals[q0:q1] = blk_tb[:, src_c]
                                    m_tb = sum_tb / n_tb
                                    v_tb_src = float(src_vals.var(ddof=1)) if len(r_tb) >= 2 else v_cb_src
                                d_num += w_b * (m_tb - c_mean[b_id])
                                se2_src_num += (w_b * w_b) * (v_tb_src / n_tb + v_cb_src / n_cb)
                                se2_null_src_num += (w_b * w_b) * (v_cb_src * (1.0 / n_tb + 1.0 / n_cb))
                                w_tot += w_b

                            if w_tot > 0.0:
                                d_vec = d_num / w_tot
                                se2_src = se2_src_num / (w_tot * w_tot)
                                se2_cons = max(se2_src, se2_null_src_num / (w_tot * w_tot))
                                d_src = float(d_vec[src_c])
                                e_deliv = math.exp(min(0.25 * (d_src * d_src) / max(se2_cons, 1e-30), 40.0)) / math.sqrt(2.0)
                                rel_z = max(0.0, 1.0 - 1.0 / max(float(fdr_alpha) * e_deliv, 1e-30))
                                rel_beta = rel_z
                                denom_js = d_src * d_src + se2_cons
                                if rel_beta > 0.0 and denom_js > 1e-16 and abs(d_src) > 1e-10:
                                    nat_slope = d_vec * (d_src / denom_js)
                                    nat_slope[src_c] = 0.0
                                    std_slope = nat_slope * (sd_safe[src_c] / sd_safe)
                                    beta_std[r_i] = (1.0 - rel_beta) * beta_std[r_i] + rel_beta * std_slope
                                    if feedback is not None:
                                        feedback[r_i] = ((1.0 - rel_beta) * feedback[r_i]
                                                         + rel_beta * std_slope[tf_idx])
                                    measured_pert_rows[r_i] = True

                            if compute_fdr and e_vals is not None:
                                ep_row = np.zeros(G, dtype=np.float64)
                                ep_row[act_all] = e_pert_act[loc_k]
                                e_vals[r_i] = np.where(obs_included[r_i], 0.5 * (e_vals[r_i] + ep_row), ep_row)

                    if np.any(measured_pert_rows) and T > 1:
                        m_idx = np.where(measured_pert_rows)[0]
                        m_src_cols = tf_idx[m_idx]
                        sd_m = sd_safe[m_src_cols]
                        fixed = (beta_std[np.ix_(m_idx, m_src_cols)] if feedback is None
                                 else feedback[np.ix_(m_idx, m_idx)])
                        if mask_arr is not None:
                            beta_std = np.where(mask_arr, beta_std, 0.0)
                        m_tt_nat = fixed * (sd_m[None, :] / sd_m[:, None])
                        np.fill_diagonal(m_tt_nat, 0.0)
                        eig_m = float(np.max(np.abs(np.linalg.eigvals(m_tt_nat)))) if m_tt_nat.size > 0 else 0.0
                        if eig_m > 1e-12:
                            m_tt_nat *= (math.tanh(eig_m) / eig_m)
                        m_nat = beta_std[m_idx, :] * (sd_safe[None, :] / sd_m[:, None])
                        b_nat = np.linalg.solve(np.eye(len(m_idx), dtype=np.float64) + m_tt_nat, m_nat)
                        # Column-restricted solve on any prior_mask-constrained columns so zero indirect deconvolution leak occurs:
                        if mask_arr is not None:
                            sub_mask = mask_arr[m_idx, :].copy()
                            for loc_p, gc in enumerate(m_src_cols):
                                sub_mask[loc_p, gc] = False
                            full_sub = np.ones_like(sub_mask)
                            for loc_p, gc in enumerate(m_src_cols):
                                full_sub[loc_p, gc] = False
                            constrained_cols = np.where(np.any(sub_mask != full_sub, axis=0))[0]
                            for gc in constrained_cols:
                                kp = np.where(sub_mask[:, gc])[0]
                                b_nat[:, gc] = 0.0
                                if kp.size > 0:
                                    b_nat[kp, gc] = np.linalg.solve(np.eye(kp.size, dtype=np.float64) + m_tt_nat[np.ix_(kp, kp)], m_nat[kp, gc])
                        beta_std[m_idx, :] = b_nat * (sd_m[:, None] / sd_safe[None, :])
                        beta_std[np.arange(T), tf_idx] = 0.0

                    if mask_arr is not None:
                        weights = np.where(mask_arr, weights, 0.0)
                        beta_std = np.where(mask_arr, beta_std, 0.0)

        weights[np.arange(T), tf_idx] = 0.0
        beta_std[np.arange(T), tf_idx] = 0.0
        q_vals, sel = None, None
        if compute_fdr and e_vals is not None:
            included[np.arange(T), tf_idx] = False
            e_vals[~included] = 0.0
            q_vals = qvalues(e_vals, included)
            sel = (q_vals <= float(fdr_alpha)) & included

        state_weights: List[np.ndarray] = []
        state_qvalues: Optional[List[np.ndarray]] = [] if compute_fdr else None
        state_evalues: Optional[List[np.ndarray]] = [] if compute_fdr else None
        state_selected: Optional[List[np.ndarray]] = [] if compute_fdr else None
        state_names: List[str] = ["global"]
        centroids_list: List[np.ndarray] = []
        if group_arr is not None:
            u_groups = np.unique(group_arr)
            st_fdr_dt = np.float32 if (len(u_groups) * T * G) > 8_000_000 else np.float64
            state_weights, state_names = [], []
            for gl in u_groups:
                g_mask = group_arr == gl
                # When perturbation_key is supplied, observational per-state inference uses ONLY control cells
                # in that state (never mixing perturbed cells into observational covariance), then fuses any
                # state-specific interventional evidence via randomized_response.
                g_obs_mask = (g_mask & control) if pert_arr is not None else g_mask
                ng = int(g_obs_mask.sum())
                if ng < 4:
                    state_weights.append(np.zeros_like(weights, dtype=np.float32))
                    if compute_fdr:
                        state_qvalues.append(np.ones((T, G), dtype=st_fdr_dt))
                        state_evalues.append(np.zeros((T, G), dtype=np.float64))
                        state_selected.append(np.zeros((T, G), dtype=bool))
                    centroids_list.append(np.zeros(G, dtype=np.float64))
                else:
                    g_obs_idx = np.where(g_obs_mask)[0]
                    Xg_sub = _subset_rows(X, g_obs_idx, chunk_size=self.chunk_size)
                    act_g = scan_active_columns(Xg_sub, dev, chunk_size=self.chunk_size)
                    wg_full = np.zeros((T, G), dtype=np.float64)
                    eg_full = np.zeros((T, G), dtype=np.float64) if compute_fdr else None
                    inc_g = np.zeros((T, G), dtype=bool)
                    elig_g = np.zeros((T, G), dtype=bool)
                    state_ref = None
                    c_link_g, max_val_g = c_link, max_val
                    cent_full = np.zeros(G, dtype=np.float64)
                    if len(act_g) >= 2:
                        o2ag = np.full(G, -1, dtype=np.int64); o2ag[act_g] = np.arange(len(act_g), dtype=np.int64)
                        tfm_g = o2ag[tf_idx] >= 0
                        tfr_g = np.where(tfm_g)[0]; tfc_g = o2ag[tf_idx[tfm_g]]
                        if len(tfc_g) >= 1:
                            elig_g[np.ix_(tfr_g, act_g)] = True
                            elig_g[np.arange(T), tf_idx] = False
                            inc_g = (elig_g & mask_arr) if mask_arr is not None else elig_g.copy()
                            vg = _ActiveColumnView(Xg_sub, act_g)
                            batch_g = batch_arr[g_obs_mask]
                            n_batches_g = int(len(np.unique(batch_g)))
                            zg_sq, zg_lg, pg_sub, eg, scg, dg, c_link_g, max_val_g, fdr_bundle_g = measure_expression(
                                vg, batch_g, dev, chunk_size=self.chunk_size,
                                compute_fdr=compute_fdr, tf_idx=tfc_g,
                            )
                            mg_act = mask_arr[np.ix_(tfr_g, act_g)] if mask_arr is not None else None
                            tg = torch.as_tensor(tfc_g, dtype=torch.long, device=dev)
                            n_dof_g = dg if n_batches_g > 1 else ng
                            wg_act, bg_act, _ = infer_unified_grn(
                                zg_sq, zg_lg, pg_sub, eg, scg, dg, ng, tg,
                                x_view=vg, batch_ids=batch_g, c_link=c_link_g, max_val=max_val_g,
                                chunk_size=self.chunk_size,
                                n_eff=(dg if n_batches_g > 1 else None),
                            )
                            if mg_act is not None and (prior_arr is not None or pert_arr is not None):
                                state_ref = np.zeros_like(wg_full)
                                state_ref[np.ix_(tfr_g, act_g)] = wg_act
                            _condition_support(wg_act, bg_act, zg_sq, scg, tg, n_dof_g, mg_act)
                            del zg_sq, zg_lg, bg_act
                            wg_full[np.ix_(tfr_g, act_g)] = wg_act
                            if compute_fdr and fdr_bundle_g is not None:
                                e_tf_bar_g = float(eg[tg].mean().clamp(0.0, 1.0).item())
                                inc_g_act = inc_g[np.ix_(tfr_g, act_g)]
                                e_g_act = conditional_ranks(
                                    fdr_bundle_g, ng, tfc_g, inc_g_act, dev,
                                    weights_ref=wg_act, e_tf_bar=e_tf_bar_g, e_rel=eg,
                                )
                                eg_full[np.ix_(tfr_g, act_g)] = e_g_act
                                del e_g_act
                            del fdr_bundle_g, wg_act, pg_sub
                            vg.clear_gpu_cache()
                    wg_full = _apply_prior_sign_safe(wg_full, prior_arr, mask_arr, tf_idx, state_ref)
                    if pert_arr is not None and int((g_mask & ~control).sum()) > 0:
                        g_all_idx = np.where(g_mask)[0]
                        Xg_all = _subset_rows(X, g_all_idx, chunk_size=self.chunk_size)
                        act_g_all = scan_active_columns(Xg_all, dev, chunk_size=self.chunk_size)
                        if len(act_g_all) >= 2:
                            vg_all = _ActiveColumnView(Xg_all, act_g_all)
                            o2a_ga = np.full(G, -1, dtype=np.int64); o2a_ga[act_g_all] = np.arange(len(act_g_all), dtype=np.int64)
                            tfm_ga = o2a_ga[tf_idx] >= 0
                            tfr_ga = np.where(tfm_ga)[0]; tfc_ga = o2a_ga[tf_idx[tfm_ga]]
                            if len(tfc_ga) > 0:
                                rate_ga = _stream_linked_rates(vg_all, c_link_g, max_val_g, dev, chunk_size=self.chunk_size)
                                batch_ga = batch_arr[g_mask]
                                ctrl_ga = control[g_mask]
                                pert_ga = pert_arr[g_mask]
                                obs_eff_ga, rel_pert_ga, e_pert_ga, avail_ga = randomized_response(
                                    rate_ga, batch_ga, ctrl_ga, pert_ga, tfc_ga,
                                    [t_names[i] for i in tfr_ga], float(fdr_alpha),
                                    compute_fdr=compute_fdr, device=dev,
                                )
                                del rate_ga
                                ref_ga = wg_full if state_ref is None else _apply_prior_sign_safe(state_ref, prior_arr, None, tf_idx)
                                w_inc_ga = ref_ga[elig_g]
                                w_ref_rms_g = max(float(np.sqrt(np.mean(w_inc_ga * w_inc_ga))) if w_inc_ga.size > 0 else 1.0, 1.0)
                                obs_inc_g = inc_g.copy()
                                act_ga_mask = np.zeros(G, dtype=bool); act_ga_mask[act_g_all] = True
                                eff_sq_sum_g, eff_sq_cnt_g = 0.0, 0
                                trt_cache_g = {}
                                for lk, ri in enumerate(tfr_ga):
                                    tr = np.where((pert_ga == t_names[ri]) & ~ctrl_ga)[0]
                                    trt_cache_g[lk] = tr
                                    if len(tr) > 0 and avail_ga[lk]:
                                        pe = act_ga_mask.copy(); pe[tf_idx[ri]] = False
                                        elig_g[ri] |= pe
                                        inc_g[ri] |= (pe & mask_arr[ri]) if mask_arr is not None else pe
                                        if rel_pert_ga[lk] > 0:
                                            ef = np.zeros(G, dtype=np.float64); ef[act_g_all] = obs_eff_ga[lk]
                                            vp = ef[elig_g[ri]]
                                            eff_sq_sum_g += float(np.dot(vp, vp))
                                            eff_sq_cnt_g += int(vp.size)
                                eff_rms_g = math.sqrt(eff_sq_sum_g / max(eff_sq_cnt_g, 1)) if eff_sq_cnt_g > 0 else 0.0
                                eff_den_g = max(eff_rms_g, 1.0 / math.sqrt(max(ng, 1)))
                                for lk, ri in enumerate(tfr_ga):
                                    if len(trt_cache_g[lk]) > 0 and avail_ga[lk]:
                                        if rel_pert_ga[lk] > 0 and eff_rms_g > 1e-12:
                                            ef = np.zeros(G, dtype=np.float64); ef[act_g_all] = obs_eff_ga[lk]
                                            ef[tf_idx[ri]] = 0.0
                                            se_g = ef * ((w_ref_rms_g / eff_den_g) * (1.0 + rel_pert_ga[lk]))
                                            wg_full[ri] = np.where(
                                                obs_inc_g[ri],
                                                (1.0 - rel_pert_ga[lk]) * wg_full[ri] + rel_pert_ga[lk] * se_g,
                                                rel_pert_ga[lk] * se_g,
                                            )
                                        if compute_fdr and eg_full is not None:
                                            ep_g = np.zeros(G, dtype=np.float64); ep_g[act_g_all] = e_pert_ga[lk]
                                            eg_full[ri] = np.where(obs_inc_g[ri], 0.5 * (eg_full[ri] + ep_g), ep_g)
                                if mask_arr is not None:
                                    wg_full = np.where(mask_arr, wg_full, 0.0)
                            vg_all.clear_gpu_cache()
                    # Compute group centroid in exposure-normalized closed log-rate space on control cells
                    if ng >= 4 and len(active_idx) > 0:
                        vg_cent = _ActiveColumnView(Xg_sub, active_idx)
                        c_sum_g = np.zeros(len(active_idx), dtype=np.float64)
                        g_act_len = float(len(active_idx))
                        rb_c = max(1, int(self.chunk_size))
                        for i0_c in range(0, ng, rb_c):
                            i1_c = min(ng, i0_c + rb_c)
                            blk_c = vg_cent.gpu_chunk_f64(i0_c, i1_c, dev)
                            pr_c = apply_exposure_link(blk_c, c_link, max_val)
                            tot_c = pr_c.abs().sum(dim=1, keepdim=True)
                            rt_c = pr_c / torch.where(tot_c > 0, tot_c, 1.0)
                            lg_c = rt_c.sign() * torch.log1p(g_act_len * rt_c.abs())
                            c_sum_g += lg_c.sum(dim=0).cpu().numpy()
                            del blk_c, pr_c, tot_c, rt_c, lg_c
                        cent_full[active_idx] = c_sum_g / float(ng)
                    wg_full[np.arange(T), tf_idx] = 0.0
                    state_weights.append(wg_full.astype(np.float32))
                    if compute_fdr and eg_full is not None:
                        inc_g[np.arange(T), tf_idx] = False
                        eg_full[~inc_g] = 0.0
                        qg_full = qvalues(eg_full, inc_g)
                        sel_g = (qg_full <= float(fdr_alpha)) & inc_g
                        state_qvalues.append(qg_full.astype(st_fdr_dt, copy=False))
                        state_evalues.append(eg_full.astype(np.float64, copy=False))
                        state_selected.append(sel_g)
                    centroids_list.append(cent_full)
                state_names.append(str(gl))
        else:
            state_weights.append(weights.astype(np.float32))
            if compute_fdr:
                state_qvalues.append(q_vals)
                state_evalues.append(e_vals)
                state_selected.append(sel)
            centroids_list.append(centroid)

        res = GRNResult(
            weights=np.asarray(weights, dtype=np.float64),
            tf_names=t_names,
            gene_names=gnames,
            qvalues=q_vals,
            evalues=e_vals,
            selected=sel,
            state_weights=state_weights,
            state_names=state_names,
            state_qvalues=state_qvalues,
            state_evalues=state_evalues,
            state_selected=state_selected,
            diagnostics={
                **diag_resp,
                "c_link": round(float(c_link), 6),
                "dim": int(dim),
                "M_states": len(state_names),
                "tf_source": tf_source,
                "time_s": round(time.perf_counter() - t0, 4),
            },
        )
        res._model = self
        self.result_ = res
        self._tf_indices_ = tf_idx
        self._gene_to_idx_ = gene_to_idx
        self._active_idx_ = active_idx
        self._col_sd_ = np.where(col_sd_full > 1e-12, col_sd_full, np.where(scale_full > 1e-12, scale_full, 1.0))
        self._active_ = (scale_full > 0) | np.any(np.abs(beta_std) > 0, axis=0)
        self._beta_std_ = beta_std
        self._c_link_ = float(c_link)
        self._max_val_ = float(max_val)
        self._state_centroids_ = np.vstack(centroids_list) if centroids_list else None
        self._A_cols_ = None
        self._A_tt_ = None
        return res

    def _prep_propagator(self, W_override: Optional[np.ndarray] = None):
        if W_override is None and self._A_cols_ is not None:
            return self._A_cols_, self._A_tt_
        if W_override is None and self._beta_std_ is not None:
            B_src = self._beta_std_
        else:
            W_p = self.result_.weights if W_override is None else np.asarray(W_override, dtype=np.float64)
            w_max = max(float(np.max(np.abs(W_p))), 1.0)
            B_src = W_p / w_max
        sd = self._col_sd_.astype(np.float64)
        active = self._active_
        tf_idx = self._tf_indices_
        G, T = len(sd), len(tf_idx)
        A_cols = np.zeros((G, T), dtype=np.float64)
        for pos, src in enumerate(tf_idx):
            if (not active[src] and not np.any(B_src[pos, :] != 0.0)) or sd[src] <= 1e-12:
                continue
            A_cols[:, pos] = B_src[pos, :].astype(np.float64) * (sd / sd[src])
            A_cols[src, pos] = 0.0
        A_tt = A_cols[tf_idx, :].copy() if T > 0 else np.zeros((0, 0), dtype=np.float64)
        if T > 0:
            eig_max = float(np.max(np.abs(np.linalg.eigvals(A_tt))))
            if eig_max > 1e-12:
                scale_tt = math.tanh(eig_max) / eig_max
                A_tt *= scale_tt
                A_cols[tf_idx, :] = A_tt
        if W_override is None:
            self._A_cols_ = A_cols
            self._A_tt_ = A_tt
        return A_cols, A_tt

    def simulate_perturbation(
        self,
        deltas: Dict[Union[str, int], float],
        n_steps: Optional[int] = None,
        as_series: bool = True,
        state: Optional[Union[int, str]] = None,
    ) -> Union[pd.Series, np.ndarray]:
        """Predict steady-state transcriptional shift under single or combinatorial interventions."""
        import pandas as pd
        if self.result_ is None:
            raise RuntimeError("Call fit() before simulate_perturbation().")
        is_global_state = (
            state is None
            or (isinstance(state, str) and state == "global" and (not self.result_.state_names or "global" not in self.result_.state_names or self.result_.state_names == ["global"]))
            or (isinstance(state, int) and state == 0 and self.result_.state_names == ["global"])
        )
        W_override = None if is_global_state else self.result_.cell_state_regulons(state).to_numpy(dtype=np.float64)
        A_cols, A_tt = self._prep_propagator(W_override=W_override)
        G, T = A_cols.shape
        tf_idx = self._tf_indices_
        tf_map = {int(g): pos for pos, g in enumerate(tf_idx)}
        if n_steps is not None:
            if isinstance(n_steps, (bool, np.bool_)) or not isinstance(n_steps, (int, np.integer)) or int(n_steps) < 1:
                raise ValueError(f"n_steps must be an integer >= 1 (or None for steady-state), got {n_steps!r}.")
        idx_deltas: Dict[int, float] = {}
        for k, v in deltas.items():
            if isinstance(k, (bool, np.bool_)):
                raise TypeError("Perturbation keys must be gene names (str) or integer column indices, not bool.")
            if isinstance(k, (int, np.integer)):
                gi = int(k)
                if not (0 <= gi < G):
                    raise IndexError(f"Gene index {gi} out of range for {G} fitted genes.")
            else:
                ks = str(k)
                if ks not in self._gene_to_idx_:
                    raise KeyError(f"Gene {ks!r} not found in fitted model.")
                gi = self._gene_to_idx_[ks]
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Perturbation delta for {k!r} must be finite, got {v!r}.")
            idx_deltas[gi] = fv

        if n_steps is None:
            clamped_t = {tf_map[gi]: dv for gi, dv in idx_deltas.items() if gi in tf_map}
            x_t = np.zeros(T, dtype=np.float64)
            if T > 0 and clamped_t:
                c_pos = np.array(sorted(clamped_t.keys()), dtype=int)
                u_pos = np.array([i for i in range(T) if i not in clamped_t], dtype=int)
                x_c = np.array([clamped_t[i] for i in c_pos], dtype=np.float64)
                x_t[c_pos] = x_c
                if u_pos.size > 0:
                    m_uu = np.eye(u_pos.size, dtype=np.float64) - A_tt[np.ix_(u_pos, u_pos)]
                    x_t[u_pos] = np.linalg.solve(m_uu, A_tt[np.ix_(u_pos, c_pos)] @ x_c)
            shift = A_cols @ x_t
            for gi, dv in idx_deltas.items():
                shift[gi] = dv
        else:
            shift = np.zeros(G, dtype=np.float64)
            for gi, dv in idx_deltas.items():
                shift[gi] = dv
            for _ in range(int(n_steps)):
                nxt = A_cols @ shift[tf_idx] if T > 0 else np.zeros(G, dtype=np.float64)
                for gi, dv in idx_deltas.items():
                    nxt[gi] = dv
                shift = nxt
        if as_series:
            return pd.Series(shift.astype(np.float32), index=self.result_.gene_names, name="predicted_shift")
        return shift.astype(np.float32)

    def _align_query_data(self, data, layer: Optional[str] = None):
        import pandas as pd
        data = maybe_load_pbx(data)
        ref = list(self.result_.gene_names)
        if hasattr(data, "X") and hasattr(data, "var_names"):
            names = list(map(str, data.var_names))
            if names != ref:
                idx_map: Dict[str, int] = {}
                dup_set = set()
                for i, g in enumerate(names):
                    if g in idx_map:
                        dup_set.add(g)
                    else:
                        idx_map[g] = i
                if any(g in dup_set for g in ref):
                    raise ValueError("Query data contains duplicate fitted gene names.")
                missing = [g for g in ref if g not in idx_map]
                if missing:
                    raise KeyError(f"{len(missing)} fitted genes absent from data, e.g. {missing[:5]}")
                data = data[:, [idx_map[g] for g in ref]]
        elif _is_frame(data):
            names = list(map(str, data.columns))
            if names != ref:
                idx_map = {}
                dup_set = set()
                for i, g in enumerate(names):
                    if g in idx_map:
                        dup_set.add(g)
                    else:
                        idx_map[g] = i
                if any(g in dup_set for g in ref):
                    raise ValueError("Query DataFrame contains duplicate fitted gene names.")
                missing = [g for g in ref if g not in idx_map]
                if missing:
                    raise KeyError(f"{len(missing)} fitted genes absent from data, e.g. {missing[:5]}")
                data = data.iloc[:, [idx_map[g] for g in ref]]
        X, _ = _extract_matrix_and_names(data, gene_names=ref, layer=layer)
        if int(X.shape[1]) != len(ref):
            raise ValueError(
                f"Query expression matrix has {int(X.shape[1])} columns, expected {len(ref)} fitted genes."
            )
        if sparse.issparse(X):
            if X.data.size > 0 and not bool(np.isfinite(X.data).all()):
                raise ValueError("Query expression matrix contains NaN or Inf values.")
        elif isinstance(X, np.ndarray):
            if X.size > 0 and not bool(np.isfinite(X).all()):
                raise ValueError("Query expression matrix contains NaN or Inf values.")
        obs_names = list(data.obs_names) if hasattr(data, "obs_names") else (list(data.index) if isinstance(data.index if hasattr(data, "index") else None, pd.Index) else None)
        return X, obs_names

    @inference
    def cell_activity(self, data, layer: Optional[str] = None, as_dataframe: bool = True) -> Union[pd.DataFrame, np.ndarray]:
        """Compute per-cell regulator activity scores strictly over fitted active columns."""
        import pandas as pd
        if self.result_ is None:
            raise RuntimeError("Call fit() before cell_activity().")
        X, obs_names = self._align_query_data(data, layer=layer)
        n_q = int(X.shape[0])
        T = len(self.result_.tf_names)
        act_idx = getattr(self, "_active_idx_", np.where(self._active_)[0])
        g_act = int(len(act_idx))
        if n_q == 0 or T == 0 or g_act == 0:
            z0 = np.zeros((n_q, T), dtype=np.float32)
            return pd.DataFrame(z0, index=obs_names, columns=self.result_.tf_names) if as_dataframe else z0

        dev = self._resolve_device()
        torch = ops_for(dev)
        q_view = _ActiveColumnView(X, act_idx)
        W_act = self.result_.weights[:, act_idx].astype(np.float64)
        W_norm = W_act / np.maximum(np.linalg.norm(W_act, axis=1, keepdims=True), 1e-8)
        W_t = torch.as_tensor(W_norm.T, dtype=torch.float64, device=dev)

        out = np.empty((n_q, T), dtype=np.float32)
        rb = max(1, int(self.chunk_size))
        for i0 in range(0, n_q, rb):
            i1 = min(n_q, i0 + rb)
            blk = q_view.gpu_chunk_f64(i0, i1, dev)
            if not bool(torch.isfinite(blk).all().item()):
                raise ValueError("Query expression matrix contains NaN or Inf values.")
            prof = apply_exposure_link(blk, self._c_link_, self._max_val_)
            tot = prof.abs().sort(dim=1).values.sum(dim=1)
            rates = prof / torch.where(tot > 0, tot, 1.0)[:, None]
            z_q = rates.sign() * torch.log1p(float(g_act) * rates.abs())
            out[i0:i1] = (z_q @ W_t).cpu().numpy().astype(np.float32)
            del blk, prof, rates, z_q
        return pd.DataFrame(out, index=obs_names, columns=self.result_.tf_names) if as_dataframe else out

    @inference
    def assign_states(self, data, layer: Optional[str] = None) -> pd.Series:
        """Assign query cells to the nearest fitted cell-state centroid."""
        import pandas as pd
        if self.result_ is None:
            raise RuntimeError("Call fit() before assign_states().")
        X, obs_names = self._align_query_data(data, layer=layer)
        n_q = int(X.shape[0])
        names = self.result_.state_names or ["global"]
        dev = self._resolve_device()
        torch = ops_for(dev)
        act_idx = getattr(self, "_active_idx_", np.arange(int(X.shape[1]), dtype=np.int64))
        q_view = _ActiveColumnView(X, act_idx)
        rb = max(1, int(self.chunk_size))
        if len(names) <= 1 or self._state_centroids_ is None:
            if n_q > 0 and len(act_idx) > 0:
                for i0 in range(0, n_q, rb):
                    i1 = min(n_q, i0 + rb)
                    blk = q_view.gpu_chunk_f64(i0, i1, dev)
                    if not bool(torch.isfinite(blk).all().item()):
                        raise ValueError("Query expression matrix contains NaN or Inf values.")
                    del blk
            return pd.Series([names[0]] * n_q, index=obs_names, name="nomos_state")
        cents = self._state_centroids_[:, act_idx]
        c_t = torch.as_tensor(cents.T, dtype=torch.float64, device=dev)
        c_half_sq = torch.as_tensor(0.5 * np.sum(cents * cents, axis=1), dtype=torch.float64, device=dev)
        labels = []
        g_act_len = float(len(act_idx))
        for i0 in range(0, n_q, rb):
            i1 = min(n_q, i0 + rb)
            blk = q_view.gpu_chunk_f64(i0, i1, dev)
            if not bool(torch.isfinite(blk).all().item()):
                raise ValueError("Query expression matrix contains NaN or Inf values.")
            prof = apply_exposure_link(blk, self._c_link_, self._max_val_)
            tot = prof.abs().sum(dim=1, keepdim=True)
            rt = prof / torch.where(tot > 0, tot, 1.0)
            lg_p = rt.sign() * torch.log1p(g_act_len * rt.abs())
            best = torch.argmax(lg_p @ c_t - c_half_sq[None, :], dim=1).cpu().numpy()
            labels.extend(names[int(k)] for k in best)
            del blk, prof, tot, rt, lg_p
        return pd.Series(labels, index=obs_names, name="nomos_state")

    def save(self, path: Union[str, Path]) -> Path:
        """Save a fitted `Nomos` model to a safe, pickle-free compressed archive."""
        if self.result_ is None:
            raise RuntimeError("Call fit() before save().")
        res = self.result_
        out_path = Path(path)
        if out_path.name.lower().endswith((".gz", ".tgz")):
            raise ValueError(
                f"Nomos.save() writes a ZIP-compressed archive (not gzip); use a '.nomos' or '.zip' path instead of {out_path.name!r}."
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        def _write_npy(zf: zipfile.ZipFile, name: str, arr: np.ndarray) -> None:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arr), allow_pickle=False)
            zf.writestr(name, buf.getvalue())

        # Detect whether single-state FDR arrays alias global arrays to avoid duplicating disk bytes
        st_aliases_global = (
            res.state_qvalues is not None
            and len(res.state_qvalues) == 1
            and res.qvalues is not None
            and res.state_qvalues[0] is res.qvalues
        )
        meta = {
            "format": "nomos_model_v1",
            "config": {
                "device": str(self.device),
                "seed": int(self.seed),
                "chunk_size": int(self.chunk_size),
                "n_threads": self.n_threads,
            },
            "tf_names": list(res.tf_names),
            "gene_names": list(res.gene_names),
            "state_names": list(res.state_names) if res.state_names is not None else None,
            "diagnostics": _sanitize_json_diagnostics(res.diagnostics),
            "c_link": float(self._c_link_),
            "max_val": float(self._max_val_),
            "has_qvalues": res.qvalues is not None,
            "has_evalues": res.evalues is not None,
            "has_selected": res.selected is not None,
            "n_state_weights": len(res.state_weights) if res.state_weights is not None else -1,
            "has_state_fdr": res.state_qvalues is not None,
            "state_fdr_aliases_global": bool(st_aliases_global),
            "has_state_centroids": self._state_centroids_ is not None,
            "has_beta_std": self._beta_std_ is not None,
        }

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("meta.json", json.dumps(meta, indent=2, sort_keys=True, allow_nan=False).encode("utf-8"))
            _write_npy(zf, "weights.npy", res.weights)
            _write_npy(zf, "tf_indices.npy", self._tf_indices_)
            _write_npy(zf, "active_idx.npy", getattr(self, "_active_idx_", np.where(self._active_)[0]))
            _write_npy(zf, "col_sd.npy", self._col_sd_)
            _write_npy(zf, "active.npy", self._active_)
            if self._beta_std_ is not None:
                _write_npy(zf, "beta_std.npy", self._beta_std_)
            if self._state_centroids_ is not None:
                _write_npy(zf, "state_centroids.npy", self._state_centroids_)
            if res.qvalues is not None:
                _write_npy(zf, "qvalues.npy", res.qvalues)
            if res.evalues is not None:
                _write_npy(zf, "evalues.npy", res.evalues)
            if res.selected is not None:
                _write_npy(zf, "selected.npy", res.selected)
            if res.state_weights is not None:
                for i, sw in enumerate(res.state_weights):
                    _write_npy(zf, f"state_weights_{i}.npy", sw)
            if res.state_qvalues is not None and not st_aliases_global:
                for i, sq in enumerate(res.state_qvalues):
                    _write_npy(zf, f"state_qvalues_{i}.npy", sq)
                for i, se in enumerate(res.state_evalues):
                    _write_npy(zf, f"state_evalues_{i}.npy", se)
                for i, ss in enumerate(res.state_selected):
                    _write_npy(zf, f"state_selected_{i}.npy", ss)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "Nomos":
        """Load a fitted `Nomos` model saved via `Nomos.save()` (pickle-free, safe)."""
        in_path = Path(path)

        def _read_npy(zf: zipfile.ZipFile, name: str) -> np.ndarray:
            with zf.open(name, "r") as fh:
                return np.lib.format.read_array(io.BytesIO(fh.read()), allow_pickle=False)

        if not in_path.exists():
            raise FileNotFoundError(f"NOMOS model archive not found: {in_path}")
        try:
            with zipfile.ZipFile(in_path, "r") as zf:
                if "meta.json" not in zf.namelist():
                    raise ValueError(f"Missing meta.json in NOMOS model archive: {in_path}")
                meta = json.loads(zf.read("meta.json").decode("utf-8"))
                if not isinstance(meta, dict) or meta.get("format") != "nomos_model_v1":
                    raise ValueError(f"Unsupported NOMOS model archive format: {meta.get('format') if isinstance(meta, dict) else type(meta).__name__!r}")
                cfg = meta["config"]
                model = cls(
                    device=cfg["device"] if device is None else str(device),
                    seed=int(cfg["seed"]),
                    chunk_size=int(cfg["chunk_size"]),
                    n_threads=cfg.get("n_threads"),
                )
                weights = _read_npy(zf, "weights.npy")
                q_vals = _read_npy(zf, "qvalues.npy") if meta.get("has_qvalues") else None
                e_vals = _read_npy(zf, "evalues.npy") if meta.get("has_evalues") else None
                sel = _read_npy(zf, "selected.npy") if meta.get("has_selected") else None
                n_sw = int(meta.get("n_state_weights", -1))
                state_weights = [_read_npy(zf, f"state_weights_{i}.npy") for i in range(n_sw)] if n_sw >= 0 else None
                if meta.get("has_state_fdr"):
                    if meta.get("state_fdr_aliases_global"):
                        state_qvalues = [q_vals]
                        state_evalues = [e_vals]
                        state_selected = [sel]
                    else:
                        n_st = max(n_sw, 0)
                        state_qvalues = [_read_npy(zf, f"state_qvalues_{i}.npy") for i in range(n_st)]
                        state_evalues = [_read_npy(zf, f"state_evalues_{i}.npy") for i in range(n_st)]
                        state_selected = [_read_npy(zf, f"state_selected_{i}.npy") for i in range(n_st)]
                else:
                    state_qvalues = state_evalues = state_selected = None

                gnames = list(meta["gene_names"])
                res = GRNResult(
                    weights=weights,
                    tf_names=list(meta["tf_names"]),
                    gene_names=gnames,
                    qvalues=q_vals,
                    evalues=e_vals,
                    selected=sel,
                    state_weights=state_weights,
                    state_names=list(meta["state_names"]) if meta.get("state_names") is not None else None,
                    state_qvalues=state_qvalues,
                    state_evalues=state_evalues,
                    state_selected=state_selected,
                    diagnostics=dict(meta.get("diagnostics") or {}),
                )
                res._model = model
                model.result_ = res
                model._tf_indices_ = _read_npy(zf, "tf_indices.npy")
                model._gene_to_idx_ = {g: i for i, g in enumerate(gnames)}
                model._active_idx_ = _read_npy(zf, "active_idx.npy")
                model._col_sd_ = _read_npy(zf, "col_sd.npy")
                model._active_ = _read_npy(zf, "active.npy")
                model._beta_std_ = _read_npy(zf, "beta_std.npy") if meta.get("has_beta_std") else None
                model._c_link_ = float(meta["c_link"])
                model._max_val_ = float(meta["max_val"])
                model._state_centroids_ = _read_npy(zf, "state_centroids.npy") if meta.get("has_state_centroids") else None
                model._A_cols_ = None
                model._A_tt_ = None
                return model
        except ValueError:
            raise
        except (OSError, zipfile.BadZipFile, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError, zlib.error, EOFError) as exc:
            raise ValueError(f"Invalid or corrupt NOMOS model archive: {in_path}") from exc


def fit(
    data,
    tf_names: Optional[Union[str, Sequence[Union[str, int]]]] = None,
    gene_names: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
    pseudotime: Optional[Union[str, np.ndarray]] = None,
    batch_key: Optional[str] = None,
    donor_key: Optional[str] = None,
    split_key: Optional[Union[str, np.ndarray]] = None,
    groupby: Optional[str] = None,
    perturbation_key: Optional[str] = None,
    control_label: Optional[str] = "control",
    prior: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    prior_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    compute_fdr: bool = True,
    fdr_alpha: float = 0.05,
    device: str = "auto",
    seed: int = 0,
    chunk_size: int = 8192,
    n_threads: Optional[int] = None,
) -> GRNResult:
    """Functional convenience wrapper around `Nomos(...).fit(...)`."""
    model = Nomos(device=device, seed=seed, chunk_size=chunk_size, n_threads=n_threads)
    return model.fit(
        data,
        tf_names=tf_names,
        gene_names=gene_names,
        layer=layer,
        pseudotime=pseudotime,
        batch_key=batch_key,
        donor_key=donor_key,
        split_key=split_key,
        groupby=groupby,
        perturbation_key=perturbation_key,
        control_label=control_label,
        prior=prior,
        prior_mask=prior_mask,
        compute_fdr=compute_fdr,
        fdr_alpha=fdr_alpha,
    )
