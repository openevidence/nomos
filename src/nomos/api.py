"""Public scikit-learn and AnnData interface for nomos."""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from ._evidence import conditional_ranks, qvalues, randomized_response
from ._measurement import _ActiveColumnView, apply_exposure_link, measure_expression, scan_active_columns
from ._response import infer_unified_grn


def _ensure_sliceable(X):
    if sparse.issparse(X):
        return X.tocsr() if not isinstance(X, (sparse.csr_matrix, sparse.csc_matrix)) else X
    if hasattr(X, "shape") and hasattr(X, "__getitem__") and not isinstance(X, np.ndarray):
        return X
    return np.asarray(X)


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
        gnames = list(map(str, data.var_names)) if gene_names is None else list(map(str, gene_names))
        return _ensure_sliceable(X), gnames
    if isinstance(data, pd.DataFrame):
        gnames = list(map(str, data.columns)) if gene_names is None else list(map(str, gene_names))
        return data.to_numpy(dtype=np.float64), gnames
    if layer is not None:
        raise ValueError("`layer` requires an AnnData object with `.layers`.")
    X = _ensure_sliceable(data)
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
    if isinstance(mat, pd.DataFrame) or (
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
        if isinstance(mat, torch.Tensor):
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
) -> np.ndarray:
    """Sign-preserving chromatin/motif prior fusion (never flips negative repressors under unsigned priors!)."""
    if prior_arr is None:
        return weights
    valid_m = np.ones(weights.shape, dtype=bool)
    valid_m[np.arange(len(tf_idx)), tf_idx] = False
    if mask_arr is not None:
        valid_m &= mask_arr
    w_v = weights[valid_m]
    p_v = prior_arr[valid_m]
    if w_v.size == 0:
        return weights
    w_rms = float(np.sqrt(np.mean(w_v * w_v)))
    p_rms = float(np.sqrt(np.mean(p_v * p_v)))
    if w_rms <= 1e-12 or p_rms <= 1e-12:
        # Never fabricate edges from all-zero expression data!
        return weights
    if float(np.min(prior_arr)) >= 0.0:
        # Unsigned non-negative chromatin/ATAC/motif binding prior: multiplicative magnitude boost preserving inferred sign!
        boost = 1.0 + (prior_arr / p_rms)
        out = weights * boost
    else:
        # Explicitly signed prior: combine where concordant or reweight cleanly
        out = weights + (w_rms / p_rms) * prior_arr
    if mask_arr is not None:
        out = np.where(mask_arr, out, 0.0)
    out[np.arange(len(tf_idx)), tf_idx] = 0.0
    return out


def _stream_linked_rates(
    x_view: _ActiveColumnView,
    c_link: float,
    max_val: float,
    device: torch.device,
    chunk_size: int = 8192,
):
    """Stream active-column expression matrix through fitted exposure link (preserving CSR sparsity when sparse)."""
    n, g = x_view.shape
    if n == 0 or g == 0:
        return np.empty((n, g), dtype=np.float64)
    if sparse.issparse(x_view.base):
        sub_csr = x_view.base.tocsr() if not sparse.isspmatrix_csr(x_view.base) else x_view.base
        if not x_view.is_identity:
            sub_csr = sub_csr[:, x_view.active_idx].tocsr()
        else:
            sub_csr = sub_csr.copy()
        sub_csr.eliminate_zeros()
        dat = np.asarray(sub_csr.data, dtype=np.float64)
        if c_link > 0.0 and max_val > 0.0 and dat.size > 0:
            u = np.clip(np.abs(dat) / float(max_val), 0.0, 1.0)
            dat = np.sign(dat) * (np.exp(-c_link * (1.0 - u)) * np.expm1(-c_link * u) / math.expm1(-c_link))
        return sparse.csr_matrix((dat, sub_csr.indices.copy(), sub_csr.indptr.copy()), shape=(n, g))
    out_dt = np.float32 if (n * g) > 8_000_000 else np.float64
    out = np.empty((n, g), dtype=out_dt)
    rb = max(256, int(chunk_size))
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        blk = x_view.gpu_chunk_f64(i0, i1, device)
        prof = apply_exposure_link(blk, c_link, max_val)
        out[i0:i1] = prof.to(torch.float32 if out_dt == np.float32 else torch.float64).cpu().numpy()
        del blk, prof
    return out


@dataclass
class GRNResult:
    """Container for signed GRN weights, deterministic e-BH q-values/e-values, and state regulons."""

    weights: np.ndarray
    tf_names: List[str]
    gene_names: List[str]
    qvalues: Optional[np.ndarray] = None
    evalues: Optional[np.ndarray] = None
    selected: Optional[np.ndarray] = None
    state_weights: Optional[List[np.ndarray]] = None
    state_names: Optional[List[str]] = None
    diagnostics: Optional[Dict[str, object]] = None
    _model: Optional["Nomos"] = field(default=None, repr=False, compare=False)

    @property
    def significant(self) -> Optional[np.ndarray]:
        """Alias for `selected` boolean FDR mask."""
        return self.selected

    def simulate_perturbation(
        self,
        perturbations: Dict[str, float],
        state: Optional[Union[int, str]] = None,
        n_steps: Optional[int] = None,
        as_series: bool = True,
    ):
        """Delegate counterfactual perturbation simulation to the fitted `Nomos` model."""
        if self._model is None:
            raise RuntimeError("No fitted `Nomos` model attached to this `GRNResult`.")
        return self._model.simulate_perturbation(perturbations, state=state, n_steps=n_steps, as_series=as_series)

    def cell_activity(self, data, layer: Optional[str] = None, as_dataframe: bool = True):
        """Delegate out-of-sample cell regulon activity scoring to the fitted `Nomos` model."""
        if self._model is None:
            raise RuntimeError("No fitted `Nomos` model attached to this `GRNResult`.")
        return self._model.cell_activity(data, layer=layer, as_dataframe=as_dataframe)

    def regulons(self, fdr: Optional[float] = 0.05, top_k: Optional[int] = None) -> pd.DataFrame:
        """Return a tidy directed TF -> Target table sorted by absolute regulatory strength."""
        if fdr is not None and self.qvalues is None:
            raise ValueError(
                "FDR filtering requested (fdr is not None), but this result was fit with compute_fdr=False. "
                "Pass fdr=None or re-fit with compute_fdr=True."
            )
        W = np.asarray(self.weights)
        mask = W != 0.0
        g_map = {g: i for i, g in enumerate(self.gene_names)}
        for ti, tname in enumerate(self.tf_names):
            gi = g_map.get(tname)
            if gi is not None:
                mask[ti, gi] = False
        if fdr is not None and self.qvalues is not None:
            mask &= np.asarray(self.qvalues) <= float(fdr)

        rs, cs = np.nonzero(mask)
        if rs.size == 0:
            return pd.DataFrame(columns=["tf", "target", "weight", "abs_weight", "qvalue", "evalue", "selected"])

        w_vals = W[rs, cs].astype(np.float64, copy=False)
        abs_w = np.abs(w_vals)
        if top_k is not None and int(top_k) < abs_w.size:
            k = max(int(top_k), 0)
            if k == 0:
                return pd.DataFrame(columns=["tf", "target", "weight", "abs_weight", "qvalue", "evalue", "selected"])
            part = np.argpartition(-abs_w, k - 1)[:k]
            order = part[np.argsort(-abs_w[part], kind="mergesort")]
        else:
            order = np.argsort(-abs_w, kind="mergesort")

        rs, cs = rs[order], cs[order]
        w_vals, abs_w = w_vals[order], abs_w[order]
        tf_arr = np.asarray(self.tf_names, dtype=object)[rs]
        gn_arr = np.asarray(self.gene_names, dtype=object)[cs]
        q_vals = np.asarray(self.qvalues)[rs, cs].astype(np.float64, copy=False) if self.qvalues is not None else np.full(rs.size, np.nan)
        e_vals = np.asarray(self.evalues)[rs, cs].astype(np.float64, copy=False) if self.evalues is not None else np.full(rs.size, np.nan)
        s_vals = np.asarray(self.selected, dtype=bool)[rs, cs] if self.selected is not None else np.zeros(rs.size, dtype=bool)
        return pd.DataFrame({
            "tf": tf_arr,
            "target": gn_arr,
            "weight": w_vals,
            "abs_weight": abs_w,
            "qvalue": q_vals,
            "evalue": e_vals,
            "selected": s_vals,
        })

    def cell_state_regulons(self, state: Union[int, str] = 0) -> pd.DataFrame:
        """Return the cell-state-specific regulatory matrix for a state index or `groupby` label."""
        if not self.state_weights:
            raise ValueError("No cell-state regulatory matrices stored.")
        if isinstance(state, str):
            if not self.state_names or state not in self.state_names:
                raise KeyError(f"State label {state!r} not found (available: {self.state_names}).")
            idx = self.state_names.index(state)
        else:
            idx = int(state)
        return pd.DataFrame(self.state_weights[idx], index=self.tf_names, columns=self.gene_names)

    def to_anndata(self, adata, key: str = "nomos") -> None:
        """Attach inferred global weights, qvalues, evalues, state names, and diagnostics to `adata.uns[key]`."""
        adata.uns[key] = {
            "weights": self.weights,
            "tf_names": list(self.tf_names),
            "gene_names": list(self.gene_names),
            "qvalues": self.qvalues,
            "evalues": self.evalues,
            "selected": self.selected,
            "state_names": list(self.state_names) if self.state_names is not None else None,
            "diagnostics": dict(self.diagnostics or {}),
        }



class Nomos:
    """Zero-tuning Gene Regulatory Network inference engine (deterministic closed-form observational & perturbation inference).

    Observational e-BH q-values test conditional association under stated identifiability assumptions
    (absent rotational-twin unmeasured confounders); supply ``perturbation_key`` for interventional evidence.
    Inference is fully deterministic (``seed`` is validated and retained for API compatibility with zero seed variance).
    """

    def __init__(self, device: str = "auto", seed: int = 42, chunk_size: int = 8192):
        self.device = device
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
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
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    @torch.no_grad()
    def fit(
        self,
        data,
        tf_names: Optional[Sequence[Union[str, int]]] = None,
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

        if tf_names is None:
            if G > 4096:
                raise ValueError(
                    f"tf_names=None treats all G={G} genes as candidate regulators. "
                    "Pass an explicit list of transcription factors via `tf_names=...` for panels with G > 4,096."
                )
            tf_idx = np.arange(G, dtype=np.int64)
            t_names = list(gnames)
        else:
            tf_idx_list, t_names = [], []
            seen_tf: set[int] = set()
            for t in tf_names:
                if isinstance(t, (bool, np.bool_)):
                    raise TypeError("tf_names entries must be gene names (str) or integer column indices, not bool.")
                if isinstance(t, (int, np.integer)):
                    ti = int(t)
                    if 0 <= ti < G and ti not in seen_tf:
                        seen_tf.add(ti)
                        tf_idx_list.append(ti)
                        t_names.append(gnames[ti])
                elif str(t) in gene_to_idx:
                    ti = gene_to_idx[str(t)]
                    if ti not in seen_tf:
                        seen_tf.add(ti)
                        tf_idx_list.append(ti)
                        t_names.append(str(t))
            if not tf_idx_list:
                raise ValueError("None of the supplied tf_names matched the expression matrix genes.")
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
                "`pseudotime` is deprecated and unused in nomos v2.2.0 (directionality is inferred directly).",
                UserWarning,
                stacklevel=2,
            )
        if split_key is not None:
            _extract_obs_labels(data, split_key, N, "split_key")
            warnings.warn(
                "`split_key` is deprecated and unused in nomos v2.2.0 (e-values are deterministic without sample splitting).",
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

        control = np.ones(N, dtype=bool)
        if pert_arr is not None:
            ctrl_str = str(control_label if control_label is not None else "control")
            control = pert_arr == ctrl_str
            if not np.any(control):
                raise ValueError(f"No control observations matched control_label={ctrl_str!r}.")

        if pert_arr is not None and not np.all(control):
            ctrl_idx = np.where(control)[0]
            X_obs = X[ctrl_idx]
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
        if mask_arr is not None:
            included &= mask_arr

        c_link, max_val, dim = 0.0, 0.0, max(1, n_obs - 1)
        diag_resp = {"K_conf": 0, "f_mp": 1.0, "f_raw": 1.0, "f_bio": 1.0, "f_eff": 1.0, "nu_h": 2.0, "nu_mp": 2.0}
        e_vals: Optional[np.ndarray] = None
        profile_sub_full = np.zeros((min(n_obs, 1), G), dtype=np.float64)

        if g_act >= 2 and len(tf_act_cols) >= 1:
            x_act_view = _ActiveColumnView(X_obs, active_idx)
            n_batches_obs = int(len(np.unique(batch_obs)))
            z_sq, z_lg, profile_sub_act, e_rel, scale_act, dim, c_link, max_val, fdr_bundle = measure_expression(
                x_act_view, batch_obs, dev, chunk_size=self.chunk_size, compute_fdr=compute_fdr, tf_idx=tf_act_cols
            )
            mask_act = mask_arr[np.ix_(tf_act_rows, active_idx)] if mask_arr is not None else None
            tf_act_t = torch.as_tensor(tf_act_cols, dtype=torch.long, device=dev)
            w_act, beta_act, diag_resp = infer_unified_grn(
                z_sq, z_lg, profile_sub_act, e_rel, scale_act, dim, n_obs, tf_act_t,
                prior_mask=mask_act,
                n_eff=(dim if n_batches_obs > 1 else None),
            )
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
                for p0 in range(0, nnz_c, 16_000_000):
                    p1 = min(nnz_c, p0 + 16_000_000)
                    cd = np.asarray(c_raw[p0:p1], dtype=np.float64)
                    ci = c_idx[p0:p1]
                    sd_s1_np += np.bincount(ci, weights=cd, minlength=g_act)
                    sd_s2_np += np.bincount(ci, weights=cd * cd, minlength=g_act)
                n_inv = 1.0 / float(max(n_obs, 1))
                sd_mu_np = sd_s1_np * n_inv
                col_sd_full[active_idx] = np.sqrt(np.maximum(sd_s2_np * n_inv - sd_mu_np * sd_mu_np, 0.0))
                del sd_s1_np, sd_s2_np, sd_mu_np
            else:
                rb_sd = max(256, min(int(self.chunk_size), max(512, (8 * 1024 * 1024) // max(g_act, 1))))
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

            ps_dt = np.float32 if (int(profile_sub_act.shape[0]) * G) > 20_000_000 else np.float64
            profile_sub_full = np.zeros((profile_sub_act.shape[0], G), dtype=ps_dt)
            profile_sub_full[:, active_idx] = profile_sub_act.cpu().numpy().astype(ps_dt, copy=False)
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

        weights = _apply_prior_sign_safe(weights, prior_arr, mask_arr, tf_idx)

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
                        rate_all_act, batch_arr, control, pert_arr, tf_c_all, [t_names[i] for i in tf_r_all], float(fdr_alpha), compute_fdr=compute_fdr
                    )
                    del rate_all_act

                    # Batch-stratified control mean and variance in native input coordinates
                    u_batches, batch_ids = np.unique(batch_arr, return_inverse=True)
                    n_b = len(u_batches)
                    c_sum = np.zeros((n_b, G), dtype=np.float64)
                    c_sq = np.zeros((n_b, G), dtype=np.float64)
                    c_cnt = np.zeros(n_b, dtype=np.int64)
                    ctrl_rows = np.where(control)[0]
                    rb_p = max(256, int(self.chunk_size))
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

                    w_inc = weights[included]
                    w_ref_rms = max(float(np.sqrt(np.mean(w_inc * w_inc))) if w_inc.size > 0 else 1.0, 1.0)
                    measured_pert_rows = np.zeros(T, dtype=bool)

                    for loc_k, r_i in enumerate(tf_r_all):
                        trt_rows = np.where((pert_arr == t_names[r_i]) & ~control)[0]
                        if len(trt_rows) > 0 and avail_act[loc_k]:
                            if rel_pert_act[loc_k] > 0:
                                eff_full = np.zeros(G, dtype=np.float64)
                                eff_full[act_all] = obs_eff_act[loc_k]
                                row_m = included[r_i]
                                eff_rms = float(np.sqrt(np.mean(eff_full[row_m] ** 2))) if np.any(row_m) else 0.0
                                if eff_rms > 1e-12:
                                    scaled_eff = eff_full * ((w_ref_rms / eff_rms) * (1.0 + rel_pert_act[loc_k]))
                                    weights[r_i] = (1.0 - rel_pert_act[loc_k]) * weights[r_i] + rel_pert_act[loc_k] * scaled_eff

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
                                bt_b = np.asarray(view_full_x.gather_dense(r_tb), dtype=np.float64)
                                m_tb = bt_b.mean(axis=0)
                                v_cb_src = float(c_var[b_id, src_c])
                                v_tb_src = float(bt_b[:, src_c].var(ddof=1)) if len(r_tb) >= 2 else v_cb_src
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
                                    measured_pert_rows[r_i] = True

                            if compute_fdr and e_vals is not None:
                                ep_row = np.zeros(G, dtype=np.float64)
                                ep_row[act_all] = e_pert_act[loc_k]
                                e_vals[r_i] = 0.5 * (e_vals[r_i] + ep_row)

                    if np.any(measured_pert_rows) and T > 1:
                        m_idx = np.where(measured_pert_rows)[0]
                        m_src_cols = tf_idx[m_idx]
                        sd_m = sd_safe[m_src_cols]
                        if mask_arr is not None:
                            beta_std = np.where(mask_arr, beta_std, 0.0)
                        m_tt_nat = beta_std[np.ix_(m_idx, m_src_cols)] * (sd_m[None, :] / sd_m[:, None])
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
            e_vals[~included] = 0.0
            q_vals = qvalues(e_vals, included)
            sel = q_vals <= float(fdr_alpha)

        state_weights: List[np.ndarray] = [weights.astype(np.float32)]
        state_names: List[str] = ["global"]
        centroids_list: List[np.ndarray] = []
        if group_arr is not None:
            state_weights, state_names = [], []
            for gl in np.unique(group_arr):
                g_mask = group_arr == gl
                ng = int(g_mask.sum())
                if ng < 4:
                    state_weights.append(np.zeros_like(weights, dtype=np.float32))
                    centroids_list.append(np.zeros(G, dtype=np.float64))
                else:
                    g_idx = np.where(g_mask)[0]
                    Xg_sub = X[g_idx]
                    act_g = scan_active_columns(Xg_sub, dev, chunk_size=self.chunk_size)
                    wg_full = np.zeros((T, G), dtype=np.float64)
                    cent_full = np.zeros(G, dtype=np.float64)
                    if len(act_g) >= 2:
                        o2ag = np.full(G, -1, dtype=np.int64); o2ag[act_g] = np.arange(len(act_g), dtype=np.int64)
                        tfm_g = o2ag[tf_idx] >= 0
                        tfr_g = np.where(tfm_g)[0]; tfc_g = o2ag[tf_idx[tfm_g]]
                        if len(tfc_g) >= 1:
                            vg = _ActiveColumnView(Xg_sub, act_g)
                            batch_g = batch_arr[g_mask]
                            n_batches_g = int(len(np.unique(batch_g)))
                            zg_sq, zg_lg, pg_sub, eg, scg, dg, _, _, _ = measure_expression(
                                vg, batch_g, dev, chunk_size=self.chunk_size, compute_fdr=False
                            )
                            mg_act = mask_arr[np.ix_(tfr_g, act_g)] if mask_arr is not None else None
                            wg_act, _, _ = infer_unified_grn(
                                zg_sq, zg_lg, pg_sub, eg, scg, dg, ng, torch.as_tensor(tfc_g, dtype=torch.long, device=dev),
                                prior_mask=mg_act,
                                n_eff=(dg if n_batches_g > 1 else None),
                            )
                            wg_full[np.ix_(tfr_g, act_g)] = wg_act
                            cent_full[act_g] = pg_sub.mean(dim=0).cpu().numpy()
                    wg_full = _apply_prior_sign_safe(wg_full, prior_arr, mask_arr, tf_idx)
                    state_weights.append(wg_full.astype(np.float32))
                    centroids_list.append(cent_full)
                state_names.append(str(gl))
        else:
            centroids_list.append(profile_sub_full.mean(axis=0))

        res = GRNResult(
            weights=np.asarray(weights, dtype=np.float64),
            tf_names=t_names,
            gene_names=gnames,
            qvalues=q_vals,
            evalues=e_vals,
            selected=sel,
            state_weights=state_weights,
            state_names=state_names,
            diagnostics={
                **diag_resp,
                "c_link": round(float(c_link), 6),
                "dim": int(dim),
                "M_states": len(state_names),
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
        if self.result_ is None:
            raise RuntimeError("Call fit() before simulate_perturbation().")
        W_override = self.result_.cell_state_regulons(state).to_numpy(dtype=np.float64) if state is not None else None
        A_cols, A_tt = self._prep_propagator(W_override=W_override)
        G, T = A_cols.shape
        tf_idx = self._tf_indices_
        tf_map = {int(g): pos for pos, g in enumerate(tf_idx)}
        idx_deltas = {
            (int(k) if isinstance(k, (int, np.integer)) else self._gene_to_idx_[str(k)]): float(v)
            for k, v in deltas.items()
        }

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
        elif isinstance(data, pd.DataFrame):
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
        obs_names = list(data.obs_names) if hasattr(data, "obs_names") else (list(data.index) if isinstance(data.index if hasattr(data, "index") else None, pd.Index) else None)
        return X, obs_names

    @torch.no_grad()
    def cell_activity(self, data, layer: Optional[str] = None, as_dataframe: bool = True) -> Union[pd.DataFrame, np.ndarray]:
        """Compute per-cell regulator activity scores strictly over fitted active columns."""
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
        q_view = _ActiveColumnView(X, act_idx)
        W_act = self.result_.weights[:, act_idx].astype(np.float64)
        W_norm = W_act / np.maximum(np.linalg.norm(W_act, axis=1, keepdims=True), 1e-8)
        W_t = torch.as_tensor(W_norm.T, dtype=torch.float64, device=dev)

        out = np.empty((n_q, T), dtype=np.float32)
        rb = max(256, int(self.chunk_size))
        for i0 in range(0, n_q, rb):
            i1 = min(n_q, i0 + rb)
            blk = q_view.gpu_chunk_f64(i0, i1, dev)
            prof = apply_exposure_link(blk, self._c_link_, self._max_val_)
            tot = prof.abs().sort(dim=1).values.sum(dim=1)
            rates = prof / torch.where(tot > 0, tot, 1.0)[:, None]
            z_q = rates.sign() * torch.log1p(float(g_act) * rates.abs())
            out[i0:i1] = (z_q @ W_t).cpu().numpy().astype(np.float32)
            del blk, prof, rates, z_q
        return pd.DataFrame(out, index=obs_names, columns=self.result_.tf_names) if as_dataframe else out

    @torch.no_grad()
    def assign_states(self, data, layer: Optional[str] = None) -> pd.Series:
        """Assign query cells to the nearest fitted cell-state centroid."""
        if self.result_ is None:
            raise RuntimeError("Call fit() before assign_states().")
        X, obs_names = self._align_query_data(data, layer=layer)
        n_q = int(X.shape[0])
        names = self.result_.state_names or ["global"]
        if len(names) <= 1 or self._state_centroids_ is None:
            return pd.Series([names[0]] * n_q, index=obs_names, name="nomos_state")
        dev = self._resolve_device()
        act_idx = getattr(self, "_active_idx_", np.arange(int(X.shape[1]), dtype=np.int64))
        cents = self._state_centroids_[:, act_idx]
        c_nrm = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        c_t = torch.as_tensor(c_nrm.T, dtype=torch.float64, device=dev)
        q_view = _ActiveColumnView(X, act_idx)
        labels = []
        rb = max(256, int(self.chunk_size))
        for i0 in range(0, n_q, rb):
            i1 = min(n_q, i0 + rb)
            blk = q_view.gpu_chunk_f64(i0, i1, dev)
            prof = apply_exposure_link(blk, self._c_link_, self._max_val_)
            best = torch.argmax(prof @ c_t, dim=1).cpu().numpy()
            labels.extend(names[int(k)] for k in best)
            del blk, prof
        return pd.Series(labels, index=obs_names, name="nomos_state")


def fit(
    data,
    tf_names: Optional[Sequence[Union[str, int]]] = None,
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
) -> GRNResult:
    """Functional convenience wrapper around `Nomos(...).fit(...)`."""
    model = Nomos(device=device, seed=seed, chunk_size=chunk_size)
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
