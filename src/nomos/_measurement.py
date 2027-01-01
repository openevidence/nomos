"""Streaming compositional exposure link, Fano-IRLS reference de-closure, and EIV reliability."""
from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.stats import chi2 as _sp_chi2
from typing import TYPE_CHECKING

from ._backend import CPU, is_native, is_native_cuda, ops_for, work_dtype

if TYPE_CHECKING:
    import torch


def _gpu_csr_nnz_budget(device: torch.device) -> int:
    """Device-VRAM-aware GPU CSR cache budget: <= 35M nnz on <= 32 GiB GPUs (e.g. L4), up to 400M nnz on >= 48 GiB H100/H200."""
    torch = ops_for(device)
    if device.type != "cuda":
        return 0
    try:
        free_b, tot_b = torch.cuda.mem_get_info(device)
        if tot_b >= (48 * 1024 ** 3):
            return max(35_000_000, min(400_000_000, int(free_b // 128)))
    except Exception:
        pass
    return 35_000_000


def _floating_storage(dtype: np.dtype, device) -> torch.dtype:
    """Use FP32 storage only when it represents every value of dtype losslessly."""
    torch = ops_for(device)
    return torch.float32 if np.can_cast(dtype, np.float32, casting="safe") else torch.float64


def _is_csr(x) -> bool:
    """True for both legacy scipy.sparse.csr_matrix and modern scipy.sparse.csr_array."""
    return sparse.issparse(x) and getattr(x, "format", None) == "csr"


def _is_csr_or_csc(x) -> bool:
    """True for both legacy CSR/CSC matrices and modern CSR/CSC arrays."""
    return sparse.issparse(x) and getattr(x, "format", None) in ("csr", "csc")


class _RowSubsetView:
    """Lazy row-subset view over disk-backed arrays (h5py.Dataset, AnnData CSRDataset/CSCDataset) without full RAM materialization."""

    def __init__(self, base, row_idx: np.ndarray, max_read_rows: int = 4096):
        self.base = base
        self.row_idx = np.asarray(row_idx, dtype=np.int64)
        self.shape = (int(len(self.row_idx)), int(base.shape[1]))
        self.dtype = getattr(base, "dtype", np.dtype(np.float64))
        self._max_read_rows = max(1, int(max_read_rows))

    def _read_by_runs(self, sorted_rows: np.ndarray):
        """Contiguous-slice fallback for backed stores that reject fancy integer indexing."""
        if sorted_rows.size == 0:
            return np.empty((0, self.shape[1]), dtype=self.dtype)
        splits = np.flatnonzero(np.diff(sorted_rows) != 1) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [sorted_rows.size]))
        parts = []
        lim = self._max_read_rows
        for a, b in zip(starts, ends):
            r_lo, r_hi = int(sorted_rows[a]), int(sorted_rows[b - 1]) + 1
            for s0 in range(r_lo, r_hi, lim):
                parts.append(self.base[s0 : min(r_hi, s0 + lim)])
        if len(parts) == 1:
            return parts[0]
        if any(sparse.issparse(p) for p in parts):
            return sparse.vstack(
                [p if sparse.issparse(p) else sparse.csr_matrix(p) for p in parts],
                format="csr",
            )
        return np.vstack([np.asarray(p) for p in parts])

    def _read_increasing(self, rows: np.ndarray):
        n_r = int(rows.size)
        if n_r == 0:
            return np.empty((0, self.shape[1]), dtype=self.dtype)
        lim = self._max_read_rows
        if n_r > lim:
            parts = [self._read_increasing(rows[s0 : min(n_r, s0 + lim)]) for s0 in range(0, n_r, lim)]
            if any(sparse.issparse(p) for p in parts):
                return sparse.vstack(
                    [p if sparse.issparse(p) else sparse.csr_matrix(p) for p in parts],
                    format="csr",
                )
            return np.vstack([np.asarray(p) for p in parts])
        if n_r == 1:
            r0 = int(rows[0])
            return self.base[r0 : r0 + 1]
        if int(rows[-1]) - int(rows[0]) + 1 == n_r:
            return self.base[int(rows[0]) : int(rows[-1]) + 1]
        try:
            return self.base[rows]
        except (TypeError, NotImplementedError):
            return self._read_by_runs(rows)

    def _read_rows(self, rows: np.ndarray):
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return np.empty((0, self.shape[1]), dtype=self.dtype)
        if rows.size == 1 or bool(np.all(np.diff(rows) > 0)):
            return self._read_increasing(rows)
        order = np.argsort(rows, kind="mergesort")
        s_rows = rows[order]
        uniq, inv = np.unique(s_rows, return_inverse=True)
        sub = self._read_increasing(uniq)
        inv_orig = np.empty_like(order)
        inv_orig[order] = inv
        if sparse.issparse(sub):
            return sub[inv_orig]
        arr = np.asarray(sub)
        return np.ascontiguousarray(arr[inv_orig])

    def _select_row_indices(self, r_key):
        if isinstance(r_key, slice):
            return self.row_idx[r_key], False
        if isinstance(r_key, (int, np.integer)):
            idx_i = int(r_key)
            if idx_i < 0:
                idx_i += self.shape[0]
            if idx_i < 0 or idx_i >= self.shape[0]:
                raise IndexError(f"Row index {r_key} out of bounds for axis 0 with size {self.shape[0]}")
            return np.array([self.row_idx[idx_i]], dtype=np.int64), True
        arr_k = np.asarray(r_key)
        if arr_k.dtype == np.bool_:
            if arr_k.ndim != 1 or arr_k.shape[0] != self.shape[0]:
                raise IndexError(
                    f"Boolean mask length {arr_k.shape} does not match axis 0 size ({self.shape[0]},)"
                )
            return self.row_idx[arr_k], False
        if arr_k.ndim == 0:
            return self._select_row_indices(int(arr_k))
        return self.row_idx[arr_k.astype(np.int64, copy=False)], False

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            r_key, c_key = key
            rows, is_scalar = self._select_row_indices(r_key)
            sub = self._read_rows(rows)
            if is_scalar:
                return sub[0, c_key] if sparse.issparse(sub) else np.asarray(sub)[0, c_key]
            return sub[:, c_key]
        rows, is_scalar = self._select_row_indices(key)
        sub = self._read_rows(rows)
        if is_scalar:
            return sub[0] if sparse.issparse(sub) else np.asarray(sub)[0]
        return sub


class _ActiveColumnView:
    """Zero-copy active-column view over ndarray, scipy sparse CSR/CSC (matrix or array), or backed AnnData/h5py with bounded lossless GPU cache."""

    def __init__(self, base, active_idx: np.ndarray):
        self.base = base.tocsr() if (sparse.issparse(base) and not _is_csr(base)) else base
        self.active_idx = np.asarray(active_idx, dtype=np.int64)
        self.n_orig_cols = int(base.shape[1])
        self.is_identity = (len(self.active_idx) == self.n_orig_cols) and np.array_equal(
            self.active_idx, np.arange(self.n_orig_cols, dtype=np.int64)
        )
        self.shape = (int(base.shape[0]), int(len(self.active_idx)))
        self._gpu_csr_cache = None
        self._gpu_dense_cache = None
        self._gpu_dense_spill = None
        self._cache_attempted = False
        self._csr_remap = None

        if _is_csr(self.base):
            b = self.base
            if not b.has_canonical_format:
                b = b.copy()
                b.sum_duplicates()
                self.base = b
            if self.is_identity:
                self._csr_indptr = b.indptr
                self._csr_indices = b.indices
                self._csr_data = b.data
            elif int(b.nnz) <= 25_000_000:
                remap = np.full(self.n_orig_cols, -1, dtype=np.int32)
                remap[self.active_idx] = np.arange(len(self.active_idx), dtype=np.int32)
                mapped = remap[b.indices]
                keep = mapped >= 0
                if np.all(keep):
                    self._csr_indptr = b.indptr
                    self._csr_indices = mapped
                    self._csr_data = b.data
                else:
                    n_r = self.shape[0]
                    row_lens = np.diff(b.indptr)
                    r_ids = np.repeat(np.arange(n_r, dtype=np.int32), row_lens)[keep]
                    rcnt = np.bincount(r_ids, minlength=n_r)
                    indptr_new = np.empty(n_r + 1, dtype=np.int64)
                    indptr_new[0] = 0
                    np.cumsum(rcnt, out=indptr_new[1:])
                    self._csr_indptr = indptr_new
                    self._csr_indices = np.ascontiguousarray(mapped[keep], dtype=np.int32)
                    self._csr_data = np.ascontiguousarray(b.data[keep])
            else:
                # Large CSR (>25M nnz) with inactive columns: zero-copy chunk-only remap (zero full-matrix host duplication)
                remap = np.full(self.n_orig_cols, -1, dtype=np.int32)
                remap[self.active_idx] = np.arange(len(self.active_idx), dtype=np.int32)
                self._csr_remap = remap
                self._csr_indptr = None
                self._csr_indices = None
                self._csr_data = None
        else:
            self._csr_indptr = None
            self._csr_indices = None
            self._csr_data = None

    def clear_gpu_cache(self) -> None:
        self._gpu_csr_cache = None
        self._gpu_dense_cache = None
        self._gpu_dense_spill = None
        self._cache_attempted = False

    def _try_cache_dense(self, device: torch.device, capacity_bytes: int = 384 * 1024 * 1024) -> None:
        torch = ops_for(device)
        self._cache_attempted = True
        n, g = self.shape
        if device.type != "cuda" or not isinstance(self.base, np.ndarray) or n == 0 or g == 0 or n * g > capacity_bytes:
            return
        dt_st = _floating_storage(self.base.dtype, device)
        width = dt_st.itemsize
        if n * g * width <= capacity_bytes:
            self._gpu_dense_cache = torch.as_tensor(self.slice_dense(0, n), dtype=dt_st, device=device)
            return
        # Lossless uint8 + verbatim exception spill (e.g., BMMC 69k x 4k integer counts in ~280 MiB VRAM!)
        data = torch.empty((n, g), dtype=torch.uint8, device=device)
        offsets, values = [], []
        spare = capacity_bytes - n * g
        rows = max(1, capacity_bytes // max(width * g * 4, 1))
        for i0 in range(0, n, rows):
            i1 = min(n, i0 + rows)
            x = torch.as_tensor(self.slice_dense(i0, i1), dtype=dt_st, device=device)
            data[i0:i1].copy_(x.clamp(0, 255))
            bad = (x != data[i0:i1]) | ((x == 0) & x.signbit())
            nbad = int(bad.sum().item())
            spare -= nbad * (width + 8)
            if spare < 0:
                del data, offsets, values, x, bad
                return
            if nbad > 0:
                pos = bad.flatten().nonzero().flatten()
                offsets.append((pos + i0 * g).cpu().numpy())
                values.append(x.flatten()[pos])
            del x, bad
        self._gpu_dense_cache = data
        if offsets:
            self._gpu_dense_spill = (np.concatenate(offsets), torch.cat(values))

    def slice_dense(self, i0: int, i1: int) -> np.ndarray:
        if self._csr_indptr is not None:
            p0, p1 = int(self._csr_indptr[i0]), int(self._csr_indptr[i1])
            sub = sparse.csr_matrix(
                (self._csr_data[p0:p1], self._csr_indices[p0:p1], self._csr_indptr[i0 : i1 + 1] - p0),
                shape=(i1 - i0, self.shape[1]),
            )
            return sub.toarray()
        sub = self.base[i0:i1]
        if sparse.issparse(sub):
            if not self.is_identity:
                sub = sub[:, self.active_idx]
            return np.ascontiguousarray(sub.toarray())
        arr = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
        return np.ascontiguousarray(arr if self.is_identity else arr[:, self.active_idx])

    def gather_dense(self, idx: np.ndarray) -> np.ndarray:
        idx_arr = np.asarray(idx, dtype=np.int64)
        if idx_arr.size == 0:
            dt = getattr(self.base, "dtype", np.dtype(np.float64))
            return np.empty((0, self.shape[1]), dtype=dt)
        if isinstance(self.base, np.ndarray):
            arr = self.base[idx_arr]
            return np.ascontiguousarray(arr if self.is_identity else arr[:, self.active_idx])
        if sparse.issparse(self.base):
            sub = self.base[idx_arr]
            if not self.is_identity:
                sub = sub[:, self.active_idx]
            return np.ascontiguousarray(sub.toarray())
        order = np.argsort(idx_arr, kind="mergesort")
        s_idx = idx_arr[order]
        uniq, inv = np.unique(s_idx, return_inverse=True)
        lim = getattr(self.base, "_max_read_rows", 4096)
        parts = []
        for s0 in range(0, len(uniq), lim):
            u_sl = uniq[s0 : min(len(uniq), s0 + lim)]
            if len(u_sl) == 1:
                sub = self.base[int(u_sl[0]) : int(u_sl[0]) + 1]
            elif int(u_sl[-1]) - int(u_sl[0]) + 1 == len(u_sl):
                sub = self.base[int(u_sl[0]) : int(u_sl[-1]) + 1]
            else:
                try:
                    sub = self.base[u_sl]
                except (TypeError, NotImplementedError):
                    sub = _RowSubsetView(self.base, u_sl, max_read_rows=lim)[:]
            if sparse.issparse(sub):
                if not self.is_identity:
                    sub = sub[:, self.active_idx]
                parts.append(sub.toarray())
            else:
                a_p = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
                parts.append(a_p if self.is_identity else a_p[:, self.active_idx])
        arr = parts[0] if len(parts) == 1 else np.vstack(parts)
        out = np.empty((len(idx_arr), self.shape[1]), dtype=arr.dtype)
        out[order] = arr[inv]
        return np.ascontiguousarray(out)

    def gpu_chunk(self, i0: int, i1: int, device: torch.device, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        torch = ops_for(device)
        if dtype is None:
            dtype = torch.float64
        m_rows = i1 - i0
        g_cols = self.shape[1]
        if m_rows <= 0 or g_cols == 0:
            return torch.zeros((max(m_rows, 0), g_cols), dtype=dtype, device=device)
        if device.type == "cuda" and self._csr_indptr is not None:
            nnz_tot = int(self._csr_data.size)
            dt_st = _floating_storage(self._csr_data.dtype, device)
            # Bounded GPU CSR cache (<= 35M nnz -> <= ~280 MiB VRAM); larger CSR streams zero-copy by chunk!
            if self._gpu_csr_cache is None and nnz_tot <= _gpu_csr_nnz_budget(device):
                self._gpu_csr_cache = (
                    torch.as_tensor(self._csr_indices, dtype=torch.int32, device=device),
                    torch.as_tensor(self._csr_data, dtype=dt_st, device=device),
                )
            p0, p1 = int(self._csr_indptr[i0]), int(self._csr_indptr[i1])
            if p1 == p0:
                return torch.zeros((m_rows, g_cols), dtype=dtype, device=device)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, message=".*Sparse.*")
                crow = torch.as_tensor(np.asarray(self._csr_indptr[i0 : i1 + 1] - p0, dtype=np.int32), dtype=torch.int32, device=device)
                if self._gpu_csr_cache is not None:
                    col = self._gpu_csr_cache[0][p0:p1]
                    vals = self._gpu_csr_cache[1][p0:p1].to(dtype)
                else:
                    col = torch.as_tensor(self._csr_indices[p0:p1], dtype=torch.int32, device=device)
                    vals = torch.as_tensor(self._csr_data[p0:p1], dtype=dt_st, device=device).to(dtype)
                return torch.sparse_csr_tensor(crow, col, vals, size=(m_rows, g_cols), dtype=dtype, device=device).to_dense()
        if device.type == "cuda" and self._csr_remap is not None:
            b = self.base
            p0, p1 = int(b.indptr[i0]), int(b.indptr[i1])
            if p1 == p0:
                return torch.zeros((m_rows, g_cols), dtype=dtype, device=device)
            mapped = self._csr_remap[b.indices[p0:p1]]
            keep = mapped >= 0
            if not np.any(keep):
                return torch.zeros((m_rows, g_cols), dtype=dtype, device=device)
            dt_st = _floating_storage(b.data.dtype, device)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, message=".*Sparse.*")
                if np.all(keep):
                    crow = torch.as_tensor(np.asarray(b.indptr[i0 : i1 + 1] - p0, dtype=np.int32), dtype=torch.int32, device=device)
                    col = torch.as_tensor(mapped, dtype=torch.int32, device=device)
                    vals = torch.as_tensor(b.data[p0:p1], dtype=dt_st, device=device).to(dtype)
                else:
                    row_lens = np.diff(b.indptr[i0 : i1 + 1])
                    r_ids = np.repeat(np.arange(m_rows, dtype=np.int32), row_lens)[keep]
                    rcnt = np.bincount(r_ids, minlength=m_rows)
                    crow_np = np.empty(m_rows + 1, dtype=np.int32)
                    crow_np[0] = 0
                    np.cumsum(rcnt, out=crow_np[1:])
                    crow = torch.as_tensor(crow_np, dtype=torch.int32, device=device)
                    col = torch.as_tensor(mapped[keep], dtype=torch.int32, device=device)
                    vals = torch.as_tensor(b.data[p0:p1][keep], dtype=dt_st, device=device).to(dtype)
                return torch.sparse_csr_tensor(crow, col, vals, size=(m_rows, g_cols), dtype=dtype, device=device).to_dense()
        if device.type == "cuda" and isinstance(self.base, np.ndarray):
            if not self._cache_attempted:
                self._try_cache_dense(device)
            if self._gpu_dense_cache is not None:
                x = self._gpu_dense_cache[i0:i1].to(dtype)
                if self._gpu_dense_spill is not None:
                    offsets, values = self._gpu_dense_spill
                    lo, hi = offsets.searchsorted([i0 * g_cols, i1 * g_cols])
                    if hi > lo:
                        pos = torch.as_tensor(offsets[lo:hi] - i0 * g_cols, device=device)
                        x.view(-1)[pos] = values[lo:hi].to(dtype)
                return x
        arr = self.slice_dense(i0, i1)
        dt_st = _floating_storage(arr.dtype, device)
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=dt_st, device=device).to(dtype)

    def gpu_chunk_f64(self, i0: int, i1: int, device: torch.device) -> torch.Tensor:
        torch = ops_for(device)
        return self.gpu_chunk(i0, i1, device, dtype=torch.float64)


def _to_gpu_f64(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    torch = ops_for(device)
    arr = np.ascontiguousarray(arr)
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        t = torch.as_tensor(arr, device=device)
        return (t if t.dtype == torch.float64 else t.to(torch.float64)).contiguous()
    dt = np.float32 if arr.itemsize <= 4 else np.float64
    return torch.as_tensor(np.asarray(arr, dtype=dt), device=device).to(torch.float64)


def scan_active_columns(x, device: torch.device, chunk_size: int = 8192) -> np.ndarray:
    """Stream matrix once to validate finiteness and return indices of non-constant columns."""
    torch = ops_for(device)
    if sparse.issparse(x) and not _is_csr(x):
        x = x.tocsr()
    n, g = int(x.shape[0]), int(x.shape[1])
    if n == 0 or g == 0:
        return np.zeros(0, dtype=np.int64)
    if _is_csr(x):
        if not x.has_canonical_format:
            x = x.copy()
            x.sum_duplicates()
        data = x.data
        nnz = int(data.size)
        if nnz == 0:
            return np.zeros(0, dtype=np.int64)
        idx = x.indices
        step = torch.tile_rows(1) if device is CPU else 16_000_000
        if device.type == "cuda" and nnz >= 65536:
            c_min_g = torch.full((g,), torch.inf, dtype=torch.float64, device=device)
            c_max_g = torch.full((g,), -torch.inf, dtype=torch.float64, device=device)
            nz_g = torch.zeros(g, dtype=torch.int64, device=device)
            for p0 in range(0, nnz, step):
                p1 = min(nnz, p0 + step)
                ig = torch.as_tensor(idx[p0:p1], dtype=torch.int64, device=device)
                dg = torch.as_tensor(data[p0:p1], dtype=torch.float64, device=device)
                if not bool(torch.isfinite(dg).all().item()):
                    raise ValueError("Expression matrix must contain only finite values.")
                nz_g.add_(torch.bincount(ig, minlength=g))
                c_min_g.scatter_reduce_(0, ig, dg, reduce="amin", include_self=True)
                c_max_g.scatter_reduce_(0, ig, dg, reduce="amax", include_self=True)
                del ig, dg
            hz_g = nz_g < n
            z0_g = torch.zeros_like(c_min_g)
            c_min_g = torch.where(hz_g, torch.minimum(c_min_g, z0_g), c_min_g)
            c_max_g = torch.where(hz_g, torch.maximum(c_max_g, z0_g), c_max_g)
            return np.where((c_max_g > c_min_g).cpu().numpy())[0].astype(np.int64)
        # A column is constant iff every stored entry AND every implicit
        # zero equal its first-row value. Compare in bounded parallel slices.
        first = np.zeros(g, dtype=data.dtype)
        first[idx[:x.indptr[1]]] = data[:x.indptr[1]]
        stored = np.zeros(g, dtype=np.int64)
        differs = np.zeros(g, dtype=np.bool_)
        if device is CPU and torch.active_threads() > 1 and nnz >= 262_144:
            p_step = max(262_144, min(step, (nnz + 127) // 128))
            slices = [slice(p0, min(nnz, p0 + p_step)) for p0 in range(0, nnz, p_step)]

            def _scan_slice(sl):
                d_s = data[sl]
                if not np.isfinite(d_s).all():
                    raise ValueError("Expression matrix must contain only finite values.")
                i_s = idx[sl]
                st_c = np.bincount(i_s, minlength=g)
                df_c = np.zeros(g, dtype=np.bool_)
                df_c[i_s[d_s != first[i_s]]] = True
                return st_c, df_c

            for st_c, df_c in torch.parallel_columns(_scan_slice, slices):
                stored += st_c
                differs |= df_c
        else:
            for p0 in range(0, nnz, step):
                d_s = data[p0:p0 + step]
                if not np.isfinite(d_s).all():
                    raise ValueError("Expression matrix must contain only finite values.")
                i_s = idx[p0:p0 + step]
                stored += np.bincount(i_s, minlength=g)
                differs[i_s[d_s != first[i_s]]] = True
        differs |= (stored < n) & (first != 0)
        return np.flatnonzero(differs).astype(np.int64, copy=False)
    rb = max(1, min(int(chunk_size), max(512, (8 * 1024 * 1024) // max(g, 1))))
    if device is CPU:
        rb = min(rb, torch.tile_rows(g))
    dt_sc = _floating_storage(x.dtype, device) if isinstance(x, np.ndarray) else torch.float64
    col_min = torch.full((g,), torch.inf, dtype=dt_sc, device=device)
    col_max = torch.full((g,), -torch.inf, dtype=dt_sc, device=device)
    if isinstance(x, np.ndarray):
        for i0 in range(0, n, rb):
            blk = torch.as_tensor(np.ascontiguousarray(x[i0 : min(n, i0 + rb)]), dtype=dt_sc, device=device)
            if not bool(torch.isfinite(blk).all().item()):
                raise ValueError("Expression matrix must contain only finite values.")
            col_min = torch.minimum(col_min, blk.amin(dim=0))
            col_max = torch.maximum(col_max, blk.amax(dim=0))
            del blk
    else:
        view_all = _ActiveColumnView(x, np.arange(g, dtype=np.int64))
        for i0 in range(0, n, rb):
            blk = view_all.gpu_chunk(i0, min(n, i0 + rb), device, dtype=dt_sc)
            if not bool(torch.isfinite(blk).all().item()):
                raise ValueError("Expression matrix must contain only finite values.")
            col_min = torch.minimum(col_min, blk.amin(dim=0))
            col_max = torch.maximum(col_max, blk.amax(dim=0))
            del blk
        view_all.clear_gpu_cache()
    return np.where((col_max > col_min).cpu().numpy())[0].astype(np.int64)


def _link_slice_np(src: np.ndarray, dst: np.ndarray, c_link: float, inv_max: float) -> None:
    """Overflow-safe exposure link kernel writing src -> dst in-place for any c_link > 0."""
    np.abs(src, out=dst)
    dst *= inv_max
    np.minimum(dst, 1.0, out=dst)
    if c_link < 20.0:
        inv_den = 1.0 / math.expm1(c_link)
        dst *= c_link
        np.expm1(dst, out=dst)
        dst *= inv_den
    else:
        inv_den_neg = 1.0 / math.expm1(-c_link)
        e1 = np.exp(-c_link * (1.0 - dst))
        dst *= -c_link
        np.expm1(dst, out=dst)
        dst *= e1
        dst *= inv_den_neg
    np.copysign(dst, src, out=dst)


def apply_exposure_link_np(arr: np.ndarray, c_link: float, maximum: float) -> np.ndarray:
    """Canonical overflow-safe float64 NumPy exposure link shared across _measurement, _response, and api."""
    v = np.asarray(arr, dtype=np.float64)
    if c_link <= 0.0 or maximum <= 0.0 or v.size == 0:
        return v
    out = np.empty_like(v)
    _link_slice_np(v, out, float(c_link), 1.0 / float(maximum))
    return out


def apply_exposure_link(x_chunk: torch.Tensor, c_link: float, maximum: float) -> torch.Tensor:
    """Apply fitted constant-relative-slope exposure link c_link to an active-column tensor chunk."""
    torch = ops_for(x_chunk)
    if c_link <= 0.0 or maximum <= 0.0:
        return x_chunk
    if x_chunk.device is CPU:
        a = np.asarray(x_chunk.numpy(), dtype=np.float64)
        inv_max = 1.0 / float(maximum)
        workers = min(torch.active_threads(), max(1, a.size // 262_144))
        if workers > 1:
            if a.flags.c_contiguous:
                order = "C"
            elif a.flags.f_contiguous:
                order = "F"
            else:
                a = np.ascontiguousarray(a)
                order = "C"
            y = np.empty(a.shape, dtype=a.dtype, order=order)
            af, yf = a.ravel(order=order), y.ravel(order=order)
            step = (af.size + workers - 1) // workers
            panels = [slice(i, min(af.size, i + step)) for i in range(0, af.size, step)]
            torch.parallel_columns(lambda sl: _link_slice_np(af[sl], yf[sl], float(c_link), inv_max), panels)
        else:
            y = np.empty_like(a)
            _link_slice_np(a, y, float(c_link), inv_max)
        out_dt = x_chunk.dtype if np.issubdtype(np.dtype(x_chunk.dtype), np.floating) else torch.float64
        return torch.as_tensor(y, dtype=out_dt, device=x_chunk.device)
    if is_native_cuda(x_chunk.device) and x_chunk.dtype == torch.float64 and c_link < 20.0:
        return torch.apply_exposure(x_chunk, c_link, maximum)
    u = (x_chunk.abs() / maximum).clamp(0.0, 1.0)
    if c_link < 20.0 and work_dtype(torch) == torch.float64:
        return x_chunk.sign() * (torch.expm1(c_link * u) / math.expm1(c_link))
    prof = torch.exp(-c_link * (1.0 - u)) * torch.expm1(-c_link * u) / math.expm1(-c_link)
    return x_chunk.sign() * prof


def _batch_harmonize_strata(
    x_view: _ActiveColumnView,
    code_t: torch.Tensor,
    n_batches: int,
    c_link: float,
    max_val: float,
    max_strata: int,
    device: torch.device,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Build mean+variance batch-harmonized symmetric quantile strata when n_batches > 1 so batch_key never leaks into profile_sub."""
    torch = ops_for(device)
    n, g = x_view.shape
    rb = max(1, min(int(chunk_size), max(512, (8 * 1024 * 1024) // max(g, 1))))
    if device is CPU:
        rb = min(rb, torch.tile_rows(g))
    raw_cnt = torch.bincount(code_t, minlength=n_batches).to(torch.float64)[:, None]
    b_cnt = raw_cnt.clamp_min(1.0)
    b_s1 = torch.zeros((n_batches, g), dtype=torch.float64, device=device)
    b_s2 = torch.zeros((n_batches, g), dtype=torch.float64, device=device)
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        pb = apply_exposure_link(x_view.gpu_chunk_f64(i0, i1, device), c_link, max_val)
        cb = code_t[i0:i1]
        ind = torch.zeros((n_batches, i1 - i0), dtype=torch.float64, device=device)
        ind[cb, torch.arange(i1 - i0, device=device)] = 1.0
        b_s1.addmm_(ind, pb)
        b_s2.addmm_(ind, pb.square())
        del pb, ind
    b_mu = b_s1 / b_cnt
    g_mu = b_s1.sum(dim=0, keepdim=True) / float(max(n, 1))
    # Unbiased within-batch SS with smooth geometric shrinkage w_b = df_b^2/(df_b^2+16) to avoid tiny-batch SD spikes
    ss_b = (b_s2 - b_s1.square() / b_cnt).clamp_min(0.0)
    df_b = (raw_cnt - 1.0).clamp_min(0.0)
    df_tot = float(df_b.sum().item())
    if df_tot > 0.0:
        p_sd = (ss_b.sum(dim=0, keepdim=True) / df_tot).clamp_min(0.0).sqrt()
        b_sd = (ss_b / df_b.clamp_min(1.0)).clamp_min(0.0).sqrt()
        b_floor = (p_sd * 1e-10).clamp_min(1e-300)
        w_b = (df_b * df_b) / (df_b * df_b + 16.0)
        active_sd = (df_b > 0.0) & (b_sd > b_floor)
        ratio = torch.where(active_sd, p_sd / b_sd.clamp_min(1e-300), 1.0)
        scale_b = torch.where(
            active_sd,
            ratio.clamp_min(1e-12).pow(w_b),
            1.0,
        ).clamp(0.05, 20.0)
        del p_sd, b_sd, b_floor, w_b, active_sd, ratio
    else:
        scale_b = torch.ones_like(b_mu)
    del raw_cnt, b_s1, b_s2, ss_b, df_b

    k_l1 = np.empty(n, dtype=np.float64)
    k_l2 = np.empty(n, dtype=np.float64)
    k_l3 = np.empty(n, dtype=np.float64)
    k_l4 = np.empty(n, dtype=np.float64)
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        pb = apply_exposure_link(x_view.gpu_chunk_f64(i0, i1, device), c_link, max_val)
        cb = code_t[i0:i1]
        hb = g_mu + (pb - b_mu[cb]) * scale_b[cb]
        ab = hb.abs()
        ab2 = ab * ab
        k_l1[i0:i1] = ab.sum(dim=1).cpu().numpy()
        k_l2[i0:i1] = ab2.sum(dim=1).cpu().numpy()
        k_l3[i0:i1] = (ab2 * ab).sum(dim=1).cpu().numpy()
        k_l4[i0:i1] = (ab2 * ab2).sum(dim=1).cpu().numpy()
        del pb, hb, ab, ab2

    key_mat = np.column_stack([k_l1, k_l2, k_l3, k_l4])
    sc_k = np.maximum(np.max(np.abs(key_mat), axis=0, keepdims=True), 1e-300)
    qk = np.round(key_mat / sc_k, 10)
    order = np.lexsort(tuple(qk[:, j] for j in range(qk.shape[1] - 1, -1, -1)))
    if n <= max_strata:
        out_all = torch.empty((n, g), dtype=torch.float64, device=device)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pb = apply_exposure_link(x_view.gpu_chunk_f64(i0, i1, device), c_link, max_val)
            cb = code_t[i0:i1]
            out_all[i0:i1] = g_mu + (pb - b_mu[cb]) * scale_b[cb]
            del pb
        s_rows = out_all[torch.as_tensor(order, dtype=torch.long, device=device)]
        if g <= 256:
            abs_r = s_rows.abs().cpu().numpy()
            sc_r = max(float(abs_r.max()), 1e-300) if abs_r.size else 1.0
            row_spec = np.round(np.sort(abs_r / sc_r, axis=1), 10)
            sub_ord = np.lexsort(tuple(row_spec[:, j] for j in range(g - 1, -1, -1)))
            s_rows = s_rows[torch.as_tensor(sub_ord, dtype=torch.long, device=device)]
            sk = row_spec[sub_ord]
        else:
            sk = qk[order]
        if n > 1024:
            is_new = np.ones(n, dtype=bool)
            is_new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
            gs = np.where(is_new)[0]
            ge = np.append(gs[1:], n)
            for bi in np.where((ge - gs) > 1)[0]:
                a0, a1 = int(gs[bi]), int(ge[bi])
                s_rows[a0:a1] = s_rows[a0:a1].mean(dim=0, keepdim=True)
        return s_rows.contiguous()

    sk = qk[order]
    is_new = np.ones(n, dtype=bool)
    is_new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
    gs = np.where(is_new)[0]
    ge = np.append(gs[1:], n)
    gm = 0.5 * (gs + ge - 1)
    gb = np.minimum((gm * max_strata / float(n)).astype(np.int64), max_strata - 1)
    row_bin = np.empty(n, dtype=np.int64)
    row_bin[order] = np.repeat(gb, ge - gs)
    ub, bin_inv = np.unique(row_bin, return_inverse=True)
    m_out = int(len(ub))
    acc = torch.zeros((m_out, g), dtype=torch.float64, device=device)
    cnt = torch.as_tensor(np.bincount(bin_inv, minlength=m_out).astype(np.float64)[:, None], dtype=torch.float64, device=device)
    bt = torch.as_tensor(bin_inv, dtype=torch.long, device=device)
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        pb = apply_exposure_link(x_view.gpu_chunk_f64(i0, i1, device), c_link, max_val)
        cb = code_t[i0:i1]
        hb = g_mu + (pb - b_mu[cb]) * scale_b[cb]
        b_idx = bt[i0:i1]
        ord_b = torch.argsort(b_idx, stable=True)
        b_s = b_idx[ord_b]
        cs = hb[ord_b].cumsum(dim=0)
        is_end = torch.ones(b_s.shape[0], dtype=torch.bool, device=device)
        if b_s.shape[0] > 1:
            is_end[:-1] = b_s[:-1] != b_s[1:]
        ends = torch.where(is_end)[0]
        seg = cs[ends]
        if ends.numel() > 1:
            seg = seg.clone()
            seg[1:] = seg[1:] - cs[ends[:-1]]
        acc[b_s[ends]] += seg
        del pb, hb, b_idx, ord_b, b_s, cs, is_end, ends, seg
    return acc / cnt.clamp_min(1.0)


def _symmetric_quantile_strata(
    x_view: _ActiveColumnView,
    keys_tuple: tuple,
    max_strata: int,
    device: torch.device,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Build <= max_strata representative rows invariant to both row and column permutations, even with tied rows!

    Groups rows with identical symmetric row-moment keys and averages tied groups before partitioning
    cumulative cell mass into equal-weight quantile strata, eliminating tie-order sensitivity on discrete counts.
    """
    torch = ops_for(device)
    n, g = x_view.shape
    rb_lim = max(1, min(int(chunk_size), max(512, (8 * 1024 * 1024) // max(g, 1))))
    if device is CPU:
        rb_lim = min(rb_lim, torch.tile_rows(g))
    if n <= max_strata:
        # Sort rows canonically by symmetric row moments for exact floating-point reduction invariance across row permutations.
        key_mat = np.column_stack([np.asarray(k, dtype=np.float64) for k in keys_tuple])
        sc = np.maximum(np.max(np.abs(key_mat), axis=0, keepdims=True), 1e-300)
        qk = np.round(key_mat / sc, 10)
        order = np.lexsort(tuple(qk[:, j] for j in range(qk.shape[1] - 1, -1, -1)))
        # Break ties in low-order moments by sorted row magnitudes (stream in bounded rb_lim chunks).
        if n <= rb_lim:
            X_all = x_view.gpu_chunk_f64(0, n, device)
        else:
            X_all = torch.empty((n, g), dtype=torch.float64, device=device)
            for i0 in range(0, n, rb_lim):
                i1 = min(n, i0 + rb_lim)
                X_all[i0:i1] = x_view.gpu_chunk_f64(i0, i1, device)
        s_rows = X_all[torch.as_tensor(order, dtype=torch.long, device=device)]
        # Break any remaining ties by full sorted row values (g <= 256), or tie-average identical 5-moment groups
        # when n > 1024 so downstream 1,024-row quantile views are 100% row-permutation invariant even with tied rows!
        if g <= 256:
            abs_r = s_rows.abs().cpu().numpy()
            sc_r = max(float(abs_r.max()), 1e-300) if abs_r.size else 1.0
            row_spec = np.round(np.sort(abs_r / sc_r, axis=1), 10)
            sub_ord = np.lexsort(tuple(row_spec[:, j] for j in range(g - 1, -1, -1)))
            s_rows = s_rows[torch.as_tensor(sub_ord, dtype=torch.long, device=device)]
            sk = row_spec[sub_ord]
        else:
            sk = qk[order]
        if n > 1024:
            is_new = np.ones(n, dtype=bool)
            is_new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
            gs = np.where(is_new)[0]
            ge = np.append(gs[1:], n)
            tied_blocks = np.where((ge - gs) > 1)[0]
            for bi in tied_blocks:
                a0, a1 = int(gs[bi]), int(ge[bi])
                s_rows[a0:a1] = s_rows[a0:a1].mean(dim=0, keepdim=True)
        return s_rows.contiguous()

    # Round symmetric row keys to 10 significant digits so floating-point column-sum reordering ties cleanly
    key_mat = np.column_stack([np.asarray(k, dtype=np.float64) for k in keys_tuple])
    scales = np.maximum(np.max(np.abs(key_mat), axis=0, keepdims=True), 1e-300)
    quant_keys = np.round(key_mat / scales, 10)

    # Sort lexicographically; rows with identical quant_keys form contiguous blocks whose order we average!
    order = np.lexsort(tuple(quant_keys[:, j] for j in range(quant_keys.shape[1] - 1, -1, -1)))
    sorted_keys = quant_keys[order]
    is_new = np.ones(n, dtype=bool)
    is_new[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    grp_starts = np.where(is_new)[0]
    n_grps = int(len(grp_starts))

    # Assign each row in sorted order to one of `max_strata` bins, forcing all tied rows in the same key group
    # into the SAME bin (via group midpoint rank) so within-tie arrival order NEVER affects bin membership!
    grp_ends = np.append(grp_starts[1:], n)
    grp_mid = 0.5 * (grp_starts + grp_ends - 1)
    grp_bin = np.minimum((grp_mid * max_strata / float(n)).astype(np.int64), max_strata - 1)
    row_bin = np.empty(n, dtype=np.int64)
    row_bin[order] = np.repeat(grp_bin, grp_ends - grp_starts)

    uniq_bins, bin_inv = np.unique(row_bin, return_inverse=True)
    m_out = int(len(uniq_bins))
    acc = torch.zeros((m_out, g), dtype=torch.float64, device=device)
    cnt = torch.zeros((m_out, 1), dtype=torch.float64, device=device)
    bin_t_all = torch.as_tensor(bin_inv, dtype=torch.long, device=device)

    cnt_np = np.bincount(bin_inv, minlength=m_out).astype(np.float64)
    cnt = torch.as_tensor(cnt_np[:, None], dtype=torch.float64, device=device)
    rb = rb_lim
    if device is CPU and x_view._csr_indptr is not None:
        torch.stratum_sum(acc.numpy(), bin_inv, x_view._csr_indptr,
                          x_view._csr_indices, x_view._csr_data)
        return acc.div_(cnt.clamp_min(1.0))
    dt_st_q = _floating_storage(x_view.base.dtype, device) if isinstance(x_view.base, np.ndarray) else torch.float64
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        blk = x_view.gpu_chunk(i0, i1, device, dtype=dt_st_q).double()
        b_idx = bin_t_all[i0:i1]
        # Deterministic O(m*g) sorted segmented sum (4,096x fewer FLOPs than dense indicator GEMM, zero atomicAdd race!):
        ord_b = torch.argsort(b_idx, stable=True)
        b_s = b_idx[ord_b]
        cs = blk[ord_b].cumsum(dim=0)
        is_end = torch.ones(b_s.shape[0], dtype=torch.bool, device=device)
        if b_s.shape[0] > 1:
            is_end[:-1] = b_s[:-1] != b_s[1:]
        ends = torch.where(is_end)[0]
        seg = cs[ends]
        if ends.numel() > 1:
            seg = seg.clone()
            seg[1:] = seg[1:] - cs[ends[:-1]]
        acc[b_s[ends]] += seg
        del blk, ord_b, b_s, cs, is_end, ends, seg
    return acc / cnt.clamp_min(1.0)


def _fit_exposure_link(
    x_view: _ActiveColumnView,
    max_val: float,
    sym_keys: tuple,
    device: torch.device,
    chunk_size: int = 8192,
) -> float:
    """Fit global exposure link curvature c_link >= 0 on symmetric tie-averaged strata."""
    torch = ops_for(device)
    n, g = x_view.shape
    if n == 0 or g == 0 or max_val <= 0.0:
        return 0.0

    # Fit the exposure link on all rows up to an 8M-entry budget; above that, use deterministic symmetric-key quantiles.
    max_exact_rows = min(4096, max(512, (8 * 1024 * 1024) // max(g, 1))) if g > 4096 else max(4096, (8 * 1024 * 1024) // max(g, 1))
    pick = None
    if n > max_exact_rows:
        key_mat = np.column_stack([np.asarray(k, dtype=np.float64) for k in sym_keys])
        sc = np.maximum(np.max(np.abs(key_mat), axis=0, keepdims=True), 1e-300)
        qk = np.round(key_mat / sc, 10)
        ord_r = np.lexsort(tuple(qk[:, j] for j in range(qk.shape[1] - 1, -1, -1)))
        n_link_sub = min(4096, max(512, (8 * 1024 * 1024) // max(g, 1)))
        lin_idx = np.linspace(0, n - 1, n_link_sub, dtype=int)
        sk = qk[ord_r]
        is_new = np.ones(n, dtype=bool)
        is_new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
        gs = np.where(is_new)[0]
        ge = np.append(gs[1:], n)
        grp_id = np.searchsorted(gs, lin_idx, side="right") - 1
        pick = ord_r[lin_idx].copy()
        for ug in np.unique(grp_id):
            a0, a1 = int(gs[ug]), int(ge[ug])
            if a1 - a0 > 1:
                blk_rows = ord_r[a0:a1]
                blk_vals = np.round(np.sort(np.abs(x_view.gather_dense(blk_rows)) / max(float(max_val), 1e-300), axis=1), 10)
                # All keys are finite nonnegative magnitudes; big-endian
                # IEEE bytes sort in the same order. Avoid G separate
                # column-key passes per tie. Preserve exact ties stably.
                rows = np.ascontiguousarray(blk_vals, dtype=">f8")
                key = rows.view(np.dtype((np.void, 8 * rows.shape[1]))).ravel()
                sub_o = np.argsort(key, kind="stable")
                blk_sorted = blk_rows[sub_o]
                m_loc = grp_id == ug
                pick[m_loc] = blk_sorted[lin_idx[m_loc] - a0]

    grid = np.linspace(0.0, 0.975, 25)

    if device is CPU:
        n_chk = n if pick is None else len(pick)
        u_rows = np.empty((n_chk, g), dtype=np.float64)
        inv_mv = 1.0 / float(max_val)
        c_step = max(1, min(256, int(chunk_size)))
        can_par_read = isinstance(x_view.base, np.ndarray) or sparse.issparse(x_view.base)
        workers = torch.active_threads()
        if can_par_read and workers > 1 and (n_chk * g) >= 262_144:
            p_step = max(1, (n_chk + workers - 1) // workers)
            r_panels = [slice(c0, min(n_chk, c0 + p_step)) for c0 in range(0, n_chk, p_step)]
            def _fill_u(sl):
                blk_c = x_view.slice_dense(sl.start, sl.stop) if pick is None else x_view.gather_dense(pick[sl])
                a = np.abs(np.asarray(blk_c, dtype=np.float64))
                a *= inv_mv
                np.minimum(a, 1.0, out=a)
                a.sort(axis=1)
                u_rows[sl] = a
            torch.parallel_columns(_fill_u, r_panels)
        else:
            for c0 in range(0, n_chk, c_step):
                c1 = min(n_chk, c0 + c_step)
                blk_c = x_view.slice_dense(c0, c1) if pick is None else x_view.gather_dense(pick[c0:c1])
                u_rows[c0:c1] = np.sort(np.clip(np.abs(blk_c) * inv_mv, 0.0, 1.0), axis=1)

        ev_panels = (
            [slice(r0, min(n_chk, r0 + max(1, (n_chk + workers - 1) // workers)))
             for r0 in range(0, n_chk, max(1, (n_chk + workers - 1) // workers))]
            if (workers > 1 and (n_chk * g) >= 262_144) else None
        )

        def _cv2_and_h(f: float) -> Tuple[float, float]:
            if ev_panels is not None:
                s1 = np.empty(n_chk, dtype=np.float64)
                s2 = np.empty(n_chk, dtype=np.float64)
                if f <= 0.0:
                    def _ev0(sl):
                        u_s = u_rows[sl]
                        s1[sl] = u_s.sum(axis=1)
                        s2[sl] = np.einsum('ij,ij->i', u_s, u_s)
                    torch.parallel_columns(_ev0, ev_panels)
                else:
                    c = f / (1.0 - f)
                    if c < 20.0:
                        inv_d = 1.0 / math.expm1(c)
                        def _ev1(sl):
                            y_s = np.expm1(c * u_rows[sl])
                            y_s *= inv_d
                            s1[sl] = y_s.sum(axis=1)
                            s2[sl] = np.einsum('ij,ij->i', y_s, y_s)
                        torch.parallel_columns(_ev1, ev_panels)
                    else:
                        e_neg = math.exp(-c)
                        inv_d = 1.0 / (1.0 - e_neg)
                        def _ev2(sl):
                            y_s = np.exp(c * (u_rows[sl] - 1.0))
                            y_s -= e_neg
                            y_s *= inv_d
                            s1[sl] = y_s.sum(axis=1)
                            s2[sl] = np.einsum('ij,ij->i', y_s, y_s)
                        torch.parallel_columns(_ev2, ev_panels)
            else:
                if f <= 0.0:
                    y = u_rows
                else:
                    c = f / (1.0 - f)
                    if c < 20.0:
                        y = np.expm1(c * u_rows) * (1.0 / math.expm1(c))
                    else:
                        e_neg = math.exp(-c)
                        y = (np.exp(c * (u_rows - 1.0)) - e_neg) * (1.0 / (1.0 - e_neg))
                s1 = y.sum(axis=1)
                s2 = np.square(y).sum(axis=1)
            s1_ord = np.sort(s1)
            mu = float(s1_ord.mean())
            if not math.isfinite(mu) or mu <= 0.0:
                return 0.0, 1.0
            sq_dev = np.sort((s1_ord - mu) ** 2)
            cv2 = float((sq_dev.sum() / max(sq_dev.size, 1)) / (mu * mu))
            ok = s2 > 0.0
            h_eff = float(np.mean((s1[ok] * s1[ok]) / s2[ok])) if np.any(ok) else 1.0
            return cv2, max(h_eff, 1.0)
    else:
        sub_t = (x_view.gpu_chunk_f64(0, n, device) if pick is None else
                 _to_gpu_f64(x_view.gather_dense(pick), device))
        ordered = (sub_t.abs() / max_val).clamp(0.0, 1.0).sort(dim=1).values
        del sub_t

        def _cv2_and_h(f: float) -> Tuple[float, float]:
            if f <= 0.0:
                y = ordered
            else:
                c = f / (1.0 - f)
                if c < 20.0:
                    y = torch.expm1(c * ordered) * (1.0 / math.expm1(c))
                else:
                    e_neg = math.exp(-c)
                    y = (torch.exp(c * (ordered - 1.0)) - e_neg) * (1.0 / (1.0 - e_neg))
            s1 = y.sum(dim=1)
            s2 = y.square().sum(dim=1)
            s1_ord = s1.sort().values
            mean = s1_ord.mean()
            mu = float(mean.item())
            if not math.isfinite(mu) or mu <= 0.0:
                return 0.0, 1.0
            sq_dev = (s1_ord - mean).square().sort().values
            cv2 = float(((sq_dev.sum() / max(sq_dev.numel(), 1)) / mean.square()).item())
            ok = s2 > 0.0
            if bool(ok.any()):
                h_eff = float(((s1[ok].square()) / s2[ok]).mean().item())
            else:
                h_eff = 1.0
            return cv2, max(h_eff, 1.0)

    # Scale-free inverse-Herfindahl penalized CV^2: L(f) = CV^2(sum_j Y_ij(f)) * (H(0) / H(f))
    # Zero magic constants, zero CP10k 1e4 anchor, zero nonzero Heaviside cliff, exact c*X scale invariance!
    cv0, h0 = _cv2_and_h(0.0)
    if cv0 <= 0.0:
        return 0.0

    def _loss(f: float) -> float:
        cv, h_f = _cv2_and_h(f)
        return cv * (h0 / h_f)

    vals = [cv0] + [_loss(float(fv)) for fv in grid[1:]]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    res = minimize_scalar(_loss, method="bounded", bounds=(lo, hi), options={"xatol": 1e-12, "maxiter": 80})
    f_star = float(res.x) if _loss(float(res.x)) < vals[best_i] else float(grid[best_i])
    if _loss(f_star) >= cv0 * (1.0 - 1e-5) or f_star <= 1e-4:
        return 0.0
    return float(f_star / (1.0 - f_star))


def _linked_mass(ordered: torch.Tensor) -> torch.Tensor:
    """Accumulate each row's depth in the widest available host scalar.

    Summation noise can be the same size as the small depth variation
    remaining after inversion of a log/count normalization. Use one
    canonical reduction for host inputs before taking depth contrasts.
    """
    return ordered.sum(dim=1, dtype=ops_for(ordered).float64)


def _quantum_smooth_from_sorted(sorted_abs: torch.Tensor, tot_b: torch.Tensor, full_g: int) -> torch.Tensor:
    """Exact single-molecule quantum spacing from pre-sorted nonnegative magnitudes (full-width or left-zero-padded CSR nonzeros)."""
    torch = ops_for(sorted_abs)
    k_w = int(sorted_abs.shape[1])
    if full_g == 0 or k_w == 0:
        return sorted_abs.new_zeros(sorted_abs.shape[0])
    level = sorted_abs / torch.where(tot_b > 0, tot_b, 1.0).to(sorted_abs.dtype)[:, None]
    row_max = level[:, -1:].clamp_min(1e-30)
    step = torch.diff(level, dim=1, prepend=torch.zeros_like(level[:, :1]))
    meaningful = step > (1e-7 * row_max)
    q_lat = torch.where(meaningful, step, torch.inf).amin(dim=1)
    q_lat = torch.where(q_lat.isfinite(), q_lat, 0.0)

    is_zero = level <= (1e-9 * row_max)
    n_zero = is_zero.sum(dim=1).to(sorted_abs.dtype) + float(max(full_g - k_w, 0))
    f_zero = ((n_zero - 1.0).clamp_min(0.0) / float(max(full_g - 1, 1))).clamp(0.0, 1.0)
    fz2 = f_zero * f_zero
    w_atom = fz2 / (fz2 + 0.0025)
    n_pos = (~is_zero).sum(dim=1)
    idx_q10 = (k_w - n_pos + (0.10 * n_pos.to(torch.float64)).long()).clamp(0, k_w - 1)
    u_q10 = torch.where(n_pos > 0, level.gather(1, idx_q10[:, None]).squeeze(1), 0.0)
    return torch.maximum(q_lat, w_atom * u_q10).clamp(0.0, 1.0)


def _quantum_smooth(rates: torch.Tensor) -> torch.Tensor:
    """Zero-cliff single-molecule quantum spacing over active columns."""
    torch = ops_for(rates)
    if rates.shape[1] == 0:
        return rates.new_zeros(rates.shape[0])
    sorted_abs = rates.abs().sort(dim=1).values
    ones = torch.ones(rates.shape[0], dtype=torch.float64, device=rates.device)
    return _quantum_smooth_from_sorted(sorted_abs, ones, int(rates.shape[1]))


def _cpu_depth_basis(size: torch.Tensor, sz_floor: float, eps: float):
    """Factor the original six depth columns, including the inactive tail.

    The preconditioning is an exact change of polynomial coordinates, not
    a different span or rank test. Recover the original six *normalized*
    columns in the small triangular core, then use the original tolerance.
    """
    torch = ops_for(size)
    # On live rows the design spans x**k / x**2 for k=0..4,
    # with x the square root of relative depth. Orthogonalize in
    # powers of x - 1 to avoid subtracting nearly equal columns.
    # Restore the original design *before* normalization and the
    # numerical-rank test on the six-column core.
    size_h = size
    a = max(float(size_h.mean().item()), sz_floor)
    live = size_h > sz_floor
    x = (size_h.clamp_min(0.0) / a).sqrt()
    z = ((size_h - a) / a) / (x + 1.0)
    c0 = live.to(size.dtype) * a / torch.where(live, size_h, 1.0)
    c1 = c0 * z
    c2 = c1 * z
    c3 = c2 * z
    tail = torch.where(live, 0.0, x)
    cols = torch.stack(((~live).to(size.dtype), c0, c1, c2,
                        c3 + tail, c3 * z + tail * (x - 4.0)), dim=1)
    transform = cols.new_tensor([
        [1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [2, 2, 0, 1, 3, 4],
        [1, 1, 0, 0, 3, 6],
        [0, 0, 0, 0, 1, 4],
        [0, 0, 0, 0, 0, 1],
    ])
    used = (cols != 0).any(dim=0)
    q, r = torch.linalg.qr(cols[:, used], mode="reduced")
    core = r @ transform[used]
    norms = torch.linalg.vector_norm(core, dim=0)
    core = core / torch.where(norms > 0, norms, 1.0)
    u, s, _ = torch.linalg.svd(core, full_matrices=False)
    tol = s[0] * max(cols.shape) * eps
    return q @ u[:, s > tol]



def _solve_dof_floor_lam(gb64: np.ndarray, budget: float) -> float:
    """Solve tr(G_b (G_b + lam I)^{-1}) <= budget via exact 1D eigen-bisection."""
    if budget <= 1e-12:
        return float("inf")
    ev = np.maximum(np.linalg.eigvalsh(0.5 * (gb64 + gb64.T)), 0.0)
    nz = ev[ev > 1e-14]
    if nz.size == 0 or float(nz.size) <= budget:
        return 0.0
    lo = 0.0
    hi = float(nz.sum()) / budget
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float((nz / (nz + mid)).sum()) > budget:
            lo = mid
        else:
            hi = mid
    return hi


def _orthonormal_int_basis_np(sz: np.ndarray, sz_floor: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact deterministic orthonormal basis for span{1, live} (1 col if all live/empty, 2 cols if mixed)."""
    n_b = int(sz.size)
    live_m = sz > sz_floor
    live = live_m.astype(np.float64)
    n_live = int(live_m.sum())
    if n_live == n_b or n_live == 0:
        qi = np.full((n_b, 1), 1.0 / math.sqrt(float(max(n_b, 1))), dtype=np.float64)
    else:
        n_emp = n_b - n_live
        qi = np.column_stack((live / math.sqrt(float(n_live)), (1.0 - live) / math.sqrt(float(n_emp))))
    return qi, live


class _Contrast:
    """Orthogonal (single-batch) or hierarchical mixed-effects (multi-batch) exposure contrast with exact Satterthwaite DOF.

    Single-batch (`n_levels <= 1`) uses exact per-batch orthogonal exposure projection (bit-identical legacy path).
    Multi-batch (`n_levels > 1`) fits exact per-batch intercepts + unpenalized pooled depth slopes (with smooth `w_det`
    gate on `detected`) + hierarchical batch random slopes regularized by isotropic Henderson-III/MoM Empirical Bayes
    capped by a smooth nested basis-order schedule (`k_0 = 4`) and floored by a per-batch DOF budget (`alpha_max = 0.50`).
    Solved in O(B p^3) via covariance parameterization `T_b = Sigma_b^{1/2}` with exact Satterthwaite DOF `tr(R^2)^2/tr(R^4)`.
    """

    def __init__(self, total: torch.Tensor, detected: torch.Tensor, code: torch.Tensor, w_det: float):
        torch = ops_for(total)
        self.n = int(len(total))
        self.w_det = float(w_det)
        self.device = total.device
        self.dtype = total.dtype
        levels = torch.unique(code)
        self.n_levels = int(levels.numel())
        self.is_legacy = self.n_levels <= 1

        self.blocks = []
        self.rank = 0
        self.n_satt = 0.0
        self.df_eff = float(self.n)
        self.leverage = torch.zeros_like(total)

        # Multi-batch hierarchical design state
        self.groups = []
        self.group_bounds = []
        self.q_ints = []
        self.d_b_list = []
        self.z_all = torch.zeros((self.n, 0), dtype=self.dtype, device=self.device)
        self.has_det = False
        self.lam_pool = torch.zeros(0, dtype=self.dtype, device=self.device)
        self.n_c = 0
        self.G_list = []
        self._G_list_np64 = []
        self._lam_pool_np64 = np.zeros(0, dtype=np.float64)
        self.G_tot = torch.zeros((0, 0), dtype=self.dtype, device=self.device)
        self.G_tot_inv = torch.zeros((0, 0), dtype=self.dtype, device=self.device)
        self.p_depth = 0
        self.eb_depth_consts = None
        self.eb_det_consts = None
        self.lam_dof_list = []
        self.hier_op = None
        self._hier_op_np64 = None

        if self.is_legacy:
            self._init_legacy(total, detected, code, levels)
        else:
            self._init_hierarchical_design(total, detected, code, levels)

    def _to_dev(self, arr: np.ndarray, dtype=None):
        torch = ops_for(self.device)
        dt = self.dtype if dtype is None else dtype
        if dt == torch.float32:
            arr = np.asarray(arr, dtype=np.float32)
        elif dt == torch.float64:
            arr = np.asarray(arr, dtype=np.float64)
        elif dt == torch.long:
            arr = np.asarray(arr, dtype=np.int64)
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=dt, device=self.device)

    def _init_legacy(self, total: torch.Tensor, detected: torch.Tensor, code: torch.Tensor, levels: torch.Tensor) -> None:
        torch = ops_for(total)
        eps = torch.finfo(self.dtype).eps
        for level in levels:
            group = torch.where(code == level)[0]
            size = total[group]
            sz_floor = max(float(size.mean().item()) * 1e-8, 1e-300)
            basis = _cpu_depth_basis(size.cpu(), sz_floor, eps).to(size.device)

            det_g = detected[group]
            det_res = det_g - basis @ (basis.T @ det_g)
            det_res = det_res - basis @ (basis.T @ det_res)
            det_nrm = torch.linalg.vector_norm(det_res)
            det_base = torch.linalg.vector_norm(det_g)
            u_det = (
                (det_res / det_nrm)
                if (self.w_det > 0.0 and float(det_nrm.item()) > 1e-8 * max(float(det_base.item()), 1.0))
                else None
            )

            lev = 1.0 - basis.square().sum(dim=1)
            if u_det is not None:
                lev = lev - (self.w_det * (2.0 - self.w_det)) * u_det.square()
            self.leverage[group] = lev.clamp_min(0.0)
            self.blocks.append((group, basis, u_det))
            self.rank += int(basis.shape[1]) + (1 if (u_det is not None and self.w_det > 0.5) else 0)
        self.n_satt = float(max(self.n - self.rank, 0))
        self.df_eff = float(self.rank)

    def _init_hierarchical_design(self, total: torch.Tensor, detected: torch.Tensor, code: torch.Tensor, levels: torch.Tensor) -> None:
        """Build per-batch intercept bases Q_int_b and globally PC-rotated natural-scale centered exposure Z in CPU FP64."""
        torch = ops_for(self.device)
        tot_np = np.asarray(total.cpu().numpy(), dtype=np.float64)
        det_np = np.asarray(detected.cpu().numpy(), dtype=np.float64)
        code_np = np.asarray(code.cpu().numpy(), dtype=np.int64)
        levels_np = np.asarray(levels.cpu().numpy(), dtype=np.int64)

        eps = float(np.finfo(np.float64).eps)
        pos_tot = tot_np[tot_np > 0.0]
        l_ref = float(np.sort(pos_tot).mean()) if pos_tot.size > 0 else 1.0
        l_ref_safe = max(l_ref, 1e-300)
        tot_sc = tot_np / l_ref_safe

        r_int_tot = 0
        e_cen = np.zeros((self.n, 4), dtype=np.float64)
        raw_ss = np.zeros(4, dtype=np.float64)
        det_cen = np.zeros(self.n, dtype=np.float64)
        groups_np = []

        for lv in levels_np:
            grp_np = np.flatnonzero(code_np == lv).astype(np.int64)
            groups_np.append(grp_np)
            self.groups.append(self._to_dev(grp_np, dtype=torch.long))
            self.group_bounds.append((int(grp_np[0]), int(grp_np[-1])) if grp_np.size > 0 else (0, -1))
            sz = tot_sc[grp_np]
            sz_floor = max(float(sz.mean()) * 1e-8, 1e-300) if sz.size > 0 else 1e-300
            qi_np, live = _orthonormal_int_basis_np(sz, sz_floor)
            self.q_ints.append(self._to_dev(qi_np))
            r_i = int(qi_np.shape[1])
            r_int_tot += r_i
            self.d_b_list.append(max(int(grp_np.size) - r_i, 0))

            live_m = sz > sz_floor
            safe_sz = np.where(live_m, sz, 1.0)
            sqrt_sz = np.sqrt(np.maximum(sz, 0.0))
            sqrt_safe = np.sqrt(safe_sz)
            raw4 = np.column_stack((live / safe_sz, live / sqrt_safe, sqrt_sz, sz))
            raw_ss += np.square(raw4).sum(axis=0)

            # Shift each live-row column by its constant value at the batch live mean a_b = mean(tot_live) / l_ref.
            # Since `live` lies in span(Q_int_b), (I - Q_int_b Q_int_b^T) is algebraically identical to raw4 while
            # eliminating catastrophic cancellation when total = C + eps (nearly closed library sizes).
            if np.any(live_m):
                raw_live = tot_np[grp_np][live_m]
                a_raw = float(np.sort(raw_live).mean())
                a_b = max(a_raw / l_ref_safe, 1e-300)
                r_b = math.sqrt(a_b)
                diff_sc = (tot_np[grp_np] - a_raw) / l_ref_safe
                c0_s = np.where(live_m, -diff_sc / (safe_sz * a_b), 0.0)
                c1_s = np.where(live_m, -diff_sc / (sqrt_safe * r_b * (sqrt_safe + r_b)), 0.0)
                c2_s = np.where(live_m, diff_sc / (sqrt_safe + r_b), sqrt_sz)
                c3_s = np.where(live_m, diff_sc, sz)
                raw4_cen = np.column_stack((c0_s, c1_s, c2_s, c3_s))
            else:
                raw4_cen = raw4

            c4 = raw4_cen - qi_np @ (qi_np.T @ raw4_cen)
            c4 = c4 - qi_np @ (qi_np.T @ c4)
            e_cen[grp_np] = c4

            dg = det_np[grp_np]
            dc = dg - qi_np @ (qi_np.T @ dg)
            dc = dc - qi_np @ (qi_np.T @ dc)
            det_cen[grp_np] = dc

        self.n_c = max(self.n - r_int_tot, 0)
        if self.n_c == 0:
            self.z_all = self._to_dev(np.zeros((self.n, 0), dtype=np.float64))
            self.lam_pool = self._to_dev(np.zeros(0, dtype=np.float64))
            self._lam_pool_np64 = np.zeros(0, dtype=np.float64)
            self.has_det = False
            self.finalize_hierarchical(rho_modes=None)
            return

        col_ss = np.square(e_cen).sum(axis=0)
        keep_cols = col_ss > (1e-24 * np.maximum(raw_ss, 1e-300))
        if bool(np.any(keep_cols)):
            e_keep = e_cen[:, keep_cols] / np.sqrt(col_ss[keep_cols] / float(self.n_c))[None, :]
            g_e = e_keep.T @ e_keep
            g_e = 0.5 * (g_e + g_e.T)
            ev_e, v_e = np.linalg.eigh(g_e)
            ev_e = ev_e[::-1]
            v_e = v_e[:, ::-1]
            pos_e = ev_e > (ev_e[0] * max(e_keep.shape) * eps)
            z_depth = e_keep @ v_e[:, pos_e]
            s_depth = ev_e[pos_e]
        else:
            z_depth = np.zeros((self.n, 0), dtype=np.float64)
            s_depth = np.zeros(0, dtype=np.float64)

        has_det = False
        if self.w_det > 0.0:
            d_res = det_cen.copy()
            if z_depth.shape[1] > 0:
                coeff = (z_depth.T @ d_res) / np.maximum(s_depth, 1e-30)
                d_res = d_res - z_depth @ coeff
                coeff2 = (z_depth.T @ d_res) / np.maximum(s_depth, 1e-30)
                d_res = d_res - z_depth @ coeff2
            d_nrm = float(np.linalg.norm(d_res))
            d_base = float(np.linalg.norm(det_cen))
            if d_nrm > 1e-8 * max(d_base, 1.0):
                d_unit_rms = d_res / (d_nrm / math.sqrt(float(self.n_c)))
                z_all_np = np.column_stack((z_depth, d_unit_rms)) if z_depth.shape[1] > 0 else d_unit_rms[:, None]
                has_det = True
            else:
                z_all_np = z_depth
        else:
            z_all_np = z_depth

        self.z_all = self._to_dev(z_all_np)
        self.has_det = has_det
        p = int(z_all_np.shape[1])
        self.p_depth = p - 1 if has_det else p
        lam_pool_64 = np.zeros(p, dtype=np.float64)
        if has_det:
            w_cl = min(max(self.w_det, 1e-12), 1.0)
            lam_pool_64[-1] = ((1.0 - w_cl) / w_cl) * float(self.n_c)
        self._lam_pool_np64 = lam_pool_64
        self.lam_pool = self._to_dev(lam_pool_64)

        # Precompute per-batch Gram matrices G_b, DOF-budget floors, and isotropic Henderson-III/MoM constants in CPU FP64
        self.G_list = []
        self._G_list_np64 = []
        self.lam_dof_list = []
        g_tot_64 = np.zeros((p, p), dtype=np.float64)
        for grp_np, db in zip(groups_np, self.d_b_list):
            if p > 0:
                zb = z_all_np[grp_np]
                gb64 = zb.T @ zb
                gb64 = 0.5 * (gb64 + gb64.T)
                self._G_list_np64.append(gb64)
                self.G_list.append(self._to_dev(gb64))
                g_tot_64 = g_tot_64 + gb64
                self.lam_dof_list.append(_solve_dof_floor_lam(gb64, 0.50 * float(db)))
            else:
                empty_g = np.zeros((0, 0), dtype=np.float64)
                self._G_list_np64.append(empty_g)
                self.G_list.append(self._to_dev(empty_g))
                self.lam_dof_list.append(float("inf"))

        if p > 0:
            g_tot_64 = 0.5 * (g_tot_64 + g_tot_64.T)
            g_tot_inv_64 = np.linalg.pinv(g_tot_64, rcond=1e-12)
            self.G_tot = self._to_dev(g_tot_64)
            self.G_tot_inv = self._to_dev(g_tot_inv_64)
            df_pool = max(float(self.n_c - p), 1.0)

            def _block_eb_consts(s0: int, s1: int) -> Tuple[float, float, float]:
                e_b = np.zeros((p, p), dtype=np.float64)
                f_b = np.zeros((p, p), dtype=np.float64)
                sum_frob2 = 0.0
                for gb64 in self._G_list_np64:
                    g_bs = gb64[:, s0:s1]
                    g_ss = gb64[s0:s1, s0:s1]
                    sum_frob2 += float(np.square(g_ss).sum())
                    e_b = e_b + g_bs @ g_bs.T
                    f_b = f_b + (g_bs @ g_ss) @ g_bs.T
                ge = g_tot_inv_64 @ e_b
                tr_tot = float(np.trace(g_tot_64[s0:s1, s0:s1]))
                c_noise = tr_tot - float(np.trace(ge))
                c_sig = (
                    sum_frob2
                    - 2.0 * float((g_tot_inv_64 * f_b).sum())
                    + float((ge * ge.T).sum())
                )
                delta_b = df_pool * c_sig - c_noise * c_noise
                return c_noise, c_sig, delta_b

            self.eb_depth_consts = _block_eb_consts(0, self.p_depth) if self.p_depth > 0 else None
            self.eb_det_consts = _block_eb_consts(p - 1, p) if self.has_det else None
        else:
            self.finalize_hierarchical(rho_modes=None)

    def estimate_eb_rho(
        self,
        s_list_sq: list[torch.Tensor],
        sst_sq: torch.Tensor,
        raw_ss_sq: torch.Tensor,
        s_list_lg: list[torch.Tensor],
        sst_lg: torch.Tensor,
        raw_ss_lg: torch.Tensor,
    ) -> list[float]:
        """Isotropic natural-scale depth (+ separate det) Henderson-III/MoM + chi2_{nu_Q} sparse-tail EB ratio."""
        torch = ops_for(self.device)
        p = int(self.z_all.shape[1])
        if p == 0 or self.n_c <= p or self.n_levels <= 1:
            return [0.0] * p
        df_pool = max(float(self.n_c - p), 1.0)
        p_d = self.p_depth

        def _rho_block(
            q_np: np.ndarray,
            inv_sig2_np: np.ndarray,
            act_np: np.ndarray,
            g_act: int,
            consts: Optional[Tuple[float, float, float]],
        ) -> float:
            if consts is None or g_act == 0:
                return 0.0
            c_noise, c_sig, delta_b = consts
            if c_noise <= 1e-15 or c_sig <= 1e-20 or delta_b <= 1e-12 * max(df_pool * c_sig, 1e-12):
                return 0.0
            q_norm = q_np[act_np] * inv_sig2_np[act_np]
            num_tau = df_pool * (q_norm - c_noise)
            num_sig = c_sig * df_pool - c_noise * q_norm
            tau_bar = float(num_tau.mean()) / delta_b
            sig_bar = max(float(num_sig.mean()) / delta_b, 1e-6)
            rho_g = max(tau_bar / sig_bar, 0.0)

            nu_q = max((c_noise * c_noise) / max(c_sig, 1e-30), 1.0)
            sd0 = math.sqrt(2.0 * delta_b / df_pool)
            z_j = (q_norm - c_noise) / sd0
            p_tail = 0.01 / max(2.0 * float(g_act), 1.0)
            q_chi2 = float(_sp_chi2.isf(p_tail, df=nu_q))
            z_crit = max((q_chi2 - nu_q) / math.sqrt(2.0 * nu_q), 3.5)

            exc = np.maximum(z_j - z_crit, 0.0)
            if bool(np.any(exc > 0.0)):
                tau_j = np.maximum(num_tau / delta_b, 0.0)
                sig_j = np.maximum(num_sig / delta_b, 0.1)
                rho_j = tau_j / sig_j
                w_exc = exc * exc
                rho_sp = float((w_exc * rho_j).sum() / (w_exc.sum() + 4.0))
            else:
                rho_sp = 0.0
            return max(rho_g, rho_sp)

        def _rho_one_view(s_list: list[torch.Tensor], sst: torch.Tensor, raw_ss: torch.Tensor) -> Tuple[float, float]:
            g = int(sst.numel())
            s_dt = s_list[0].dtype if s_list else self.dtype
            s_tot = torch.zeros((p, g), dtype=s_dt, device=self.device)
            for sb in s_list:
                s_tot = s_tot + sb
            g_tot_inv = self.G_tot_inv.to(s_dt) if self.G_tot_inv.dtype != s_dt else self.G_tot_inv
            beta_ols = g_tot_inv @ s_tot
            sst_d = sst.to(s_dt) if sst.dtype != s_dt else sst
            raw_d = raw_ss.to(s_dt) if raw_ss.dtype != s_dt else raw_ss
            sse_pool = (sst_d - (beta_ols * s_tot).sum(dim=0)).clamp_min(0.0)
            ss_tol = (1e-10 * raw_d).clamp_min(1e-24)
            act = (sst_d > ss_tol) & (sse_pool > ss_tol)
            g_act = int(act.sum().item())
            if g_act == 0:
                return 0.0, 0.0

            inv_sig2_pool = torch.where(act, df_pool / sse_pool.clamp_min(1e-30), 0.0)
            q_depth = torch.zeros(g, dtype=s_dt, device=self.device) if p_d > 0 else None
            q_det = torch.zeros(g, dtype=s_dt, device=self.device) if self.has_det else None
            for gb, sb in zip(self.G_list, s_list):
                gb_d = gb.to(s_dt) if gb.dtype != s_dt else gb
                d_b = sb - gb_d @ beta_ols
                if p_d > 0:
                    q_depth = q_depth + d_b[:p_d].square().sum(dim=0)
                if self.has_det:
                    q_det = q_det + d_b[p - 1].square()

            act_np = np.asarray(act.cpu().numpy(), dtype=np.bool_)
            inv_sig2_np = np.asarray(inv_sig2_pool.cpu().numpy(), dtype=np.float64)
            r_depth = (
                _rho_block(np.asarray(q_depth.cpu().numpy(), dtype=np.float64), inv_sig2_np, act_np, g_act, self.eb_depth_consts)
                if p_d > 0
                else 0.0
            )
            r_det = (
                _rho_block(np.asarray(q_det.cpu().numpy(), dtype=np.float64), inv_sig2_np, act_np, g_act, self.eb_det_consts)
                if self.has_det
                else 0.0
            )
            return r_depth, r_det

        rd_sq, rt_sq = _rho_one_view(s_list_sq, sst_sq, raw_ss_sq)
        rd_lg, rt_lg = _rho_one_view(s_list_lg, sst_lg, raw_ss_lg)
        rho_depth = max(rd_sq, rd_lg)
        rho_det = max(rt_sq, rt_lg)
        out = [rho_depth] * p_d
        if self.has_det:
            out.append(rho_det)
        return out

    def finalize_hierarchical(self, rho_modes: Optional[list[float]] = None) -> None:
        """Build covariance-parameterized hierarchical smoother (T_b = Sigma_b^{1/2}) and exact O(B p^3) Satterthwaite DOF."""
        p = int(self.z_all.shape[1])
        if p == 0 or self.n_c == 0:
            self.hier_op = {
                "p": 0,
                "A_pinv": self._to_dev(np.zeros((0, 0), dtype=np.float64)),
                "M_inv_list": [],
                "J_list": [],
                "U_list": [],
                "tau_b_list": [],
            }
            self._hier_op_np64 = None
            self.n_satt = float(self.n_c)
            self.df_eff = float(self.n - self.n_c)
            self.rank = int(round(self.df_eff))
            return

        # Run tiny O(B p^3) (p <= 5) spectral & Satterthwaite solves in pure CPU FP64 NumPy for bit-exact parity
        # across CPU, native CUDA, and optional external tensor backends without custom GPU kernels.
        g_list_64 = self._G_list_np64
        lam_pool_64 = self._lam_pool_np64

        w_cl = min(max(self.w_det, 1e-12), 1.0)
        tau_b_list = []
        for gb, db, lam_fl in zip(g_list_64, self.d_b_list, self.lam_dof_list):
            tb = np.zeros(p, dtype=np.float64)
            for mi in range(p):
                g_bm = float(gb[mi, mi])
                is_det_col = self.has_det and (mi == p - 1)
                lam_wdet_min = (((1.0 - w_cl) / w_cl) * g_bm) if is_det_col else 0.0

                # Smooth nested basis-order schedule (k_0 = 4.0) ensures large batches converge to per-batch OLS
                if is_det_col:
                    dm2 = max(float(db) - 2.0, 0.0)
                    w_b = self.w_det * ((dm2 * dm2) / (dm2 * dm2 + 64.0) if dm2 > 0.0 else 0.0)
                else:
                    dm = max(float(db) - float(mi + 1), 0.0)
                    w_b = (dm * dm) / (dm * dm + (4.0 * float(mi + 1)) ** 2) if dm > 0.0 else 0.0
                lam_b = (g_bm * (1.0 - w_b) / w_b) if (w_b > 1e-12 and g_bm > 0.0) else float("inf")

                rhom = float(rho_modes[mi]) if (rho_modes is not None and mi < len(rho_modes)) else 0.0
                lam_eb = (1.0 / max(rhom, 1e-12)) if rhom > 0.0 else float("inf")
                if is_det_col:
                    lam_eb = max(lam_eb, lam_wdet_min)
                lam_eff = max(min(lam_eb, lam_b), lam_fl, lam_wdet_min)
                if g_bm <= 1e-30 or (not math.isfinite(lam_eff)):
                    tb[mi] = 0.0
                else:
                    # Relative floor 1e-8 * g_bm keeps cond(I + T_b G_b T_b) <= p * 1e8 even at 1M+ cells / huge rho
                    lam_safe = max(lam_eff, 1e-8, 1e-8 * g_bm)
                    tb[mi] = 1.0 / math.sqrt(lam_safe)
            tau_b_list.append(tb)

        eye_p = np.eye(p, dtype=np.float64)
        a_pool = np.diag(lam_pool_64).copy()
        m_inv_list = []
        j_list = []
        u_list = []

        tr_w2 = float(self.n_c)
        tr_w4 = float(self.n_c)
        q2 = np.zeros((p, p), dtype=np.float64)
        q3 = np.zeros((p, p), dtype=np.float64)
        q4 = np.zeros((p, p), dtype=np.float64)
        q5 = np.zeros((p, p), dtype=np.float64)

        for gb, tb in zip(g_list_64, tau_b_list):
            act_idx = np.flatnonzero(tb > 0.0)
            if act_idx.size == 0:
                m_inv = np.zeros((p, p), dtype=np.float64)
                j_b = eye_p.copy()
                u_b = eye_p.copy()
                m_inv_list.append(m_inv)
                j_list.append(j_b)
                u_list.append(u_b)
                a_pool = a_pool + gb
                q2 = q2 + gb
                q3 = q3 + gb
                q4 = q4 + gb
                q5 = q5 + gb
                continue

            z_idx = np.flatnonzero(tb <= 0.0)
            t_a = tb[act_idx]
            inv_t_a = 1.0 / t_a
            g_aa = gb[np.ix_(act_idx, act_idx)]
            a_mat = t_a[:, None] * g_aa * t_a[None, :]
            s_ev, v_ev = np.linalg.eigh(0.5 * (a_mat + a_mat.T))
            s_ev = np.maximum(s_ev, 0.0)

            # Cancellation-free spectral factors: B_aa^{-1} = V diag(1/(1+s)) V^T, J_aa = T_a B_aa^{-1} T_a^{-1}
            inv1 = 1.0 / (1.0 + s_ev)
            b_inv_aa = (v_ev * inv1[None, :]) @ v_ev.T
            m_inv_aa = (t_a[:, None] * b_inv_aa) * t_a[None, :]
            m_inv_aa = 0.5 * (m_inv_aa + m_inv_aa.T)

            m_inv = np.zeros((p, p), dtype=np.float64)
            m_inv[np.ix_(act_idx, act_idx)] = m_inv_aa
            j_b = np.zeros((p, p), dtype=np.float64)
            j_b[np.ix_(act_idx, act_idx)] = (t_a[:, None] * b_inv_aa) * inv_t_a[None, :]
            has_z = z_idx.size > 0
            if has_z:
                g_az = gb[np.ix_(act_idx, z_idx)]
                g_zz = gb[np.ix_(z_idx, z_idx)]
                j_b[np.ix_(act_idx, z_idx)] = -(m_inv_aa @ g_az)
                j_b[np.ix_(z_idx, z_idx)] = np.eye(int(z_idx.size), dtype=np.float64)
                h_za = g_az.T @ (t_a[:, None] * v_ev)  # (|z|, |a|)
            else:
                g_zz = None
                h_za = None
            u_b = j_b.T.copy()
            m_inv_list.append(m_inv)
            j_list.append(j_b)
            u_list.append(u_b)

            # Exact trace contributions: tr(J_b^k) - p = sum_{i in act} ((1+s_i)^{-k} - 1) (zero matrix-power drift!)
            inv2 = inv1 * inv1
            inv4 = inv2 * inv2
            tr_w2 += float((inv2 - 1.0).sum())
            tr_w4 += float((inv4 - 1.0).sum())

            # Cancellation-free symmetric PSD Z_b^T W_b^r Z_b for r = 1..5 (r=1 -> A_pool, r=2..5 -> Q2..Q5):
            #   (aa): T_a^{-1} V diag(s / (1+s)^r) V^T T_a^{-1}
            #   (az): T_a^{-1} V diag(1 / (1+s)^r) H_za^T
            #   (zz): G_zz - H_za diag(alpha_r(s)) H_za^T,  alpha_r(s) = (1 - (1+s)^{-r}) / s = sum_{k=1}^r (1+s)^{-k}
            inv_v = inv_t_a[:, None] * v_ev  # (|a|, |a|)
            inv_pow = inv1.copy()
            alpha_acc = inv1.copy()
            w_terms = []
            for _r in range(1, 6):
                wb_r = np.zeros((p, p), dtype=np.float64)
                wb_aa = (inv_v * (s_ev * inv_pow)[None, :]) @ inv_v.T
                wb_r[np.ix_(act_idx, act_idx)] = 0.5 * (wb_aa + wb_aa.T)
                if has_z:
                    wb_az = (inv_v * inv_pow[None, :]) @ h_za.T
                    wb_r[np.ix_(act_idx, z_idx)] = wb_az
                    wb_r[np.ix_(z_idx, act_idx)] = wb_az.T
                    wb_zz = g_zz - (h_za * alpha_acc[None, :]) @ h_za.T
                    wb_r[np.ix_(z_idx, z_idx)] = 0.5 * (wb_zz + wb_zz.T)
                w_terms.append(wb_r)
                inv_pow = inv_pow * inv1
                alpha_acc = alpha_acc + inv_pow

            a_pool = a_pool + w_terms[0]
            q2 = q2 + w_terms[1]
            q3 = q3 + w_terms[2]
            q4 = q4 + w_terms[3]
            q5 = q5 + w_terms[4]

        a_pool = 0.5 * (a_pool + a_pool.T)
        ev_a, v_a = np.linalg.eigh(a_pool)
        tol_a = float(ev_a[-1]) * p * float(np.finfo(np.float64).eps) * 100.0 if ev_a.size > 0 else 0.0
        pos_a = ev_a > max(tol_a, 1e-30)
        ev_a_safe = np.maximum(ev_a, 1e-30)
        inv_a = np.where(pos_a, 1.0 / ev_a_safe, 0.0)
        inv_sqrt_a = np.where(pos_a, 1.0 / np.sqrt(ev_a_safe), 0.0)
        a_pinv = (v_a * inv_a[None, :]) @ v_a.T
        a_pinv_half = (v_a * inv_sqrt_a[None, :]) @ v_a.T

        m0 = a_pinv_half @ (0.5 * (q2 + q2.T)) @ a_pinv_half
        m1 = a_pinv_half @ (0.5 * (q3 + q3.T)) @ a_pinv_half
        m2 = a_pinv_half @ (0.5 * (q4 + q4.T)) @ a_pinv_half
        m3 = a_pinv_half @ (0.5 * (q5 + q5.T)) @ a_pinv_half

        m0_2 = m0 @ m0
        tr_r2 = tr_w2 - 2.0 * float(np.trace(m1)) + float(np.trace(m0_2))
        tr_r4 = (
            tr_w4
            - 4.0 * float(np.trace(m3))
            + 4.0 * float((m2 * m0).sum())
            + 2.0 * float((m1 * m1).sum())
            - 4.0 * float((m1 * m0_2).sum())
            + float((m0_2 * m0_2).sum())
        )
        self.n_satt = (tr_r2 * tr_r2) / tr_r4 if tr_r4 > 1e-30 else 0.0
        self.df_eff = float(self.n) - self.n_satt
        self.rank = int(round(self.df_eff))
        self._hier_op_np64 = {
            "A_pinv": a_pinv,
            "M_inv_list": m_inv_list,
            "J_list": j_list,
            "U_list": u_list,
        }
        self.hier_op = {
            "p": p,
            "A_pinv": self._to_dev(a_pinv),
            "M_inv_list": [self._to_dev(m) for m in m_inv_list],
            "J_list": [self._to_dev(j) for j in j_list],
            "U_list": [self._to_dev(u) for u in u_list],
            "tau_b_list": [self._to_dev(tb) for tb in tau_b_list],
        }

    def build_resolved_blocks(self, a_int_views: list[list[torch.Tensor]], s_views: list[list[torch.Tensor]]) -> list:
        """Convert Pass-1 sufficient statistics (a_int_b, s_b) into exact Pass-2 (grp, bg, coefs) blocks."""
        torch = ops_for(self.device)
        op = self.hier_op
        p = int(op["p"])
        n_views = len(a_int_views)
        if p == 0:
            blks = []
            for bi, (grp, qi) in enumerate(zip(self.groups, self.q_ints)):
                blks.append((grp, qi, [a_int_views[vi][bi] for vi in range(n_views)]))
            return blks

        if self.dtype != torch.float64:
            op64 = self._hier_op_np64
            s_views_64 = [[np.asarray(sb.cpu().numpy(), dtype=np.float64) for sb in s_views[vi]] for vi in range(n_views)]
            beta_views_64 = []
            for vi in range(n_views):
                s_v = s_views_64[vi]
                g = int(s_v[0].shape[1]) if s_v else 0
                rhs = np.zeros((p, g), dtype=np.float64)
                for sb, u_b in zip(s_v, op64["U_list"]):
                    rhs = rhs + u_b @ sb
                beta_views_64.append(op64["A_pinv"] @ rhs)

            blks = []
            for bi, (grp, qi, m_inv, j_b) in enumerate(
                zip(self.groups, self.q_ints, op64["M_inv_list"], op64["J_list"])
            ):
                bg = torch.cat([qi, self.z_all[grp]], dim=1)
                coefs = []
                for vi in range(n_views):
                    c_dt = a_int_views[vi][bi].dtype
                    gamma_np = m_inv @ s_views_64[vi][bi] + j_b @ beta_views_64[vi]
                    gamma_b = self._to_dev(gamma_np, dtype=c_dt)
                    coefs.append(torch.cat([a_int_views[vi][bi], gamma_b], dim=0))
                blks.append((grp, bg, coefs))
            return blks

        beta_views = []
        for vi in range(n_views):
            s_v = s_views[vi]
            g = int(s_v[0].shape[1]) if s_v else 0
            rhs = torch.zeros((p, g), dtype=self.dtype, device=self.device)
            for sb, u_b in zip(s_v, op["U_list"]):
                rhs = rhs + u_b @ sb
            beta_views.append(op["A_pinv"] @ rhs)

        blks = []
        for bi, (grp, qi, m_inv, j_b) in enumerate(zip(self.groups, self.q_ints, op["M_inv_list"], op["J_list"])):
            bg = torch.cat([qi, self.z_all[grp]], dim=1)
            coefs = []
            for vi in range(n_views):
                gamma_b = m_inv @ s_views[vi][bi] + j_b @ beta_views[vi]
                coefs.append(torch.cat([a_int_views[vi][bi], gamma_b], dim=0))
            blks.append((grp, bg, coefs))
        return blks


class _Projection:
    """Weighted centered batch-and-coverage projection without an N x N Gram."""

    def __init__(self, precision: torch.Tensor, code: torch.Tensor, k: int, coverage: torch.Tensor, w_det: float):
        torch = ops_for(precision)
        self.code = code
        self.k = int(k)
        self.prec = precision
        self.root = precision.sqrt()
        mass = self.group(precision)
        self.safe = torch.where(mass > 0, mass, 1.0)
        self.unit = self.root / self.safe[code].sqrt()
        first = (w_det * coverage.sqrt()) * self.root
        u = first - self.unit * self.group(first * self.unit)[code]
        length = torch.linalg.vector_norm(u)
        tol = precision.new_tensor(torch.finfo(precision.dtype).eps * len(precision))
        self.u = u / torch.where(length > 0, length, 1.0) * (length > tol * torch.linalg.vector_norm(first))
        self.leverage = (1.0 - self.unit.square() - self.u.square()).clamp_min(0.0)
        self.trace = (self.leverage * precision).sum()
        d = (precision.square() * (2.0 * self.leverage - 1.0)).sum()
        d = d + self.group(precision * self.unit.square()).square().sum()
        d = d + 2.0 * self.group(precision * self.unit * self.u).square().sum()
        d = d + (precision * self.u.square()).sum().square()
        self.dim = torch.where(self.trace > tol, self.trace.square() / torch.where(d > 0, d, 1.0), 0.0)

    def group(self, v: torch.Tensor) -> torch.Tensor:
        if self.k == 1:
            return v.sum(dim=0, keepdim=True)
        out = v.new_zeros((self.k, *v.shape[1:]))
        for lv in range(self.k):
            m_lv = self.code == lv
            if bool(m_lv.any()):
                out[lv] = v[m_lv].sum(dim=0)
        return out


def _reliability(power: torch.Tensor, noise: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Latent signal fraction e_g from the single-molecule EIV quadratic root."""
    torch = ops_for(power)
    a = (d + 1.0) * noise
    b = noise
    c = d * power
    disc = torch.hypot(a + b - c, 2.0 * torch.sqrt(torch.clamp(b * c, min=0.0)))
    den = a + b + c + disc
    return torch.where(power > 0, 1.0 - 2.0 * a / torch.where(den > 0, den, 1.0), 0.0)


def _radial_completion(cov: torch.Tensor, cross: torch.Tensor, n: int) -> torch.Tensor:
    """Minimum-rank (<= 2) tangent completion restoring compositional closure."""
    torch = ops_for(cov)
    size = cov.diagonal().clamp_min(0.0).sqrt()
    unit = torch.where(size > 0, size, 1.0)
    a, u = torch.linalg.eigh(cov / unit[:, None] / unit)
    top = a[-1] if a.numel() > 0 else cov.new_tensor(0.0)
    keep = a > (torch.finfo(a.dtype).eps * n * top)
    if not bool(keep.any()):
        return cov.new_zeros((0, cross.shape[0]))
    return ((cross / unit) @ u[:, keep] / a[keep].sqrt()).T


def _stream_full_n_fano_irls(
    x_view: _ActiveColumnView,
    total: torch.Tensor,
    c_link: float,
    max_val: float,
    rb: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Full-N streamed Fano-Excess IRLS invariant-gene reference estimator (zero row subsampling!).

    Streams over all N observations so row tie-breaking can never introduce shuffle variance.
    """
    torch = ops_for(device)
    n, g = x_view.shape
    w_ref = torch.ones(g, dtype=torch.float64, device=device)
    s_vec = torch.ones(n, dtype=torch.float64, device=device)
    if g < 6 or n < 16:
        return w_ref, s_vec, 0.0, 1.0

    dt_s = work_dtype(torch) if (device.type == "cuda" and (n * g) > 15_000_000) else torch.float64
    tot_safe = torch.where(total > 0, total, 1.0).to(dt_s)

    # Deterministic GPU CSR SpMV IRLS when active CSR fits bounded VRAM (<= 35M nnz -> freed on exit!)
    use_sp_irls = (
        device.type == "cuda"
        and x_view._csr_indptr is not None
        and 0 < int(x_view._csr_data.size) <= _gpu_csr_nnz_budget(device)
    )
    csr_abs = csr_T_sgn = csr_T_abs = csr_T_sq = None
    packed = None
    if device is CPU and x_view._csr_indptr is not None:
        packed = torch.CSRBlocks(
            x_view.shape, x_view._csr_indptr, x_view._csr_indices, x_view._csr_data,
            lambda values: apply_exposure_link(values, c_link, max_val),
        )
        sum_signed, sum_abs, first_square = packed.moments(tot_safe)
    elif use_sp_irls:
        if x_view._gpu_csr_cache is None:
            dt_st = _floating_storage(x_view._csr_data.dtype, device)
            x_view._gpu_csr_cache = (
                torch.as_tensor(x_view._csr_indices, dtype=torch.int32, device=device),
                torch.as_tensor(x_view._csr_data, dtype=dt_st, device=device),
            )
        p_nz = apply_exposure_link(x_view._gpu_csr_cache[1].to(dt_s), c_link, max_val).double()
        csr_tmp = sparse.csr_matrix(
            (np.arange(int(x_view._csr_data.size), dtype=np.int64), x_view._csr_indices, x_view._csr_indptr),
            shape=(n, g),
        ).tocsc()
        perm_t = torch.as_tensor(csr_tmp.data, dtype=torch.int64, device=device)
        crow_t = torch.as_tensor(np.asarray(csr_tmp.indptr, dtype=np.int32), dtype=torch.int32, device=device)
        col_t = torch.as_tensor(np.asarray(csr_tmp.indices, dtype=np.int32), dtype=torch.int32, device=device)
        del csr_tmp
        crow_n = torch.as_tensor(np.asarray(x_view._csr_indptr, dtype=np.int32), dtype=torch.int32, device=device)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=".*Sparse.*")
            csr_abs = torch.sparse_csr_tensor(crow_n, x_view._gpu_csr_cache[0], p_nz.abs(), size=(n, g), dtype=torch.float64, device=device)
            p_t = p_nz[perm_t]
            del p_nz, perm_t
            csr_T_sgn = torch.sparse_csr_tensor(crow_t, col_t, p_t, size=(g, n), dtype=torch.float64, device=device)
            csr_T_abs = torch.sparse_csr_tensor(crow_t, col_t, p_t.abs(), size=(g, n), dtype=torch.float64, device=device)
            csr_T_sq = torch.sparse_csr_tensor(crow_t, col_t, p_t.square(), size=(g, n), dtype=torch.float64, device=device)
            del p_t
        inv_tot0 = 1.0 / tot_safe.double()
        sum_signed = torch.mv(csr_T_sgn, inv_tot0)
        sum_abs = torch.mv(csr_T_abs, inv_tot0)
    else:
        sum_signed = torch.zeros(g, dtype=torch.float64, device=device)
        sum_abs = torch.zeros(g, dtype=torch.float64, device=device)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            prof_b = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
            rt_b = prof_b / tot_safe[i0:i1, None]
            sum_signed += rt_b.sum(dim=0, dtype=torch.float64)
            sum_abs += rt_b.abs().sum(dim=0, dtype=torch.float64)
            del prof_b, rt_b

    pos_sum = float((sum_signed.abs() / float(n)).sum().item())
    abs_sum = float((sum_abs / float(n)).sum().item())
    alpha_pos = pos_sum / max(abs_sum, 1e-20)
    if alpha_pos <= 1e-3:
        del csr_abs, csr_T_sgn, csr_T_abs, csr_T_sq
        if device.type == "cuda" and use_sp_irls:
            torch.cuda.empty_cache()
        return w_ref, s_vec, 0.0, 1.0

    p_ref_share = 1.0
    k_q35 = max(0, min(g - 1, int(0.35 * (g - 1))))
    se_factor = 3.0 * math.sqrt(2.0 / float(n))
    tau_sample_floor = 4.0 / float(n)

    for iteration in range(4):
        if packed is not None:
            if iteration == 0:
                s_1, s_a, s_2 = sum_signed, sum_abs, first_square
            else:
                s_1, s_a, s_2 = packed.moments(tot_safe * s_vec)
        elif use_sp_irls:
            inv_ts = 1.0 / (tot_safe * s_vec.to(dt_s)).double()
            s_1 = torch.mv(csr_T_sgn, inv_ts)
            s_a = torch.mv(csr_T_abs, inv_ts)
            s_2 = torch.mv(csr_T_sq, inv_ts.square())
        else:
            s_1 = torch.zeros(g, dtype=torch.float64, device=device)
            s_a = torch.zeros(g, dtype=torch.float64, device=device)
            s_2 = torch.zeros(g, dtype=torch.float64, device=device)
            s_vec_s = s_vec.to(dt_s)
            for i0 in range(0, n, rb):
                i1 = min(n, i0 + rb)
                prof_b = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
                rt_b = prof_b / (tot_safe[i0:i1] * s_vec_s[i0:i1])[:, None]
                s_1 += rt_b.sum(dim=0, dtype=torch.float64)
                s_a += rt_b.abs().sum(dim=0, dtype=torch.float64)
                s_2 += rt_b.square().sum(dim=0, dtype=torch.float64)
                del prof_b, rt_b

        mu_g = s_1 / float(n)
        mu_abs = s_a / float(n)
        var_g = (s_2 / float(n) - mu_g.square()).clamp_min(0.0)
        fano_g = var_g / mu_abs.clamp_min(1e-20)
        fano_q35 = float(fano_g.sort().values[k_q35].item())
        v_exc = (var_g - fano_q35 * mu_abs - se_factor * var_g).clamp_min(0.0)
        den_tau = mu_abs.square() + (fano_q35 * fano_q35) / float(n) + 1e-24
        tau_g = v_exc / den_tau
        tau_ref = max(float(tau_g.sort().values[k_q35].item()), tau_sample_floor)
        ratio = tau_g / (2.0 * tau_ref)
        w_new = 1.0 / (1.0 + ratio * ratio * ratio)
        if float(w_new.sum().item()) < max(4.0, 0.10 * g):
            break
        w_ref = w_new
        den = (w_ref * mu_abs).sum().clamp_min(1e-20)
        p_ref_share = float(den.item())

        if packed is not None:
            s_next = packed.abs_mv(w_ref) / (tot_safe * den)
        elif use_sp_irls:
            s_next = torch.mv(csr_abs, w_ref) / (tot_safe.double() * den)
        else:
            s_next = torch.empty(n, dtype=torch.float64, device=device)
            w_ref_s = w_ref.to(dt_s)
            for i0 in range(0, n, rb):
                i1 = min(n, i0 + rb)
                prof_b = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
                rt_b = prof_b / tot_safe[i0:i1, None]
                s_next[i0:i1] = (rt_b.abs() @ w_ref_s).double() / den
                del prof_b, rt_b
        s_next = s_next / s_next.mean().clamp_min(1e-12)
        s_vec = ((1.0 - alpha_pos) + alpha_pos * s_next).clamp(0.05, 20.0)

    del csr_abs, csr_T_sgn, csr_T_abs, csr_T_sq
    if device.type == "cuda" and use_sp_irls:
        torch.cuda.empty_cache()
    return w_ref, s_vec, float(alpha_pos), p_ref_share


def measure_expression(
    x_view: _ActiveColumnView,
    batch: np.ndarray,
    device: torch.device,
    chunk_size: int = 8192,
    compute_fdr: bool = True,
    tf_idx: Optional[np.ndarray] = None,
):
    """Unified streaming measurement map over active columns with flat O(min(N, G)^2) VRAM across all regimes."""
    torch = ops_for(device)
    n, g = x_view.shape
    rb = max(1, min(int(chunk_size), max(512, (8 * 1024 * 1024) // max(g, 1))))
    panel_rows = max(rb, min(int(chunk_size), max(2048, (16 * 1024 * 1024) // max(g, 1)))) if device is CPU else rb
    if device is CPU:
        rb = min(rb, 1024, torch.tile_rows(g))
        torch.cache_nonzeros(x_view)

    # Pass 0: max_val, occupancy, and 5 symmetric row-content moments (chunked parallel CSR!)
    if x_view._csr_indptr is not None:
        indptr = x_view._csr_indptr
        indices = x_view._csr_indices
        csr_data = x_view._csr_data
        max_val = 0.0
        occ_np = np.zeros(g, dtype=np.float64)
        r_nnz = np.zeros(n, dtype=np.float64)
        r_l1 = np.zeros(n, dtype=np.float64)
        r_l2 = np.zeros(n, dtype=np.float64)
        r_l3 = np.zeros(n, dtype=np.float64)
        r_l4 = np.zeros(n, dtype=np.float64)
        if device is CPU and torch.active_threads() > 1 and int(csr_data.size) >= 262_144:
            p0_step = max(256, min(4096, (n + 127) // 128))
            p0_slices = [slice(i0, min(n, i0 + p0_step)) for i0 in range(0, n, p0_step)]

            def _pass0_chunk(sl):
                i0, i1 = sl.start, sl.stop
                p0, p1 = int(indptr[i0]), int(indptr[i1])
                if p1 == p0:
                    return 0.0, None
                ab = np.abs(np.asarray(csr_data[p0:p1], dtype=np.float64))
                nz_m = ab != 0.0
                mv = float(ab.max())
                occ_c = np.bincount(indices[p0:p1][nz_m], minlength=g)
                rl = np.diff(indptr[i0 : i1 + 1])
                nonempty = rl > 0
                starts = (indptr[i0:i1] - p0)[nonempty]
                ab2 = ab * ab
                r_nnz[i0:i1][nonempty] = np.add.reduceat(nz_m.astype(np.float64), starts)
                r_l1[i0:i1][nonempty] = np.add.reduceat(ab, starts)
                r_l2[i0:i1][nonempty] = np.add.reduceat(ab2, starts)
                r_l3[i0:i1][nonempty] = np.add.reduceat(ab2 * ab, starts)
                r_l4[i0:i1][nonempty] = np.add.reduceat(ab2 * ab2, starts)
                return mv, occ_c

            for mv_c, occ_c in torch.parallel_columns(_pass0_chunk, p0_slices):
                if mv_c > max_val:
                    max_val = mv_c
                if occ_c is not None:
                    occ_np += occ_c
        else:
            rb_csr = max(rb, 2048) if device is CPU else min(rb, 32768)
            for i0 in range(0, n, rb_csr):
                i1 = min(n, i0 + rb_csr)
                p0, p1 = int(indptr[i0]), int(indptr[i1])
                if p1 == p0:
                    continue
                ab = np.abs(np.asarray(csr_data[p0:p1], dtype=np.float64))
                nz_m = ab != 0.0
                max_val = max(max_val, float(ab.max()))
                occ_np += np.bincount(indices[p0:p1][nz_m], minlength=g)
                rl = np.diff(indptr[i0 : i1 + 1])
                nonempty = rl > 0
                starts = (indptr[i0:i1] - p0)[nonempty]
                ab2 = ab * ab
                r_nnz[i0:i1][nonempty] = np.add.reduceat(nz_m.astype(np.float64), starts)
                r_l1[i0:i1][nonempty] = np.add.reduceat(ab, starts)
                r_l2[i0:i1][nonempty] = np.add.reduceat(ab2, starts)
                r_l3[i0:i1][nonempty] = np.add.reduceat(ab2 * ab, starts)
                r_l4[i0:i1][nonempty] = np.add.reduceat(ab2 * ab2, starts)
                del ab, ab2, nz_m
        occ_sum = torch.as_tensor(occ_np, dtype=torch.float64, device=device)
    else:
        max_val = 0.0
        occ_sum = torch.zeros(g, dtype=torch.float64, device=device)
        r_nnz = np.empty(n, dtype=np.float64)
        r_l1 = np.empty(n, dtype=np.float64)
        r_l2 = np.empty(n, dtype=np.float64)
        r_l3 = np.empty(n, dtype=np.float64)
        r_l4 = np.empty(n, dtype=np.float64)

        dt_p0 = _floating_storage(x_view.base.dtype, device) if (work_dtype(torch)==torch.float32 and device.type == "cuda" and isinstance(x_view.base, np.ndarray) and (n * g) > 15_000_000) else torch.float64
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            blk = x_view.gpu_chunk(i0, i1, device, dtype=dt_p0)
            nz_b = blk != 0
            occ_sum += nz_b.sum(dim=0, dtype=torch.float64)
            ab = blk.abs()
            if ab.numel() > 0:
                max_val = max(max_val, float(ab.max().item()))
            ab2 = ab * ab
            r_nnz[i0:i1] = nz_b.sum(dim=1, dtype=torch.float64).cpu().numpy()
            r_l1[i0:i1] = ab.sum(dim=1, dtype=torch.float64).cpu().numpy()
            r_l2[i0:i1] = ab2.sum(dim=1, dtype=torch.float64).cpu().numpy()
            r_l3[i0:i1] = (ab2 * ab).sum(dim=1, dtype=torch.float64).cpu().numpy()
            r_l4[i0:i1] = (ab2 * ab2).sum(dim=1, dtype=torch.float64).cpu().numpy()
            del blk, nz_b, ab, ab2

    sym_keys = (r_nnz, r_l1, r_l2, r_l3, r_l4)
    c_link = _fit_exposure_link(x_view, max_val, sym_keys, device, chunk_size=chunk_size)

    # Pass 1: per-cell total, detected, and quantum q
    dt_p1 = work_dtype(torch) if (device.type == "cuda" and (n * g) > 15_000_000) else torch.float64
    total = torch.empty(n, dtype=torch.float64, device=device)
    detected = torch.as_tensor(r_nnz, dtype=torch.float64, device=device)
    q = torch.empty(n, dtype=torch.float64, device=device)

    if x_view._csr_indptr is not None and g > 0:
        indptr_c = x_view._csr_indptr
        data_c = x_view._csr_data
        if device is CPU and torch.active_threads() > 1 and int(data_c.size) >= 262_144:
            tot_np = np.asarray(total)
            q_np = np.asarray(q)
            p1_step = max(128, min(1024, (n + 127) // 128))
            p1_slices = [slice(i0, min(n, i0 + p1_step)) for i0 in range(0, n, p1_step)]
            inv_mv_p1 = (1.0 / float(max_val)) if (c_link > 0.0 and max_val > 0.0) else 0.0

            def _pass1_chunk(sl):
                i0, i1 = sl.start, sl.stop
                m_b = i1 - i0
                ip_b = indptr_c[i0 : i1 + 1]
                rl_b = np.diff(ip_b)
                k_max = int(rl_b.max()) if m_b > 0 else 0
                if k_max == 0:
                    tot_np[i0:i1] = 0.0
                    q_np[i0:i1] = 0.0
                    return
                p0, p1 = int(ip_b[0]), int(ip_b[-1])
                abs_p = np.abs(np.asarray(data_c[p0:p1], dtype=np.float64))
                if c_link > 0.0 and max_val > 0.0:
                    _link_slice_np(abs_p, abs_p, float(c_link), inv_mv_p1)
                if k_max <= max(g // 2, 1):
                    r_ids = np.repeat(np.arange(m_b, dtype=np.int64), rl_b)
                    c_pos = np.arange(p1 - p0, dtype=np.int64) - np.repeat(ip_b[:-1] - p0, rl_b)
                    l_pad = np.zeros((m_b, k_max), dtype=np.float64)
                    l_pad[r_ids, c_pos] = abs_p
                    l_pad.sort(axis=1)
                    s_t = torch.as_tensor(l_pad, dtype=torch.float64, device=CPU)
                else:
                    l_full = np.zeros((m_b, g), dtype=np.float64)
                    r_ids = np.repeat(np.arange(m_b, dtype=np.int64), rl_b)
                    l_full[r_ids, x_view._csr_indices[p0:p1]] = abs_p
                    l_full.sort(axis=1)
                    s_t = torch.as_tensor(l_full, dtype=torch.float64, device=CPU)
                tot_b = _linked_mass(s_t)
                tot_np[i0:i1] = tot_b.numpy()
                q_np[i0:i1] = _quantum_smooth_from_sorted(s_t, tot_b, g).numpy()

            torch.parallel_columns(_pass1_chunk, p1_slices)
        else:
            rb_sp = rb if device is CPU else max(rb, 4096)
            for i0 in range(0, n, rb_sp):
                i1 = min(n, i0 + rb_sp)
                m_b = i1 - i0
                ip_b = indptr_c[i0 : i1 + 1]
                rl_b = np.diff(ip_b)
                k_max = int(rl_b.max()) if m_b > 0 else 0
                if k_max == 0:
                    total[i0:i1] = 0.0
                    q[i0:i1] = 0.0
                elif k_max <= max(g // 2, 1):
                    p0, p1 = int(ip_b[0]), int(ip_b[-1])
                    vals_b = torch.as_tensor(data_c[p0:p1], dtype=dt_p1, device=device)
                    abs_p = apply_exposure_link(vals_b, c_link, max_val).abs()
                    r_ids = torch.as_tensor(np.repeat(np.arange(m_b, dtype=np.int64), rl_b), dtype=torch.long, device=device)
                    c_pos = torch.arange(p1 - p0, dtype=torch.long, device=device) - torch.as_tensor(
                        np.repeat(ip_b[:-1] - p0, rl_b), dtype=torch.long, device=device
                    )
                    l_pad = torch.zeros((m_b, k_max), dtype=dt_p1, device=device)
                    l_pad[r_ids, c_pos] = abs_p
                    s_abs = l_pad.sort(dim=1).values
                    tot_b = _linked_mass(s_abs)
                    total[i0:i1] = tot_b
                    q[i0:i1] = _quantum_smooth_from_sorted(s_abs, tot_b, g).double()
                    del vals_b, abs_p, r_ids, c_pos, l_pad, s_abs
                else:
                    prof_b = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_p1), c_link, max_val)
                    s_abs = prof_b.abs().sort(dim=1).values
                    tot_b = _linked_mass(s_abs)
                    total[i0:i1] = tot_b
                    q[i0:i1] = _quantum_smooth_from_sorted(s_abs, tot_b, g).double()
                    del prof_b, s_abs
    else:
        levels_p1 = np.unique(batch)
        _fuse_mu = (
            tf_idx is not None
            and len(tf_idx) >= 1
            and 10 <= g - len(tf_idx) <= 8192
            and n >= 32
            and int(levels_p1.size) <= 1
        )
        if _fuse_mu:
            _ntf_m = np.ones(g, dtype=bool)
            _ntf_m[np.asarray(tf_idx, dtype=np.int64)] = False
            _ntf_idx_p1 = np.flatnonzero(_ntf_m)
            _ntf_t_p1 = torch.as_tensor(_ntf_idx_p1, dtype=torch.long, device=device)
            _gn_p1 = float(_ntf_idx_p1.size)
            _mu_ntf_acc = torch.zeros(int(_ntf_idx_p1.size), dtype=torch.float64, device=device)
            _fast_mu_f32 = device.type == "cuda" and n > 65536 and getattr(getattr(x_view, "base", None), "dtype", None) == np.float32
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            raw_b = x_view.gpu_chunk(i0, i1, device, dtype=dt_p1)
            if _fuse_mu:
                bt_n = raw_b[:, _ntf_t_p1].float() if _fast_mu_f32 else raw_b[:, _ntf_t_p1]
                tot_n = bt_n.abs().sum(dim=1, keepdim=True)
                rt_n = bt_n / torch.where(tot_n > 0, tot_n, 1.0)
                lg_n = torch.signed_log1p(rt_n, _gn_p1) if is_native_cuda(device) else (rt_n.sign() * torch.log1p(_gn_p1 * rt_n.abs()))
                _mu_ntf_acc.add_(lg_n.double().sum(dim=0) if lg_n.dtype != torch.float64 else lg_n.sum(dim=0))
                del bt_n, tot_n, rt_n, lg_n
            prof_b = apply_exposure_link(raw_b, c_link, max_val)
            del raw_b
            s_abs = prof_b.abs().sort(dim=1).values
            tot_b = _linked_mass(s_abs)
            total[i0:i1] = tot_b
            q[i0:i1] = _quantum_smooth_from_sorted(s_abs, tot_b, g).double()
            del prof_b, s_abs
        if _fuse_mu:
            _mu_ntf_acc.div_(float(max(n, 1)))
            x_view._mu_ntf_cache = (tuple(int(t_i) for t_i in np.asarray(tf_idx, dtype=np.int64).tolist()), _mu_ntf_acc.cpu())
            del _mu_ntf_acc, _ntf_t_p1

    v_occ = (occ_sum * (float(n) - occ_sum).clamp_min(0.0)) / float(max(n * n, 1))
    v_sum = float(v_occ.sum().item())
    v_sq = float(v_occ.square().sum().item())
    g_det = (v_sum * v_sum) / max(v_sq, 1e-30) if v_sq > 0.0 else 0.0
    w_det = max(0.0, g_det - 4.0) / (max(0.0, g_det - 4.0) + 12.0)

    levels, code_np = np.unique(batch, return_inverse=True)
    code_t = torch.as_tensor(code_np, dtype=torch.long, device=device)

    # Symmetric tie-averaged quantile strata for profile_sub (mean+variance batch-harmonized when len(levels) > 1!)
    max_st = min(n, 4096)
    if len(levels) > 1:
        profile_sub = _batch_harmonize_strata(
            x_view, code_t, len(levels), c_link, max_val, max_strata=max_st, device=device, chunk_size=chunk_size,
        ).cpu()
    else:
        raw_strata = _symmetric_quantile_strata(x_view, sym_keys, max_strata=max_st, device=device, chunk_size=chunk_size)
        profile_sub = apply_exposure_link(raw_strata, c_link, max_val).cpu()
        del raw_strata
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # Full-N streamed Fano-IRLS invariant-gene exposure reference (zero row subsampling!)
    if compute_fdr and tf_idx is not None and len(tf_idx) > 0:
        w_ref, s_irls_vec, alpha_pos, p_ref_share = _stream_full_n_fano_irls(x_view, total, c_link, max_val, rb, device)
        # Exact Gamma-Poisson conjugate posterior (Gamma(2, 2) prior centered at 1.0) prevents 0-UMI reference cells from 20x 1/0.05 division spikes:
        e_ref_cnt = torch.where(q > 1e-12, p_ref_share / q.clamp_min(1e-12), 1e12) * (total > 0).to(torch.float64)
        s_irls_vec = ((e_ref_cnt * s_irls_vec + 2.0) / (e_ref_cnt + 2.0)).clamp(0.05, 20.0)
    else:
        w_ref = torch.ones(g, dtype=torch.float64, device=device)
        s_irls_vec = torch.ones(n, dtype=torch.float64, device=device)
        alpha_pos = 0.0

    res = _stream_unified_factors_and_fdr(
        x_view, total, s_irls_vec, w_ref, alpha_pos, detected, q, code_t, len(levels),
        w_det, c_link, max_val, profile_sub, rb, compute_fdr, tf_idx, device, panel_rows,
    )
    x_view.clear_gpu_cache()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res



def _signed_sqrt(x):
    if is_native(x.device):
        return ops_for(x).signed_sqrt(x)
    return x.sign() * x.abs().sqrt()


def _signed_lg(x, g):
    scale = float(max(g, 1))
    torch = ops_for(x)
    if is_native(x.device):
        return torch.signed_log1p(x, scale)
    return x.sign() * torch.log1p(scale * x.abs())


def _build_hermite2_pleio_basis(
    x_view: _ActiveColumnView,
    denom_ir_all: torch.Tensor,
    c_link: float,
    max_val: float,
    tf_t: Optional[torch.Tensor],
    rb: int,
    device: torch.device,
    log_product=None,
) -> Optional[torch.Tensor]:
    """Deterministic degree-2 Wiener-Hermite cell basis for multi-TF genome-wide pleiotropic factors.

    Identical across Primal (N >= G) and Dual (N < G), zero random numbers, O(N * 36) memory (< 10 MB),
    and identically zero on 1-parent / 2-parent regulons (`teff_tf <= 2`) and structureless/depth nulls.
    """
    torch = ops_for(device)
    n, g = x_view.shape
    if tf_t is None or int(tf_t.numel()) < 3 or n < 32:
        return None
    non_tf = torch.ones(g, dtype=torch.bool, device=device)
    non_tf[tf_t] = False
    gn = int(non_tf.sum().item())
    t = int(tf_t.numel())
    if gn < 16:
        return None
    ntf_idx = torch.where(non_tf)[0]

    dt_s = work_dtype(torch) if (device.type == "cuda" and (n * g) > 15_000_000) else torch.float64
    den_s = denom_ir_all.to(dt_s)

    # Pass A: column means & variances of log-declosed rates lg_ir = sign(rt_ir) * log1p(G * |rt_ir|)
    csr = None
    if device is CPU and x_view._csr_indptr is not None:
        packed = torch.CSRBlocks(
            x_view.shape, x_view._csr_indptr, x_view._csr_indices, x_view._csr_data,
            lambda y: apply_exposure_link(y, c_link, max_val),
        )
        csr = torch.CenteredLogRates(packed, den_s)
        s1, s2 = csr.moments()
        mu = s1 / float(n)
        var = (s2 / float(n) - mu.square()).clamp_min(0.0)
    elif log_product is not None and hasattr(log_product, "moments_and_gram"):
        mu, var = log_product.moments_and_gram(device)
    else:
        s1 = torch.zeros(g, dtype=torch.float64, device=device)
        s2 = torch.zeros(g, dtype=torch.float64, device=device)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pb = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
            rtb = pb / den_s[i0:i1, None]
            lgb = _signed_lg(rtb, g)
            s1 += lgb.sum(dim=0, dtype=torch.float64)
            s2 += lgb.square().sum(dim=0, dtype=torch.float64)
            del pb, rtb, lgb
        mu = s1 / float(n)
        var = (s2 / float(n) - mu.square()).clamp_min(0.0)
    act = var > 1e-12
    inv_std = torch.where(act, (var * float(n)).clamp_min(1e-24).rsqrt(), 0.0)
    if int(act[ntf_idx].sum().item()) < 16:
        return None
    mu_s = mu.to(dt_s)
    inv_s = inv_std.to(dt_s)

    # Pass B: deterministic TF-seeded subspace iteration on standardized non-TF matrix Z_N (without G x G allocation!)
    if log_product is not None:
        csr = log_product
    if csr is not None:
        csr.standardize(mu, inv_std)
        c_nt = csr.cross(ntf_idx, tf_t)
    else:
        c_nt = torch.zeros((gn, t), dtype=torch.float64, device=device)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pb = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
            rtb = pb / den_s[i0:i1, None]
            lgb = (_signed_lg(rtb, g) - mu_s[None, :]) * inv_s[None, :]
            c_nt.add_((lgb[:, ntf_idx].T @ lgb[:, tf_t]).double())
            del pb, rtb, lgb

    k_sub = min(36, gn - 1, t, n // 8)
    if k_sub < 1:
        return None
    # Deterministic right singular subspace of c_nt^T (t x gn) -> left vectors in R^{gn x k_sub}:
    gram_seed = (c_nt.T @ c_nt) if t <= gn else (c_nt @ c_nt.T)
    gram_seed = 0.5 * (gram_seed + gram_seed.T)
    if is_native_cuda(device):
        # The positive count is capped at k_sub. The largest k_sub values
        # suffice both for this count and for the relative rank cutoff.
        ev_s, v_s, _ = torch.spike_eigh(gram_seed, k_sub, 0)
    elif device is CPU:
        ev_s, v_s = torch.leading_eigh(gram_seed, k_sub)
    else:
        ev_s, v_s = torch.linalg.eigh(gram_seed)
    del gram_seed
    ev_s, v_s = ev_s.clamp_min(0.0).flip(0), v_s.flip(1)
    pos_s = ev_s > (1e-12 * ev_s[0].clamp_min(1e-30))
    k_act = min(int(pos_s.sum().item()), k_sub)
    if k_act == 0:
        return None
    v_ntf = v_s[:, :k_act]
    if t <= gn:
        v_ntf = (c_nt @ v_ntf) / ev_s[:k_act].sqrt()[None, :]

    for _ in range(3):
        if csr is not None:
            gv = csr.apply_gram(ntf_idx, v_ntf)
        else:
            gv = torch.zeros((gn, k_act), dtype=torch.float64, device=device)
            v_s_cur = v_ntf.to(dt_s)
            for i0 in range(0, n, rb):
                i1 = min(n, i0 + rb)
                pb = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
                rtb = pb / den_s[i0:i1, None]
                zn_b = ((_signed_lg(rtb, g) - mu_s[None, :]) * inv_s[None, :])[:, ntf_idx]
                ub = zn_b @ v_s_cur
                gv.add_((zn_b.T @ ub).double())
                del pb, rtb, zn_b, ub
        ray = 0.5 * ((v_ntf.T @ gv) + (v_ntf.T @ gv).T)
        ev_r, w_r = torch.linalg.eigh(ray)
        ev_r, w_r = ev_r.clamp_min(0.0).flip(0), w_r.flip(1)
        keep_r = ev_r > (1e-12 * ev_r[0].clamp_min(1e-30))
        if not bool(keep_r.any()):
            return None
        gv_rot = gv @ w_r[:, keep_r]
        q_orth, r_orth = torch.linalg.qr(gv_rot, mode="reduced")
        d_sgn = torch.where(torch.diagonal(r_orth) >= 0, 1.0, -1.0)
        v_ntf = q_orth * d_sgn[None, :]
        k_act = int(v_ntf.shape[1])

    # Final Rayleigh Ritz eigenvalues & cell factor scores U (n, k_act):
    u_cells = torch.empty((n, k_act), dtype=torch.float64, device=device)
    if csr is not None:
        gv = csr.apply_gram(ntf_idx, v_ntf, output=u_cells)
    else:
        gv = torch.zeros((gn, k_act), dtype=torch.float64, device=device)
        v_s_cur = v_ntf.to(dt_s)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pb = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
            rtb = pb / den_s[i0:i1, None]
            zn_b = ((_signed_lg(rtb, g) - mu_s[None, :]) * inv_s[None, :])[:, ntf_idx]
            ub = zn_b @ v_s_cur
            u_cells[i0:i1] = ub.double()
            gv.add_((zn_b.T @ ub).double())
            del pb, rtb, zn_b, ub
    ray = 0.5 * ((v_ntf.T @ gv) + (v_ntf.T @ gv).T)
    ev_f, w_f = torch.linalg.eigh(ray)
    ev_f, w_f = ev_f.clamp_min(0.0).flip(0), w_f.flip(1)
    v_ntf = v_ntf @ w_f
    u_cells = u_cells @ w_f
    del gv

    # Marchenko-Pastur Gavish-Donoho bulk edge on Z_N^T Z_N (trace = gn_act):
    gn_act = int(act[ntf_idx].sum().item())
    ms = min(n, gn_act)
    bmp = float(ms) / float(max(n, gn_act))
    om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
    r_def = min(k_act // 2, max(1, ms // 5))
    med_bulk = (max(float(gn_act) - float(ev_f[:r_def].sum().item()), 1e-8 * ms) / float(max(ms - r_def, 1))) / (1.0 + bmp / 3.0)
    tau2 = (om * om) * max(med_bulk, 1e-8)

    w_edge = ((ev_f - tau2).clamp_min(0.0)) / ev_f.clamp_min(1e-12)
    if float(w_edge.max().item()) <= 1e-4:
        return None

    # Basis-rotation-invariant non-TF gene pleiotropy & regulator participation T_eff:
    # Compute U^T Z_T to measure how many regulators participate in the factor subspace!
    ut_zt = torch.zeros((k_act, t), dtype=torch.float64, device=device)
    u_unit = u_cells / ev_f.clamp_min(1e-12).sqrt()[None, :]
    del u_cells
    if csr is not None:
        # U = Z_non_tf V / sqrt(eigenvalue). Reuse the cross product
        # instead of performing another pass through all observations.
        ut_zt = (v_ntf.T @ c_nt) / ev_f.clamp_min(1e-12).sqrt()[:, None]
    else:
        u_unit_s = u_unit.to(dt_s)
        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            pb = apply_exposure_link(x_view.gpu_chunk(i0, i1, device, dtype=dt_s), c_link, max_val)
            rtb = pb / den_s[i0:i1, None]
            zt_b = ((_signed_lg(rtb, g) - mu_s[None, :]) * inv_s[None, :])[:, tf_t]
            ut_zt.add_((u_unit_s[i0:i1].T @ zt_b).double())
            del pb, rtb, zt_b

        del u_unit_s
    del c_nt
    h_gene = (v_ntf.square() * w_edge[None, :]).sum(dim=1)
    hg1, hg2 = float(h_gene.sum().item()), float(h_gene.square().sum().item())
    pi_gene = (hg1 * hg1 / max(hg2 * float(gn_act), 1e-20)) if hg2 > 1e-20 else 0.0

    h_tf = (ut_zt.square() * w_edge[:, None]).sum(dim=0)
    ht1, ht2 = float(h_tf.sum().item()), float(h_tf.square().sum().item())
    teff_tf = (ht1 * ht1 / max(ht2, 1e-20)) if ht2 > 1e-20 else 1.0

    # Identically 0 for 1-, 2-, and 3-parent regulons (teff_tf <= 3.0); smooth -> 1 for multi-TF global latent programs!
    w_multi = max(0.0, 1.0 - 3.0 / max(teff_tf, 1.0))
    pi_null = float(gn_act + 2) / (3.0 * float(max(gn_act, 1)))
    pi_n2 = (pi_gene / max(pi_null, 1e-12)) ** 2
    w_pleio = pi_n2 / (1.0 + pi_n2)
    w_q = (w_edge * (w_multi * w_pleio)).clamp(0.0, 0.99)
    keep_q = torch.where(w_q > 0.01)[0][:32]
    if int(keep_q.numel()) == 0:
        return None

    # Build unit-norm degree-2 & degree-3 Wiener-Hermite cell basis in-place (bounded VRAM even at N = 1M+ cells!):
    uq = u_unit[:, keep_q] * math.sqrt(float(n))
    u_lin_orth, _ = torch.linalg.qr(u_unit, mode="reduced")
    del u_unit
    wq = w_q[keep_q]
    kq = int(keep_q.numel())
    max_h2 = sum((min(kq, 8) - a) if a < 8 else 1 for a in range(kq)) + kq
    spill_h2 = (device.type == "cuda") and (n > 100_000)
    h2_dt = work_dtype(torch) if spill_h2 else torch.float64
    h2_dev = torch.device("cpu") if spill_h2 else device
    psi_u = torch.empty((n, max_h2), dtype=h2_dt, device=h2_dev)
    w_cols = []
    col_i = 0
    for a in range(kq):
        b_hi = min(kq, 8) if a < 8 else (a + 1)
        for b in range(a, b_hi):
            eab = (uq[:, a] * uq[:, b]).clamp(-25.0, 25.0)
            eab = eab - eab.mean()
            eab = eab - u_lin_orth @ (u_lin_orth.T @ eab)
            nrm_ab = float(torch.linalg.vector_norm(eab).item())
            if nrm_ab > 1e-8:
                psi_u[:, col_i] = (eab / nrm_ab).to(device=h2_dev, dtype=h2_dt)
                w_cols.append(math.sqrt(float((wq[a] * wq[b]).item())))
                col_i += 1
            del eab
        e3 = (uq[:, a] * uq[:, a] * uq[:, a]).clamp(-64.0, 64.0)
        e3 = e3 - e3.mean()
        e3 = e3 - u_lin_orth @ (u_lin_orth.T @ e3)
        nrm_3 = float(torch.linalg.vector_norm(e3).item())
        if nrm_3 > 1e-8:
            psi_u[:, col_i] = (e3 / nrm_3).to(device=h2_dev, dtype=h2_dt)
            w_cols.append(float(wq[a].item()))
            col_i += 1
        del e3
    del uq, u_lin_orth
    if col_i == 0:
        del psi_u
        return None
    psi_u = psi_u[:, :col_i].contiguous() if col_i < max_h2 else psi_u
    w_vec = torch.tensor(w_cols, dtype=torch.float64, device=device).clamp(1e-4, 0.99)
    ridge_diag = (1.0 - w_vec) / w_vec
    if spill_h2:
        gram_p = torch.zeros((col_i, col_i), dtype=torch.float64, device=device)
        for s0 in range(0, n, 16384):
            pb = psi_u[s0 : min(n, s0 + 16384)].to(device=device, dtype=torch.float64)
            gram_p.add_(pb.T @ pb)
            del pb
        gram_p = 0.5 * (gram_p + gram_p.T) + torch.diag(ridge_diag)
        ev_p, v_p = torch.linalg.eigh(gram_p)
        m_h2 = v_p * ev_p.clamp_min(1e-8).rsqrt()[None, :]
        for s0 in range(0, n, 16384):
            s1 = min(n, s0 + 16384)
            pb = psi_u[s0:s1].to(device=device, dtype=torch.float64)
            psi_u[s0:s1] = (pb @ m_h2).to(device=h2_dev, dtype=h2_dt)
            del pb
        return psi_u
    gram_p = 0.5 * ((psi_u.T @ psi_u) + (psi_u.T @ psi_u).T) + torch.diag(ridge_diag)
    ev_p, v_p = torch.linalg.eigh(gram_p)
    m_h2 = v_p * ev_p.clamp_min(1e-8).rsqrt()[None, :]
    for s0 in range(0, n, 16384):
        s1 = min(n, s0 + 16384)
        psi_u[s0:s1] = psi_u[s0:s1] @ m_h2
    return psi_u


class _GramAccumulator:
    """Accumulate X.T @ X, using independent transform and GEMM tiles.

    On the host, materializing every working array at the GEMM tile width
    wastes memory; conversely, updating the whole Gram after each small tile
    spends most of its time moving the output. Pack only the final residuals
    up to the original BLAS row count, retaining the same reduction groups.
    On accelerators the transform already has that width, so no pack is needed.
    """

    def __init__(self, n, g, dtype, device, panel_rows, block_rows):
        ops = ops_for(device)
        self.gram = ops.zeros((g, g), dtype=dtype, device=device)
        self.panel = None
        self.filled = 0
        rows = min(n, panel_rows)
        if rows > block_rows:
            self.panel = ops.empty((rows, g), dtype=dtype, device=device)

    def add(self, x):
        if self.panel is None:
            a = x.to(self.gram.dtype)
            self._update(a)
            return
        while len(x):
            k = min(len(x), len(self.panel) - self.filled)
            self.panel[self.filled:self.filled+k] = x[:k]
            self.filled += k
            if self.filled == len(self.panel):
                self._consume()
            x = x[k:]

    def _update(self, a):
        if self.gram.device is CPU:
            ops_for(a).gram_update(self.gram, a)
        else:
            self.gram.addmm_(a.T, a)

    def _consume(self):
        if self.filled:
            self._update(self.panel[:self.filled])
            self.filled = 0

    def flush(self):
        self._consume()
        if self.gram.device is CPU:
            return ops_for(self.gram).gram_full(self.gram)
        return self.gram


def _stream_unified_factors_and_fdr(
    x_view: _ActiveColumnView,
    total: torch.Tensor,
    s_irls_vec: torch.Tensor,
    w_ref: torch.Tensor,
    alpha_pos: float,
    detected: torch.Tensor,
    q: torch.Tensor,
    code_t: torch.Tensor,
    n_levels: int,
    w_det: float,
    c_link: float,
    max_val: float,
    profile_sub: torch.Tensor,
    rb: int,
    compute_fdr: bool,
    tf_idx: Optional[np.ndarray],
    device: torch.device,
    panel_rows: int,
):
    """Single unified statistical representation across all (N, G): dual M x G factor when N < G, primal G x G Gram when N >= G."""
    torch = ops_for(device)
    n, g = x_view.shape
    proj = _Contrast(total, detected, code_t, w_det=w_det)
    est = _Projection(1.0 - q, code_t, n_levels, detected, w_det=w_det)
    diag_q = torch.where(q < 1.0, q * est.leverage, 0.0)
    tf_t = torch.as_tensor(tf_idx, dtype=torch.long, device=device) if (tf_idx is not None and len(tf_idx) > 0) else None
    t_len = int(tf_t.numel()) if tf_t is not None else 0
    need_fdr = bool(compute_fdr and tf_t is not None and t_len > 0)

    def _make_proj_state(n_acc: int):
        blks = []
        for grp, basis, u_det in proj.blocks:
            bg = torch.cat([basis, (math.sqrt(proj.w_det) * u_det)[:, None]], dim=1) if (u_det is not None and proj.w_det > 0.0) else basis
            kb = bg.shape[1]
            blks.append((grp, bg, [torch.zeros((kb, g), dtype=torch.float64, device=device) for _ in range(n_acc)]))
        is_single = len(blks) == 1 and int(blks[0][0].numel()) == n
        return blks, is_single

    if proj.is_legacy:
        p_blks, single_p = _make_proj_state(4)
        # pi_blks projects sq_ir, ms_ir, oc_ir orthogonal to full exposure contrast; linear IRLS-declosed rt_ir is
        # already depth-unbiased (E[X_ij / L_hat_i^IRLS] = p_j) and is centered strictly by per-batch intercepts
        # so projecting against raw library total never re-injects a Berkson collider on overdispersed high-share counts.
        pi_blks, single_pi = _make_proj_state(4) if need_fdr else ([], True)
    else:
        p_blks, single_p = [], False
        pi_blks, single_pi = [], False
        p_dim = int(proj.z_all.shape[1])
        h_z_slices = [proj.z_all[grp] for grp in proj.groups] if p_dim > 0 else []
        h_grp_bounds = proj.group_bounds
        h_int_p = [[torch.zeros((int(qi.shape[1]), g), dtype=torch.float64, device=device) for qi in proj.q_ints] for _ in range(4)]
        h_s_p = [[torch.zeros((p_dim, g), dtype=torch.float64, device=device) for _ in proj.groups] for _ in range(4)]
        h_int_pi = (
            [[torch.zeros((int(qi.shape[1]), g), dtype=torch.float64, device=device) for qi in proj.q_ints] for _ in range(4)]
            if need_fdr else None
        )
        h_s_pi = (
            [[torch.zeros((p_dim, g), dtype=torch.float64, device=device) for _ in proj.groups] for _ in range(4)]
            if need_fdr else None
        )
        raw_ss_sq = torch.zeros(g, dtype=torch.float64, device=device)
        raw_ss_lg = torch.zeros(g, dtype=torch.float64, device=device)
    riln_sum = torch.zeros((n_levels, g), dtype=torch.float64, device=device) if need_fdr else None
    riln_cnt = torch.zeros(n_levels, dtype=torch.float64, device=device) if need_fdr else None
    est_grp_acc = torch.zeros((n_levels, g), dtype=torch.float64, device=device)
    est_ur_acc = torch.zeros(g, dtype=torch.float64, device=device)

    # Smooth de-closed exposure denominator: equals total * s_irls on nonnegative compositions (alpha_pos = 1)
    # and 1.0 on centered signed linear SCMs (alpha_pos = 0, avoiding 1/sum|X| collider artifacts without subsampling!)
    tot_pos_m = total > 0
    tot_mean_ir = float(total[tot_pos_m].mean().item()) if bool(tot_pos_m.any()) else 1.0
    denom_ir_all = (1.0 - alpha_pos) * tot_mean_ir + alpha_pos * (torch.where(tot_pos_m, total, tot_mean_ir) * s_irls_vec)
    single_gram_vram = g > 8192
    def store(gram):
        return gram if is_native_cuda(device) and not single_gram_vram else gram.cpu()
    dt_s = work_dtype(torch) if (device.type == "cuda" and (n * g) > 15_000_000) else torch.float64
    def _projection_tiles(row_limit=None):
        if device is CPU and x_view._csr_indptr is not None:
            blocks = torch.CSRBlocks(x_view.shape, x_view._csr_indptr, x_view._csr_indices,
                                     x_view._csr_data, lambda v: v)
            for sl, ptr, cols, raw in blocks.blocks(row_limit):
                x = torch.SparseRows(ptr, cols, raw, g)
                y = apply_exposure_link(x.values, c_link, max_val)
                yield sl.start, sl.stop, x, x.with_values(y)
        else:
            for i in range(0, n, rb):
                j = min(n, i + rb)
                x = x_view.gpu_chunk(i, j, device, dtype=dt_s)
                yield i, j, x, apply_exposure_link(x, c_link, max_val)

    def _dense(x):
        if device is CPU and isinstance(x, torch.SparseRows):
            return x.dense()
        return x

    def _cross(a, b):
        if device is CPU:
            aa, bb = np.asarray(a), np.asarray(b)
            workers = min(torch.active_threads(), max(1, aa.size // 262_144))
            if workers > 1 and aa.ndim == 2:
                ncols = aa.shape[1]
                out = np.empty(ncols, dtype=np.float64)
                step = max(1, (ncols + workers - 1) // workers)
                panels = [slice(c0, min(ncols, c0 + step)) for c0 in range(0, ncols, step)]
                def _col_dot(sl):
                    out[sl] = np.einsum('ij,ij->j', aa[:, sl], bb[:, sl])
                torch.parallel_columns(_col_dot, panels)
                return torch.as_tensor(out)
            return torch.as_tensor(np.einsum('ij,ij->j', aa, bb))
        if is_native_cuda(device):
            return torch.inner(a,b,dim=0)
        return (a * b).sum(dim=0, dtype=torch.float64)


    def _inner(x, y):
        if device is CPU:
            xx, yy = np.asarray(x), np.asarray(y)
            workers = torch.active_threads()
            if workers > 1 and xx.ndim == 2 and xx.size >= 262_144:
                # Deterministic row-band reduction (thread-count independent)
                m_r = xx.shape[0]
                step = max(16, (m_r + 63) // 64)
                panels = [slice(r0, min(m_r, r0 + step)) for r0 in range(0, m_r, step)]
                parts = torch.parallel_columns(lambda sl: float(np.einsum('ij,ij->', xx[sl], yy[sl])), panels)
                return float(sum(parts))
            return np.einsum('ij,ij->', xx, yy)
        if is_native_cuda(device):
            return torch.inner(x,y)
        return (x * y).sum(dtype=torch.float64)

    def _norm_sq(x):
        if is_native_cuda(device):
            return torch.inner(x, x, dim=0)
        return x.square().sum(dim=0, dtype=torch.float64)

    log_product = None
    if need_fdr and is_native(device) and n >= g and not single_gram_vram and (g <= 2048 if device is CPU else True) and proj.is_legacy:
        if is_native_cuda(device):
            _den_ir_lg = denom_ir_all.to(dt_s)
            def log_blocks():
                for i in range(0, n, rb):
                    j = min(n, i + rb)
                    blk = x_view.gpu_chunk(i, j, device, dtype=dt_s)
                    _, _, lg_b, _, _ = torch.rate_views(blk, _den_ir_lg[i:j], c_link, max_val, None, False, False)
                    del blk
                    yield slice(i, j), lg_b
        else:
            def log_blocks():
                for i, j, _, y in _projection_tiles(rb):
                    yield slice(i, j), _dense(_signed_lg(y / denom_ir_all[i:j, None], g))
        log_product = torch.LogGram(n, g, log_blocks)
    b_h2 = _build_hermite2_pleio_basis(x_view, denom_ir_all, c_link, max_val, tf_t, rb, device, log_product=log_product) if need_fdr else None
    if log_product is not None and log_product.gram is None:
        log_product = None
    lp_box = [log_product]
    del log_product
    kh2 = int(b_h2.shape[1]) if b_h2 is not None else 0
    h2_acc_sq = torch.zeros((kh2, g), dtype=torch.float64, device=device) if kh2 > 0 else None
    h2_acc_ln = torch.zeros((kh2, g), dtype=torch.float64, device=device) if kh2 > 0 else None
    h2_acc_lg = torch.zeros((kh2, g), dtype=torch.float64, device=device) if kh2 > 0 else None

    tot_safe_s = torch.where(total > 0, total, 1.0).to(dt_s)
    den_ir_s = denom_ir_all.to(dt_s)
    w_ref_s = w_ref.to(dt_s)
    est_ur_s = (est.u * est.root).to(dt_s)
    est_unr_s = (est.unit * est.root).to(dt_s)
    b_h2_s = (b_h2 if b_h2.device.type == 'cpu' else b_h2.to(dt_s)) if (kh2 > 0 and b_h2 is not None) else None

    native_cuda = is_native_cuda(device)
    def _raw_tiles(row_limit=None):
        if native_cuda:
            for i in range(0, n, rb):
                j = min(n, i + rb)
                yield i, j, x_view.gpu_chunk(i, j, device, dtype=dt_s), None
        else:
            yield from _projection_tiles(row_limit)

    for i0, i1, blk, prof_b in _raw_tiles():
        if native_cuda:
            rt_b, sq_b, lg_b, ms_b, oc_b = torch.rate_views(blk, tot_safe_s[i0:i1], c_link, max_val, None, True, w_det > 0.0)
        else:
            rt_b = prof_b / tot_safe_s[i0:i1, None]
            sq_b = _signed_sqrt(rt_b)
            lg_b = _signed_lg(rt_b, g)
            ms_b = rt_b.abs()
            oc_b = (blk != 0).to(dt_s)

        if proj.is_legacy:
            if single_p:
                _, bg, accs = p_blks[0]; bb = bg[i0:i1].to(dt_s)
                accs[0].add_((bb.T @ sq_b).double()); accs[1].add_((bb.T @ lg_b).double()); accs[2].add_((bb.T @ ms_b).double())
                if w_det > 0.0: accs[3].add_((bb.T @ oc_b).double())
            else:
                for grp, bg, accs in p_blks:
                    m_in = (grp >= i0) & (grp < i1)
                    if bool(m_in.any()):
                        loc = grp[m_in] - i0; bb = bg[m_in].to(dt_s)
                        accs[0].add_((bb.T @ sq_b[loc]).double()); accs[1].add_((bb.T @ lg_b[loc]).double()); accs[2].add_((bb.T @ ms_b[loc]).double())
                        if w_det > 0.0: accs[3].add_((bb.T @ oc_b[loc]).double())
        else:
            raw_ss_sq += _norm_sq(sq_b)
            raw_ss_lg += _norm_sq(lg_b)
            for bi, (grp, qi) in enumerate(zip(proj.groups, proj.q_ints)):
                g0, g1 = h_grp_bounds[bi]
                if g1 < i0 or g0 >= i1:
                    continue
                m_in = (grp >= i0) & (grp < i1)
                if bool(m_in.any()):
                    loc = grp[m_in] - i0
                    qi_s = qi[m_in].to(dt_s)
                    sq_l, lg_l, ms_l = sq_b[loc], lg_b[loc], ms_b[loc]
                    h_int_p[0][bi].add_((qi_s.T @ sq_l).double())
                    h_int_p[1][bi].add_((qi_s.T @ lg_l).double())
                    h_int_p[2][bi].add_((qi_s.T @ ms_l).double())
                    if w_det > 0.0:
                        h_int_p[3][bi].add_((qi_s.T @ oc_b[loc]).double())
                    if p_dim > 0:
                        zb_s = h_z_slices[bi][m_in].to(dt_s)
                        h_s_p[0][bi].add_((zb_s.T @ sq_l).double())
                        h_s_p[1][bi].add_((zb_s.T @ lg_l).double())
                        h_s_p[2][bi].add_((zb_s.T @ ms_l).double())
                        if w_det > 0.0:
                            h_s_p[3][bi].add_((zb_s.T @ oc_b[loc]).double())
        del ms_b

        if need_fdr:
            if native_cuda:
                rt_ir, sq_ir, lg_ir, ms_ir, oc_ir = torch.rate_views(blk, den_ir_s[i0:i1], c_link, max_val, w_ref_s, True, w_det > 0.0)
            else:
                rt_ir = prof_b / den_ir_s[i0:i1, None]
                sq_ir = _signed_sqrt(rt_ir)
                lg_ir = _signed_lg(rt_ir, g)
                ms_ir = rt_ir.abs() * w_ref_s[None, :]
                oc_ir = oc_b * w_ref_s[None, :]
            if n_levels == 1:
                riln_sum[0] += rt_ir.sum(dim=0, dtype=torch.float64)
                riln_cnt[0] += float(i1 - i0)
            else:
                c_ir = code_t[i0:i1]
                for lv in range(n_levels):
                    ml = c_ir == lv
                    if bool(ml.any()):
                        riln_sum[lv] += rt_ir[ml].sum(dim=0, dtype=torch.float64)
                        riln_cnt[lv] += float(ml.sum().item())
            if proj.is_legacy:
                if single_pi:
                    _, bgi, acci = pi_blks[0]; bbi = bgi[i0:i1].to(dt_s)
                    acci[0].add_((bbi.T @ sq_ir).double()); acci[1].add_((bbi.T @ lg_ir).double()); acci[2].add_((bbi.T @ ms_ir).double())
                    if w_det > 0.0: acci[3].add_((bbi.T @ oc_ir).double())
                else:
                    for grp, bgi, acci in pi_blks:
                        m_in = (grp >= i0) & (grp < i1)
                        if bool(m_in.any()):
                            loc = grp[m_in] - i0; bbi = bgi[m_in].to(dt_s)
                            acci[0].add_((bbi.T @ sq_ir[loc]).double()); acci[1].add_((bbi.T @ lg_ir[loc]).double()); acci[2].add_((bbi.T @ ms_ir[loc]).double())
                            if w_det > 0.0: acci[3].add_((bbi.T @ oc_ir[loc]).double())
            else:
                for bi, (grp, qi) in enumerate(zip(proj.groups, proj.q_ints)):
                    g0, g1 = h_grp_bounds[bi]
                    if g1 < i0 or g0 >= i1:
                        continue
                    m_in = (grp >= i0) & (grp < i1)
                    if bool(m_in.any()):
                        loc = grp[m_in] - i0
                        qi_s = qi[m_in].to(dt_s)
                        sq_l, lg_l, ms_l = sq_ir[loc], lg_ir[loc], ms_ir[loc]
                        h_int_pi[0][bi].add_((qi_s.T @ sq_l).double())
                        h_int_pi[1][bi].add_((qi_s.T @ lg_l).double())
                        h_int_pi[2][bi].add_((qi_s.T @ ms_l).double())
                        if w_det > 0.0:
                            h_int_pi[3][bi].add_((qi_s.T @ oc_ir[loc]).double())
                        if p_dim > 0:
                            zb_s = h_z_slices[bi][m_in].to(dt_s)
                            h_s_pi[0][bi].add_((zb_s.T @ sq_l).double())
                            h_s_pi[1][bi].add_((zb_s.T @ lg_l).double())
                            h_s_pi[2][bi].add_((zb_s.T @ ms_l).double())
                            if w_det > 0.0:
                                h_s_pi[3][bi].add_((zb_s.T @ oc_ir[loc]).double())
            if kh2 > 0 and b_h2_s is not None:
                bh = b_h2_s[i0:i1].to(device=device, dtype=dt_s) if b_h2_s.device.type == "cpu" else b_h2_s[i0:i1]
                h2_acc_sq.add_((bh.T @ sq_ir).double())
                h2_acc_ln.add_((bh.T @ rt_ir).double())
                h2_acc_lg.add_((bh.T @ lg_ir).double())
            del rt_ir, sq_ir, lg_ir, ms_ir, oc_ir

        est_ur_acc += (est_ur_s[i0:i1, None] * rt_b).sum(dim=0, dtype=torch.float64)
        u_chunk = est_unr_s[i0:i1, None] * rt_b
        c_chunk = code_t[i0:i1]
        for lv in range(n_levels):
            ml = c_chunk == lv
            if bool(ml.any()): est_grp_acc[lv] += u_chunk[ml].sum(dim=0, dtype=torch.float64)
        del blk, prof_b, rt_b, sq_b, lg_b, oc_b, u_chunk

    # Finalize multi-batch hierarchical contrast operator & resolved (grp, bg, coefs) blocks BEFORE h2_pack & Primal/Dual branch
    if not proj.is_legacy:
        ss_int_sq = torch.zeros(g, dtype=torch.float64, device=device)
        ss_int_lg = torch.zeros(g, dtype=torch.float64, device=device)
        for a_sq, a_lg in zip(h_int_p[0], h_int_p[1]):
            ss_int_sq += a_sq.square().sum(dim=0)
            ss_int_lg += a_lg.square().sum(dim=0)
        sst_sq = (raw_ss_sq - ss_int_sq).clamp_min(0.0)
        sst_lg = (raw_ss_lg - ss_int_lg).clamp_min(0.0)
        rho_modes = proj.estimate_eb_rho(h_s_p[0], sst_sq, raw_ss_sq, h_s_p[1], sst_lg, raw_ss_lg)
        proj.finalize_hierarchical(rho_modes=rho_modes)
        p_blks = proj.build_resolved_blocks(h_int_p, h_s_p)
        if need_fdr:
            pi_blks = proj.build_resolved_blocks(h_int_pi, h_s_pi)
        del ss_int_sq, ss_int_lg, sst_sq, sst_lg, raw_ss_sq, raw_ss_lg
        del h_int_p, h_s_p, h_int_pi, h_s_pi, h_z_slices, h_grp_bounds

    # Exact algebraic linear identity for est_u_acc (eliminates full streaming pass with 0.0 drift!)
    est_u_acc = est_ur_acc
    for lv in range(n_levels):
        ml = code_t == lv
        if bool(ml.any()):
            est_u_acc = est_u_acc - float((est.u[ml] * est.unit[ml]).sum().item()) * est_grp_acc[lv]

    # Exact algebraic linear identity for h2_acc_sq, h2_acc_ln, h2_acc_lg (eliminates second full streaming pass!)
    riln_mean = (riln_sum / riln_cnt.clamp_min(1.0)[:, None]) if need_fdr else None
    if kh2 > 0 and b_h2 is not None:
        h2_cpu = b_h2.device.type == "cpu"
        if n_levels == 1:
            b_sum = b_h2.sum(dim=0, keepdim=True, dtype=torch.float64).to(device) if h2_cpu else b_h2.sum(dim=0, keepdim=True)
            h2_acc_ln = h2_acc_ln - b_sum.T @ riln_mean[0:1]
        else:
            code_h2 = code_t.cpu() if h2_cpu else code_t
            for lv in range(n_levels):
                ml = code_h2 == lv
                if bool(ml.any()):
                    b_sum = b_h2[ml].sum(dim=0, keepdim=True, dtype=torch.float64).to(device) if h2_cpu else b_h2[ml].sum(dim=0, keepdim=True)
                    h2_acc_ln = h2_acc_ln - b_sum.T @ riln_mean[lv : lv + 1]
        if single_pi:
            _, bgi, acci = pi_blks[0]
            if h2_cpu:
                bt_b = torch.zeros((kh2, int(bgi.shape[1])), dtype=torch.float64, device=device)
                for s0 in range(0, n, 16384):
                    s1 = min(n, s0 + 16384)
                    bt_b.add_(b_h2[s0:s1].to(device=device, dtype=torch.float64).T @ bgi[s0:s1])
            else:
                bt_b = b_h2.T @ bgi
            h2_acc_sq = h2_acc_sq - bt_b @ acci[0]
            h2_acc_lg = h2_acc_lg - bt_b @ acci[1]
        else:
            for grp, bgi, acci in pi_blks:
                grp_h = grp.cpu() if h2_cpu else grp
                bt_b = b_h2[grp_h].to(device=device, dtype=torch.float64).T @ bgi if h2_cpu else (b_h2[grp].T @ bgi)
                h2_acc_sq = h2_acc_sq - bt_b @ acci[0]
                h2_acc_lg = h2_acc_lg - bt_b @ acci[1]
    h2_pack = (b_h2, h2_acc_sq, h2_acc_ln, h2_acc_lg) if kh2 > 0 else None


    if n < g:
        return _dual_exact_factors_and_fdr(
            x_view, total, denom_ir_all, w_ref, alpha_pos, est, diag_q, est_grp_acc, est_u_acc,
            code_t, n_levels, riln_mean, proj, p_blks, single_p, pi_blks, single_pi, w_det, c_link, max_val, profile_sub, rb, need_fdr, tf_t, device,
            h2_pack=h2_pack,
        )

    # Primal streaming Gram path (FP32 Tensor Cores on large GPU workloads; one Gram at a time when G > 4,096)
    use_f32_gram = (g > 1800) or (device.type == "cuda" and (n * g) > 15_000_000)
    g_dt = work_dtype(torch) if use_f32_gram else torch.float64

    nrm_sq_in = torch.zeros(g, dtype=torch.float64, device=device); nrm_sq_raw = torch.zeros(g, dtype=torch.float64, device=device)
    nrm_lg_in = torch.zeros(g, dtype=torch.float64, device=device); nrm_lg_raw = torch.zeros(g, dtype=torch.float64, device=device)
    cov = torch.zeros((2, 2), dtype=torch.float64, device=device)
    cross_sq = torch.zeros((g, 2), dtype=torch.float64, device=device)
    cross_lg = torch.zeros((g, 2), dtype=torch.float64, device=device)
    v_var_acc = torch.zeros(g, dtype=torch.float64, device=device)
    d_noise_acc = torch.zeros(g, dtype=torch.float64, device=device)

    gram_sq = _GramAccumulator(n, g, g_dt, device, panel_rows, rb)
    gram_lg = None if single_gram_vram else _GramAccumulator(n, g, g_dt, device, panel_rows, rb)

    p_blks_s = [(grp, bg.to(dt_s), [a.to(dt_s) for a in accs]) for grp, bg, accs in p_blks]
    depth = torch.ResidualPanels(p_blks_s, n, g, rb, w_det) if device is CPU else None
    est_root_s = est.root.to(dt_s)
    est_unit_s = est.unit.to(dt_s)
    est_u_s = est.u.to(dt_s)
    est_grp_s = est_grp_acc.to(dt_s)
    est_u_acc_s = est_u_acc.to(dt_s)
    diag_q_s = diag_q.to(dt_s)

    for i0, i1, blk, prof_b in _raw_tiles(rb):
        if native_cuda:
            rt_b, sq_b, lg_b, ms_b, oc_b = torch.rate_views(blk, tot_safe_s[i0:i1], c_link, max_val, None, True, w_det > 0.0)
        else:
            rt_b = prof_b / tot_safe_s[i0:i1, None]
            sq_b = _signed_sqrt(rt_b)
            lg_b = _signed_lg(rt_b, g)
            ms_b = rt_b.abs()
            oc_b = (blk != 0).to(dt_s)

        nrm_sq_in += _norm_sq(sq_b); nrm_lg_in += _norm_sq(lg_b)
        if depth is not None:
            rsq, rlg, rms_b, roc_b = depth.project(i0, (sq_b, lg_b, ms_b, oc_b))
        elif single_p:
            _, bg_s, accs_s = p_blks_s[0]; bb = bg_s[i0:i1]
            if native_cuda:
                rsq = torch.add_product(sq_b, bb, accs_s[0], alpha=-1.0)
                rlg = torch.add_product(lg_b, bb, accs_s[1], alpha=-1.0)
                rms_b = torch.add_product(ms_b, bb, accs_s[2], alpha=-1.0)
                roc_b = torch.add_product(oc_b, bb, accs_s[3], alpha=-1.0).mul_(w_det) if w_det > 0.0 else torch.zeros_like(rms_b)
            else:
                rsq = sq_b.sub_(bb @ accs_s[0])
                rlg = lg_b.sub_(bb @ accs_s[1])
                rms_b = ms_b.sub_(bb @ accs_s[2])
                roc_b = oc_b.sub_(bb @ accs_s[3]).mul_(w_det) if w_det > 0.0 else torch.zeros_like(rms_b)
        else:
            rsq = _dense(sq_b).clone(); rlg = _dense(lg_b).clone(); rms_b = _dense(rt_b.abs())
            roc_b = _dense(w_det * oc_b) if w_det > 0.0 else torch.zeros_like(rms_b)
            for grp, bg_s, accs_s in p_blks_s:
                m_in = (grp >= i0) & (grp < i1)
                if bool(m_in.any()):
                    loc = grp[m_in] - i0; bb = bg_s[m_in]
                    rsq[loc] -= bb @ accs_s[0]; rlg[loc] -= bb @ accs_s[1]; rms_b[loc] -= bb @ accs_s[2]
                    if w_det > 0.0: roc_b[loc] -= w_det * (bb @ accs_s[3])

        nrm_sq_raw += _cross(rsq, rsq); nrm_lg_raw += _cross(rlg, rlg)
        gram_sq.add(rsq)
        if gram_lg is not None:
            gram_lg.add(rlg)

        cov[0, 0] += _inner(rms_b, rms_b); cov[0, 1] += _inner(rms_b, roc_b); cov[1, 1] += _inner(roc_b, roc_b)
        cross_sq[:, 0] += _cross(rms_b, rsq); cross_sq[:, 1] += _cross(roc_b, rsq)
        cross_lg[:, 0] += _cross(rms_b, rlg); cross_lg[:, 1] += _cross(roc_b, rlg)

        del blk, prof_b, sq_b, lg_b, oc_b, rsq, rlg, rms_b, roc_b
        dq_b = diag_q_s[i0:i1]
        if is_native_cuda(device):
            vv, nn = torch.dispersion(rt_b, est_root_s[i0:i1], est_unit_s[i0:i1],
                                      code_t[i0:i1], est_grp_s, est_u_s[i0:i1], est_u_acc_s, dq_b)
            v_var_acc += vv
            d_noise_acc += nn
        elif device is CPU and isinstance(rt_b, torch.SparseRows):
            # Exact algebraic identity for sum_i (a_i R_ij - u_i g_{c_i,j} - v_i h_j)^2 in O(nnz_tile), zero (m, G) dense copy!
            a_i = np.asarray(est_root_s[i0:i1], dtype=np.float64)
            u_i = np.asarray(est_unit_s[i0:i1], dtype=np.float64)
            v_i = np.asarray(est_u_s[i0:i1], dtype=np.float64)
            dq_i = np.asarray(dq_b, dtype=np.float64)
            c_i = np.asarray(code_t[i0:i1], dtype=np.int64)
            grp_np = np.asarray(est_grp_s, dtype=np.float64)
            h_np = np.asarray(est_u_acc_s, dtype=np.float64)
            rows_r = rt_b.index[0]
            cols_r = rt_b.index[1] - rows_r * g
            vals_r = rt_b.values
            m_tile = i1 - i0
            a_r = a_i[rows_r]
            g_r = grp_np[0, cols_r] if n_levels == 1 else grp_np[c_i[rows_r], cols_r]
            b_nz = u_i[rows_r] * g_r + v_i[rows_r] * h_np[cols_r]
            res_nz = a_r * vals_r - b_nz
            # Direct sum of squares over nonzeros (strictly >= 0, zero cancellation even at 1e-10 jitter!)
            vv_nz = np.bincount(cols_r, weights=res_nz * res_nz + dq_i[rows_r] * (vals_r * vals_r), minlength=g)
            b2_nz = np.bincount(cols_r, weights=b_nz * b_nz, minlength=g)
            nz_cnt = np.bincount(cols_r, minlength=g)
            b2_all = float(np.dot(v_i, v_i)) * (h_np * h_np)
            if n_levels == 1:
                g0 = grp_np[0]
                b2_all += float(np.dot(u_i, u_i)) * (g0 * g0) + 2.0 * float(np.dot(u_i, v_i)) * (g0 * h_np)
            else:
                for lv in range(n_levels):
                    ml = c_i == lv
                    if np.any(ml):
                        glv = grp_np[lv]
                        b2_all += float(np.dot(u_i[ml], u_i[ml])) * (glv * glv) + 2.0 * float(np.dot(u_i[ml], v_i[ml])) * (glv * h_np)
            # Zero-entry sum_i b_ij^2 is identically 0 when all rows are nonzero and strictly non-negative otherwise
            vv_zero = np.where(nz_cnt < m_tile, np.maximum(b2_all - b2_nz, 0.0), 0.0)
            v_var_acc += torch.as_tensor(vv_nz + vv_zero)
            d_noise_acc += torch.as_tensor(np.bincount(cols_r, weights=dq_i[rows_r] * np.abs(vals_r), minlength=g))
        else:
            xr_root = est_root_s[i0:i1, None] * rt_b - est_unit_s[i0:i1, None] * est_grp_s[code_t[i0:i1]]
            est_r = xr_root - est_u_s[i0:i1, None] * est_u_acc_s[None, :]
            v_var_acc += _cross(est_r, est_r) + (dq_b[:, None] * rt_b.square()).sum(dim=0, dtype=torch.float64)
            d_noise_acc += (dq_b[:, None] * rt_b.abs()).sum(dim=0, dtype=torch.float64)
            del xr_root, est_r
        del rt_b

    del depth
    cov[1, 0] = cov[0, 1]
    tol = torch.finfo(torch.float64).eps * max(n, 1)
    good_sq = nrm_sq_raw.sqrt() > tol * nrm_sq_in.sqrt()
    good_lg = nrm_lg_raw.sqrt() > tol * nrm_lg_in.sqrt()
    comp_sq = _radial_completion(cov, torch.where(good_sq[:, None], cross_sq, 0.0), n)
    comp_lg = _radial_completion(cov, torch.where(good_lg[:, None], cross_lg, 0.0), n)
    dim = (
        max(1, n - proj.rank + int(comp_sq.shape[0]))
        if n_levels <= 1
        else max(1, min(n, int(round(proj.n_satt)) + int(comp_sq.shape[0])))
    )

    def _fin_gram_inplace(accum, nrm_raw, good, comp):
        gram = accum.flush()
        gram.diagonal().copy_(nrm_raw.to(gram.dtype))
        bad = ~good
        if bool(bad.any()):
            gram[bad, :] = 0.0
            gram[:, bad] = 0.0
        tot_s = torch.where(good, nrm_raw, 0.0) + comp.square().sum(dim=0)
        if comp.shape[0] > 0:
            ct = comp.to(gram.dtype)
            gram.addmm_(ct.T, ct)
            del ct
        inv = torch.where(tot_s > 0, tot_s.rsqrt(), 0.0)
        inv_g = inv.to(gram.dtype)
        gram.mul_(inv_g[:, None]).mul_(inv_g[None, :])
        return gram, inv

    gram_sq, _ = _fin_gram_inplace(gram_sq, nrm_sq_raw, good_sq, comp_sq)
    gram_sq_cpu = store(gram_sq)
    del gram_sq
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if single_gram_vram:
        gram_lg = _GramAccumulator(n, g, g_dt, device, panel_rows, rb)
        for i0, i1, blk, prof_b in _raw_tiles(rb):
            if native_cuda:
                _, _, lg_b, _, _ = torch.rate_views(blk, tot_safe_s[i0:i1], c_link, max_val, None, False, False)
            else:
                rt_b = prof_b / tot_safe_s[i0:i1, None]
                lg_b = _signed_lg(rt_b, g)
            if single_p:
                _, bg, accs = p_blks[0]; rlg = lg_b - bg[i0:i1].to(dt_s) @ accs[1].to(dt_s)
            else:
                rlg = _dense(lg_b).clone()
                for grp, bg, accs in p_blks:
                    m_in = (grp >= i0) & (grp < i1)
                    if bool(m_in.any()): rlg[grp[m_in] - i0] -= bg[m_in].to(dt_s) @ accs[1].to(dt_s)
            gram_lg.add(rlg)
            del blk, prof_b, lg_b, rlg

    gram_lg, _ = _fin_gram_inplace(gram_lg, nrm_lg_raw, good_lg, comp_lg)
    gram_lg_cpu = store(gram_lg)
    del gram_lg
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scale = torch.where(good_sq & (nrm_sq_raw > 0), torch.where(good_lg, nrm_lg_raw, 0.0).sqrt() / math.sqrt(max(n, 1)), 0.0)
    e = _reliability(v_var_acc, d_noise_acc, est.dim)

    def _build_irls_grams():
        log_product = lp_box[0]
        lp_box[0] = None
        # These channels share only the compact projection state with the
        # fit. On the host let the response Grams and spectrum die first.
        # They are still evaluated once over every observation.
        ni_sq_in = torch.zeros(g, dtype=torch.float64, device=device); ni_sq_raw = torch.zeros(g, dtype=torch.float64, device=device)
        ni_ln_in = torch.zeros(g, dtype=torch.float64, device=device); ni_ln_raw = torch.zeros(g, dtype=torch.float64, device=device)
        ni_lg_in = torch.zeros(g, dtype=torch.float64, device=device); ni_lg_raw = torch.zeros(g, dtype=torch.float64, device=device)
        cov_i = torch.zeros((2, 2), dtype=torch.float64, device=device)
        cr_isq = torch.zeros((g, 2), dtype=torch.float64, device=device)
        cr_iln = torch.zeros((g, 2), dtype=torch.float64, device=device)
        cr_ilg = torch.zeros((g, 2), dtype=torch.float64, device=device)
        dt_vws = work_dtype(torch) if (t_len * g > 10_000_000) else torch.float64
        vw_sq_num = torch.zeros((t_len, g), dtype=dt_vws, device=device)
        vw_rt_num = torch.zeros((t_len, g), dtype=dt_vws, device=device)
        rt2_sum = torch.zeros(g, dtype=torch.float64, device=device)

        g_isq = _GramAccumulator(n, g, g_dt, device, panel_rows, rb)
        g_iln = None if single_gram_vram else _GramAccumulator(n, g, g_dt, device, panel_rows, rb)
        if log_product is not None:
            log_product.residualize(pi_blks, h2_pack)
            g_ilg = log_product
        else:
            g_ilg = None if single_gram_vram else _GramAccumulator(n, g, g_dt, device, panel_rows, rb)

        pi_blks_s = [(grp, bgi.to(dt_s), [a.to(dt_s) for a in acci]) for grp, bgi, acci in pi_blks]
        depth_i = torch.ResidualPanels(pi_blks_s, n, g, rb, w_det) if device is CPU else None
        riln_mean_s = riln_mean.to(dt_s)
        h2_pack_s = ((h2_pack[0] if h2_pack[0].device.type == 'cpu' else h2_pack[0].to(dt_s)), h2_pack[1].to(dt_s), h2_pack[2].to(dt_s), h2_pack[3].to(dt_s)) if h2_pack is not None else None

        for i0, i1, blk, prof_b in _raw_tiles(rb):
            if native_cuda:
                rt_ir, sq_ir, lg_ir, ms_ir, oc_ir = torch.rate_views(blk, den_ir_s[i0:i1], c_link, max_val, w_ref_s, True, w_det > 0.0)
            else:
                rt_ir = prof_b / den_ir_s[i0:i1, None]
                sq_ir = _signed_sqrt(rt_ir)
                lg_ir = _signed_lg(rt_ir, g)
                ms_ir = rt_ir.abs() * w_ref_s[None, :]
                oc_ir = (blk != 0).to(dt_s) * w_ref_s[None, :]

            ni_sq_in += _norm_sq(sq_ir); ni_ln_in += _norm_sq(rt_ir); ni_lg_in += _norm_sq(lg_ir)
            riln = (rt_ir - riln_mean_s[0]) if n_levels == 1 else (rt_ir - riln_mean_s[code_t[i0:i1]])
            if depth_i is not None:
                risq, rilg, rims, rioc = depth_i.project(i0, (sq_ir, lg_ir, ms_ir, oc_ir))
            elif single_pi:
                _, bgi_s, acci_s = pi_blks_s[0]; bbi = bgi_s[i0:i1]
                if native_cuda:
                    risq = torch.add_product(sq_ir, bbi, acci_s[0], alpha=-1.0)
                    rilg = torch.add_product(lg_ir, bbi, acci_s[1], alpha=-1.0)
                    rims = torch.add_product(ms_ir, bbi, acci_s[2], alpha=-1.0)
                    rioc = torch.add_product(oc_ir, bbi, acci_s[3], alpha=-1.0).mul_(w_det) if w_det > 0.0 else torch.zeros_like(rims)
                else:
                    risq = sq_ir.sub_(bbi @ acci_s[0])
                    rilg = lg_ir.sub_(bbi @ acci_s[1])
                    rims = ms_ir.sub_(bbi @ acci_s[2])
                    rioc = oc_ir.sub_(bbi @ acci_s[3]).mul_(w_det) if w_det > 0.0 else torch.zeros_like(rims)
            else:
                risq = _dense(sq_ir).clone(); rilg = _dense(lg_ir).clone(); rims = _dense(ms_ir).clone()
                rioc = _dense(w_det * oc_ir) if w_det > 0.0 else torch.zeros_like(rims)
                for grp, bgi_s, acci_s in pi_blks_s:
                    m_in = (grp >= i0) & (grp < i1)
                    if bool(m_in.any()):
                        loc = grp[m_in] - i0; bbi = bgi_s[m_in]
                        risq[loc] -= bbi @ acci_s[0]; rilg[loc] -= bbi @ acci_s[1]; rims[loc] -= bbi @ acci_s[2]
                        if w_det > 0.0: rioc[loc] -= w_det * (bbi @ acci_s[3])

            if log_product is not None:
                log_product.adjust(i0, rilg)
            if h2_pack_s is not None:
                bh = h2_pack_s[0][i0:i1].to(device=device, dtype=dt_s) if h2_pack_s[0].device.type == "cpu" else h2_pack_s[0][i0:i1]
                if device is CPU:
                    for value, coef in zip((risq, riln, rilg), h2_pack_s[1:]):
                        torch.add_product(value, bh, coef, alpha=-1.)
                elif native_cuda:
                    torch.add_product(risq, bh, h2_pack_s[1], alpha=-1.0)
                    torch.add_product(riln, bh, h2_pack_s[2], alpha=-1.0)
                    torch.add_product(rilg, bh, h2_pack_s[3], alpha=-1.0)
                else:
                    risq.sub_(bh @ h2_pack_s[1])
                    riln.sub_(bh @ h2_pack_s[2])
                    rilg.sub_(bh @ h2_pack_s[3])
            ni_sq_raw += _cross(risq, risq); ni_ln_raw += _cross(riln, riln); ni_lg_raw += _cross(rilg, rilg)
            g_isq.add(risq)
            if g_iln is not None:
                g_iln.add(riln)
            if g_ilg is not None and log_product is None:
                g_ilg.add(rilg)

            cov_i[0, 0] += _inner(rims, rims); cov_i[0, 1] += _inner(rims, rioc); cov_i[1, 1] += _inner(rioc, rioc)
            cr_isq[:, 0] += _cross(rims, risq); cr_isq[:, 1] += _cross(rioc, risq)
            cr_iln[:, 0] += _cross(rims, riln); cr_iln[:, 1] += _cross(rioc, riln)
            cr_ilg[:, 0] += _cross(rims, rilg); cr_ilg[:, 1] += _cross(rioc, rilg)

            del blk, prof_b, sq_ir, lg_ir, ms_ir, oc_ir, riln, rilg, rims, rioc
            # The Gram updates have consumed the residuals; only their
            # squares enter the variance numerators from here on.
            if is_native_cuda(device):
                risq2 = risq.mul_(risq)
                rtir2 = rt_ir.mul_(rt_ir)
            else:
                risq2 = risq.square()
                rtir2 = _dense(rt_ir.square())
            rt2_sum += rtir2.sum(dim=0, dtype=torch.float64)
            rs2_s = risq2.to(g_dt); rt2_s = rtir2.to(g_dt)
            if device is CPU:
                torch.add_product(vw_sq_num, rs2_s[:, tf_t].T, rs2_s)
                torch.add_product(vw_rt_num, rt2_s[:, tf_t].T, rt2_s)
            elif is_native_cuda(device):
                vw_sq_num.addmm_(rs2_s[:, tf_t].T, rs2_s)
                vw_rt_num.addmm_(rt2_s[:, tf_t].T, rt2_s)
            else:
                vw_sq_num.add_((rs2_s[:, tf_t].T @ rs2_s).to(dt_vws))
                vw_rt_num.add_((rt2_s[:, tf_t].T @ rt2_s).to(dt_vws))
            del rs2_s, rt2_s
            del rt_ir, risq, risq2, rtir2

        del depth_i
        cov_i[1, 0] = cov_i[0, 1]
        gd_isq = ni_sq_raw.sqrt() > tol * ni_sq_in.sqrt()
        gd_iln = ni_ln_raw.sqrt() > tol * ni_ln_in.sqrt()
        gd_ilg = ni_lg_raw.sqrt() > tol * ni_lg_in.sqrt()
        cp_isq = _radial_completion(cov_i, torch.where(gd_isq[:, None], cr_isq, 0.0), n) * w_ref[None, :]
        cp_iln = _radial_completion(cov_i, torch.where(gd_iln[:, None], cr_iln, 0.0), n) * w_ref[None, :]
        cp_ilg = _radial_completion(cov_i, torch.where(gd_ilg[:, None], cr_ilg, 0.0), n) * w_ref[None, :]

        g_isq, inv_isq = _fin_gram_inplace(g_isq, ni_sq_raw, gd_isq, cp_isq)
        g_isq_cpu = store(g_isq); del g_isq
        if device.type == "cuda" and single_gram_vram:
            torch.cuda.empty_cache()

        if single_gram_vram:
            g_iln = _GramAccumulator(n, g, g_dt, device, panel_rows, rb)
            for i0, i1, blk, prof_b in _raw_tiles(rb):
                if native_cuda:
                    rt_ir, _, _, _, _ = torch.rate_views(blk, den_ir_s[i0:i1], c_link, max_val, None, False, False)
                else:
                    rt_ir = prof_b / den_ir_s[i0:i1, None]
                riln = (rt_ir - riln_mean_s[0]) if n_levels == 1 else (rt_ir - riln_mean_s[code_t[i0:i1]])
                if h2_pack is not None:
                    bh_n = h2_pack[0][i0:i1].to(device=device, dtype=torch.float64) if h2_pack[0].device.type == "cpu" else h2_pack[0][i0:i1]
                    riln = riln - bh_n @ h2_pack[2]
                g_iln.add(riln)
                del blk, prof_b, rt_ir, riln

        g_iln, _ = _fin_gram_inplace(g_iln, ni_ln_raw, gd_iln, cp_iln)
        g_iln_cpu = store(g_iln); del g_iln
        if device.type == "cuda" and single_gram_vram:
            torch.cuda.empty_cache()

        if single_gram_vram:
            g_ilg = _GramAccumulator(n, g, g_dt, device, panel_rows, rb)
            for i0, i1, blk, prof_b in _raw_tiles(rb):
                if native_cuda:
                    _, _, lg_ir, _, _ = torch.rate_views(blk, den_ir_s[i0:i1], c_link, max_val, None, False, False)
                else:
                    rt_ir = prof_b / den_ir_s[i0:i1, None]
                    lg_ir = _signed_lg(rt_ir, g)
                if single_pi:
                    _, bgi, acci = pi_blks[0]
                    rilg = lg_ir - bgi[i0:i1].to(dt_s) @ acci[1].to(dt_s)
                else:
                    rilg = _dense(lg_ir).clone()
                    for grp, bgi, acci in pi_blks:
                        m_in = (grp >= i0) & (grp < i1)
                        if bool(m_in.any()): rilg[grp[m_in] - i0] -= bgi[m_in].to(dt_s) @ acci[1].to(dt_s)
                if h2_pack is not None:
                    bh_g = h2_pack[0][i0:i1].to(device=device, dtype=torch.float64) if h2_pack[0].device.type == "cpu" else h2_pack[0][i0:i1]
                    rilg = rilg - bh_g @ h2_pack[3]
                g_ilg.add(rilg)
                del blk, prof_b, lg_ir, rilg

        g_ilg, _ = _fin_gram_inplace(g_ilg, ni_lg_raw, gd_ilg, cp_ilg)
        g_ilg_cpu = store(g_ilg); del g_ilg
        if device.type == "cuda" and single_gram_vram:
            torch.cuda.empty_cache()

        if cp_isq.shape[0] > 0:
            c2 = cp_isq.square()
            c2_w = c2.to(dt_vws); vw_sq_num = vw_sq_num + (c2_w[:, tf_t].T @ c2_w); del c2_w
        sc_isq_tf = (inv_isq[tf_t] ** 2).to(dt_vws); sc_isq_all = (inv_isq ** 2).to(dt_vws)
        vw_sq_num.mul_(sc_isq_tf[:, None]).mul_(sc_isq_all[None, :])
        vw_sq = vw_sq_num if is_native_cuda(device) else vw_sq_num.cpu().numpy(); del vw_sq_num
        inv_rt2 = torch.where(rt2_sum > 1e-30, 1.0 / rt2_sum.clamp_min(1e-30), 0.0).to(dt_vws)
        vw_rt_num.mul_(inv_rt2[tf_t, None]).mul_(inv_rt2[None, :])
        vw_rt = vw_rt_num if is_native_cuda(device) else vw_rt_num.cpu().numpy(); del vw_rt_num, rt2_sum
        out = ["irls_gram", g_isq_cpu, g_iln_cpu, g_ilg_cpu, vw_sq, vw_rt, int(proj.rank), True]
        if n_levels > 1:
            k_comp_i = int(cp_isq.shape[0])
            out.append({
                "n_eff_contrast": max(1, min(n, int(round(proj.n_satt)) + k_comp_i)),
                "n_eff_ln": max(1, min(n, n - n_levels + k_comp_i)),
                "proj_df": float(proj.df_eff),
            })
        return out

    fdr_bundle = None
    if need_fdr:
        fdr_bundle = _build_irls_grams if is_native(device) else _build_irls_grams()

    return ("primal_gram", gram_sq_cpu), ("primal_gram", gram_lg_cpu), profile_sub.cpu(), e, scale, dim, float(c_link), float(max_val), fdr_bundle


def _dual_fits_vram(device, n_mats: int, rows: int, cols: int) -> bool:
    if not is_native_cuda(device):
        return False
    free_b, _ = device.info()
    return (int(n_mats) * int(rows) * int(cols) * 8) <= int(free_b * 0.35)


def _dual_exact_factors_and_fdr(
    x_view: _ActiveColumnView,
    total: torch.Tensor,
    denom_ir_all: torch.Tensor,
    w_ref: torch.Tensor,
    alpha_pos: float,
    est: _Projection,
    diag_q: torch.Tensor,
    est_grp_acc: torch.Tensor,
    est_u_acc: torch.Tensor,
    code_t: torch.Tensor,
    n_levels: int,
    riln_mean: Optional[torch.Tensor],
    proj: _Contrast,
    p_blks: list,
    single_p: bool,
    pi_blks: list,
    single_pi: bool,
    w_det: float,
    c_link: float,
    max_val: float,
    profile_sub: torch.Tensor,
    rb: int,
    need_fdr: bool,
    tf_t: Optional[torch.Tensor],
    device: torch.device,
    h2_pack=None,
):
    """Exact (N+2) x G representation when N < G (computes identical IRLS + Pearl + RMT statistics without G x G allocation!)."""
    torch = ops_for(device)
    n, g = x_view.shape
    dt_z = work_dtype(torch) if (n * g) > 15_000_000 else torch.float64
    keep_gpu = _dual_fits_vram(device, 2, n + 2, g)
    store_dev = device if keep_gpu else (torch.device("cpu") if (n * g) > 15_000_000 else device)
    m_sq = torch.empty((n + 2, g), dtype=dt_z, device=store_dev)
    m_lg = torch.empty((n + 2, g), dtype=dt_z, device=store_dev)
    nrm_sq_in = torch.zeros(g, dtype=torch.float64, device=device); nrm_sq_raw = torch.zeros(g, dtype=torch.float64, device=device)
    nrm_lg_in = torch.zeros(g, dtype=torch.float64, device=device); nrm_lg_raw = torch.zeros(g, dtype=torch.float64, device=device)
    cov = torch.zeros((2, 2), dtype=torch.float64, device=device)
    cross_sq = torch.zeros((g, 2), dtype=torch.float64, device=device)
    cross_lg = torch.zeros((g, 2), dtype=torch.float64, device=device)
    v_var_acc = torch.zeros(g, dtype=torch.float64, device=device)
    d_noise_acc = torch.zeros(g, dtype=torch.float64, device=device)
    t_len_d = int(tf_t.numel()) if tf_t is not None else 0

    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        blk = x_view.gpu_chunk_f64(i0, i1, device)
        prof_b = apply_exposure_link(blk, c_link, max_val)
        rt_b = prof_b / torch.where(total[i0:i1] > 0, total[i0:i1], 1.0)[:, None]
        sq_b = _signed_sqrt(rt_b)
        lg_b = _signed_lg(rt_b, g)
        oc_b = (blk != 0).to(torch.float64)

        nrm_sq_in += sq_b.square().sum(dim=0); nrm_lg_in += lg_b.square().sum(dim=0)
        if single_p:
            _, bg, accs = p_blks[0]; bb = bg[i0:i1]
            rsq = sq_b - bb @ accs[0]; rlg = lg_b - bb @ accs[1]; rms_b = rt_b.abs() - bb @ accs[2]
            roc_b = w_det * (oc_b - bb @ accs[3]) if w_det > 0.0 else torch.zeros_like(rms_b)
        else:
            rsq = sq_b.clone(); rlg = lg_b.clone(); rms_b = rt_b.abs()
            roc_b = (w_det * oc_b) if w_det > 0.0 else torch.zeros_like(rms_b)
            for grp, bg, accs in p_blks:
                m_in = (grp >= i0) & (grp < i1)
                if bool(m_in.any()):
                    loc = grp[m_in] - i0; bb = bg[m_in]
                    rsq[loc] -= bb @ accs[0]; rlg[loc] -= bb @ accs[1]; rms_b[loc] -= bb @ accs[2]
                    if w_det > 0.0: roc_b[loc] -= w_det * (bb @ accs[3])

        m_sq[i0:i1] = rsq.to(device=store_dev, dtype=dt_z); m_lg[i0:i1] = rlg.to(device=store_dev, dtype=dt_z)
        nrm_sq_raw += rsq.square().sum(dim=0); nrm_lg_raw += rlg.square().sum(dim=0)
        cov[0, 0] += rms_b.square().sum(); cov[0, 1] += (rms_b * roc_b).sum(); cov[1, 1] += roc_b.square().sum()
        cross_sq[:, 0] += (rms_b * rsq).sum(dim=0); cross_sq[:, 1] += (roc_b * rsq).sum(dim=0)
        cross_lg[:, 0] += (rms_b * rlg).sum(dim=0); cross_lg[:, 1] += (roc_b * rlg).sum(dim=0)

        xr_root = est.root[i0:i1, None] * rt_b - est.unit[i0:i1, None] * est_grp_acc[code_t[i0:i1]]
        est_r = xr_root - est.u[i0:i1, None] * est_u_acc[None, :]
        dq_b = diag_q[i0:i1]
        v_var_acc += est_r.square().sum(dim=0) + (dq_b[:, None] * rt_b.square()).sum(dim=0)
        d_noise_acc += (dq_b[:, None] * rt_b.abs()).sum(dim=0)
        del blk, prof_b, rt_b, sq_b, lg_b, oc_b, rsq, rlg, rms_b, roc_b, xr_root, est_r

    cov[1, 0] = cov[0, 1]
    tol = torch.finfo(torch.float64).eps * max(n, 1)
    good_sq = nrm_sq_raw.sqrt() > tol * nrm_sq_in.sqrt()
    good_lg = nrm_lg_raw.sqrt() > tol * nrm_lg_in.sqrt()
    comp_sq = _radial_completion(cov, torch.where(good_sq[:, None], cross_sq, 0.0), n)
    comp_lg = _radial_completion(cov, torch.where(good_lg[:, None], cross_lg, 0.0), n)

    k_comp = int(comp_sq.shape[0])
    z_sq = m_sq[: n + k_comp]
    if k_comp > 0:
        z_sq[n : n + k_comp] = comp_sq.to(device=store_dev, dtype=dt_z)
    s_sq = torch.where(good_sq, nrm_sq_raw, 0.0) + comp_sq.square().sum(dim=0)
    sc_sq_col = torch.where(good_sq & (s_sq > 0), s_sq.rsqrt(), 0.0).to(device=store_dev, dtype=dt_z)
    z_sq[:n].mul_(good_sq.to(device=store_dev, dtype=dt_z)[None, :])
    z_sq.mul_(sc_sq_col[None, :])
    del m_sq

    z_lg = m_lg[: n + k_comp]
    if k_comp > 0:
        z_lg[n : n + k_comp] = comp_lg.to(device=store_dev, dtype=dt_z)
    s_lg = torch.where(good_lg, nrm_lg_raw, 0.0) + comp_lg.square().sum(dim=0)
    sc_lg_col = torch.where(good_lg & (s_lg > 0), s_lg.rsqrt(), 0.0).to(device=store_dev, dtype=dt_z)
    z_lg[:n].mul_(good_lg.to(device=store_dev, dtype=dt_z)[None, :])
    z_lg.mul_(sc_lg_col[None, :])
    del m_lg

    scale = torch.where(good_sq & (nrm_sq_raw > 0), torch.where(good_lg, nrm_lg_raw, 0.0).sqrt() / math.sqrt(max(n, 1)), 0.0)
    e = _reliability(v_var_acc, d_noise_acc, est.dim)
    dim = (
        max(1, n - proj.rank + int(comp_sq.shape[0]))
        if n_levels <= 1
        else max(1, min(n, int(round(proj.n_satt)) + int(comp_sq.shape[0])))
    )

    fdr_bundle = None
    if n * g > 12_000_000 and not keep_gpu:
        z_sq = z_sq.cpu()
        z_lg = z_lg.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if need_fdr and tf_t is not None:
        t_len = int(tf_t.numel())
        dt_vw = work_dtype(torch) if (t_len * g > 10_000_000) else torch.float64
        ni_sq_in = torch.zeros(g, dtype=torch.float64, device=device); ni_sq_raw = torch.zeros(g, dtype=torch.float64, device=device)
        ni_ln_in = torch.zeros(g, dtype=torch.float64, device=device); ni_ln_raw = torch.zeros(g, dtype=torch.float64, device=device)
        ni_lg_in = torch.zeros(g, dtype=torch.float64, device=device); ni_lg_raw = torch.zeros(g, dtype=torch.float64, device=device)
        cov_i = torch.zeros((2, 2), dtype=torch.float64, device=device)
        cr_isq = torch.zeros((g, 2), dtype=torch.float64, device=device)
        cr_iln = torch.zeros((g, 2), dtype=torch.float64, device=device)
        cr_ilg = torch.zeros((g, 2), dtype=torch.float64, device=device)
        vw_sq_num = torch.zeros((t_len, g), dtype=dt_vw, device=device)
        vw_rt_num = torch.zeros((t_len, g), dtype=dt_vw, device=device)
        rt2_sum = torch.zeros(g, dtype=torch.float64, device=device)

        lazy_fdr = (device is CPU and dt_z == torch.float64) or (n * g) > 60_000_000
        m_isq = None if lazy_fdr else torch.empty((n + 2, g), dtype=dt_z, device=store_dev)
        m_iln = None if lazy_fdr else torch.empty((n + 2, g), dtype=dt_z, device=store_dev)
        m_ilg = None if lazy_fdr else torch.empty((n + 2, g), dtype=dt_z, device=store_dev)

        for i0 in range(0, n, rb):
            i1 = min(n, i0 + rb)
            blk = x_view.gpu_chunk_f64(i0, i1, device)
            prof_b = apply_exposure_link(blk, c_link, max_val)
            rt_ir = prof_b / denom_ir_all[i0:i1, None]
            sq_ir = _signed_sqrt(rt_ir)
            lg_ir = _signed_lg(rt_ir, g)
            ms_ir = rt_ir.abs() * w_ref[None, :]
            oc_ir = (blk != 0).to(torch.float64) * w_ref[None, :]

            ni_sq_in += sq_ir.square().sum(dim=0); ni_ln_in += rt_ir.square().sum(dim=0); ni_lg_in += lg_ir.square().sum(dim=0)
            riln = (rt_ir - riln_mean[0]) if n_levels == 1 else (rt_ir - riln_mean[code_t[i0:i1]])
            if single_pi:
                _, bgi, acci = pi_blks[0]; bbi = bgi[i0:i1]
                risq = sq_ir - bbi @ acci[0]; rilg = lg_ir - bbi @ acci[1]; rims = ms_ir - bbi @ acci[2]
                rioc = w_det * (oc_ir - bbi @ acci[3]) if w_det > 0.0 else torch.zeros_like(rims)
            else:
                risq = sq_ir.clone(); rilg = lg_ir.clone(); rims = ms_ir.clone()
                rioc = (w_det * oc_ir) if w_det > 0.0 else torch.zeros_like(rims)
                for grp, bgi, acci in pi_blks:
                    m_in = (grp >= i0) & (grp < i1)
                    if bool(m_in.any()):
                        loc = grp[m_in] - i0; bbi = bgi[m_in]
                        risq[loc] -= bbi @ acci[0]; rilg[loc] -= bbi @ acci[1]; rims[loc] -= bbi @ acci[2]
                        if w_det > 0.0: rioc[loc] -= w_det * (bbi @ acci[3])

            if h2_pack is not None:
                bh = h2_pack[0][i0:i1].to(device=device, dtype=torch.float64) if h2_pack[0].device.type == "cpu" else h2_pack[0][i0:i1]
                risq = risq - bh @ h2_pack[1]
                riln = riln - bh @ h2_pack[2]
                rilg = rilg - bh @ h2_pack[3]
            if not lazy_fdr:
                m_isq[i0:i1] = risq.to(device=store_dev, dtype=dt_z)
                m_iln[i0:i1] = riln.to(device=store_dev, dtype=dt_z)
                m_ilg[i0:i1] = rilg.to(device=store_dev, dtype=dt_z)
            ni_sq_raw += risq.square().sum(dim=0); ni_ln_raw += riln.square().sum(dim=0); ni_lg_raw += rilg.square().sum(dim=0)
            cov_i[0, 0] += rims.square().sum(); cov_i[0, 1] += (rims * rioc).sum(); cov_i[1, 1] += rioc.square().sum()
            cr_isq[:, 0] += (rims * risq).sum(dim=0); cr_isq[:, 1] += (rioc * risq).sum(dim=0)
            cr_iln[:, 0] += (rims * riln).sum(dim=0); cr_iln[:, 1] += (rioc * riln).sum(dim=0)
            cr_ilg[:, 0] += (rims * rilg).sum(dim=0); cr_ilg[:, 1] += (rioc * rilg).sum(dim=0)

            risq2 = risq.square(); rtir2 = rt_ir.square()
            rt2_sum += rtir2.sum(dim=0)
            rs2_w = risq2.to(dt_vw); rt2_w = rtir2.to(dt_vw)
            vw_sq_num.addmm_(rs2_w[:, tf_t].T, rs2_w)
            vw_rt_num.addmm_(rt2_w[:, tf_t].T, rt2_w)
            del rs2_w, rt2_w
            del blk, prof_b, rt_ir, sq_ir, lg_ir, ms_ir, oc_ir, risq, riln, rilg, rims, rioc, risq2, rtir2

        cov_i[1, 0] = cov_i[0, 1]
        gd_isq = ni_sq_raw.sqrt() > tol * ni_sq_in.sqrt()
        gd_iln = ni_ln_raw.sqrt() > tol * ni_ln_in.sqrt()
        gd_ilg = ni_lg_raw.sqrt() > tol * ni_lg_in.sqrt()
        cp_isq = _radial_completion(cov_i, torch.where(gd_isq[:, None], cr_isq, 0.0), n) * w_ref[None, :]
        cp_iln = _radial_completion(cov_i, torch.where(gd_iln[:, None], cr_iln, 0.0), n) * w_ref[None, :]
        cp_ilg = _radial_completion(cov_i, torch.where(gd_ilg[:, None], cr_ilg, 0.0), n) * w_ref[None, :]

        ki_c = int(cp_isq.shape[0])
        tot_isq = torch.where(gd_isq, ni_sq_raw, 0.0) + cp_isq.square().sum(dim=0)
        inv_isq = torch.where(tot_isq > 0, tot_isq.rsqrt(), 0.0)
        tot_iln = torch.where(gd_iln, ni_ln_raw, 0.0) + cp_iln.square().sum(dim=0)
        inv_iln = torch.where(tot_iln > 0, tot_iln.rsqrt(), 0.0)
        tot_ilg = torch.where(gd_ilg, ni_lg_raw, 0.0) + cp_ilg.square().sum(dim=0)
        inv_ilg = torch.where(tot_ilg > 0, tot_ilg.rsqrt(), 0.0)

        if cp_isq.shape[0] > 0:
            c2 = cp_isq.square()
            c2_w = c2.to(dt_vw); vw_sq_num = vw_sq_num + (c2_w[:, tf_t].T @ c2_w); del c2_w
        sc_isq_tf = (inv_isq[tf_t] ** 2).to(dt_vw); sc_isq_all = (inv_isq ** 2).to(dt_vw)
        vw_sq_num.mul_(sc_isq_tf[:, None]).mul_(sc_isq_all[None, :])
        vw_sq = vw_sq_num if is_native_cuda(device) else vw_sq_num.cpu().numpy(); del vw_sq_num
        inv_rt2 = torch.where(rt2_sum > 1e-30, 1.0 / rt2_sum.clamp_min(1e-30), 0.0).to(dt_vw)
        vw_rt_num.mul_(inv_rt2[tf_t, None]).mul_(inv_rt2[None, :])
        vw_rt = vw_rt_num if is_native_cuda(device) else vw_rt_num.cpu().numpy(); del vw_rt_num

        if lazy_fdr:
            def _build_dual_chan(kind_ch: str, gd_ch: torch.Tensor, inv_ch: torch.Tensor, cp_ch: torch.Tensor):
                def _fn():
                    ch_dev = device if _dual_fits_vram(device, 1, n + ki_c, g) else "cpu"
                    z_ch = torch.empty((n + ki_c, g), dtype=dt_z, device=ch_dev)
                    for s0 in range(0, n, rb):
                        s1 = min(n, s0 + rb)
                        pb = apply_exposure_link(x_view.gpu_chunk_f64(s0, s1, device), c_link, max_val)
                        rtb = pb / denom_ir_all[s0:s1, None]
                        if kind_ch == "sq":
                            raw_c = _signed_sqrt(rtb)
                            idx_a = 0
                        elif kind_ch == "lg":
                            raw_c = _signed_lg(rtb, g)
                            idx_a = 1
                        else:
                            raw_c = None
                            idx_a = -1
                        if idx_a >= 0:
                            if single_pi:
                                _, bgi, acci = pi_blks[0]
                                rc = raw_c - bgi[s0:s1] @ acci[idx_a]
                            else:
                                rc = raw_c.clone()
                                for grp, bgi, acci in pi_blks:
                                    m_in = (grp >= s0) & (grp < s1)
                                    if bool(m_in.any()): rc[grp[m_in] - s0] -= bgi[m_in] @ acci[idx_a]
                        else:
                            rc = (rtb - riln_mean[0]) if n_levels == 1 else (rtb - riln_mean[code_t[s0:s1]])
                        if h2_pack is not None:
                            h2_idx = 1 if kind_ch == 'sq' else (3 if kind_ch == 'lg' else 2)
                            bh_d = h2_pack[0][s0:s1].to(device=device, dtype=torch.float64) if h2_pack[0].device.type == "cpu" else h2_pack[0][s0:s1]
                            rc = rc - bh_d @ h2_pack[h2_idx]
                        rc.mul_(gd_ch[None, :]).mul_(inv_ch[None, :])
                        z_ch[s0:s1] = rc.to(device=ch_dev, dtype=dt_z)
                        del pb, rtb, raw_c, rc
                    if ki_c > 0:
                        z_ch[n : n + ki_c] = (cp_ch * inv_ch[None, :]).to(device=ch_dev, dtype=dt_z)
                    return z_ch
                return _fn

            fdr_bundle = [
                "irls_factor",
                _build_dual_chan("sq", gd_isq, inv_isq, cp_isq),
                _build_dual_chan("ln", gd_iln, inv_iln, cp_iln),
                _build_dual_chan("lg", gd_ilg, inv_ilg, cp_ilg),
                vw_sq,
                vw_rt,
                int(proj.rank),
                False,
            ]
            if n_levels > 1:
                fdr_bundle.append({
                    "n_eff_contrast": max(1, min(n, int(round(proj.n_satt)) + ki_c)),
                    "n_eff_ln": max(1, min(n, n - n_levels + ki_c)),
                    "proj_df": float(proj.df_eff),
                })
        else:
            z_isq = m_isq[: n + ki_c]
            if ki_c > 0: z_isq[n : n + ki_c] = cp_isq.to(device=store_dev, dtype=dt_z)
            z_isq[:n].mul_(gd_isq.to(device=store_dev, dtype=dt_z)[None, :])
            z_isq.mul_(inv_isq.to(device=store_dev, dtype=dt_z)[None, :])
            del m_isq
            z_iln = m_iln[: n + ki_c]
            if ki_c > 0: z_iln[n : n + ki_c] = cp_iln.to(device=store_dev, dtype=dt_z)
            z_iln[:n].mul_(gd_iln.to(device=store_dev, dtype=dt_z)[None, :])
            z_iln.mul_(inv_iln.to(device=store_dev, dtype=dt_z)[None, :])
            del m_iln
            z_ilg = m_ilg[: n + ki_c]
            if ki_c > 0: z_ilg[n : n + ki_c] = cp_ilg.to(device=store_dev, dtype=dt_z)
            z_ilg[:n].mul_(gd_ilg.to(device=store_dev, dtype=dt_z)[None, :])
            z_ilg.mul_(inv_ilg.to(device=store_dev, dtype=dt_z)[None, :])
            del m_ilg
            fdr_bundle = ["irls_factor", z_isq.cpu(), z_iln.cpu(), z_ilg.cpu(), vw_sq, vw_rt, int(proj.rank), False]
            if n_levels > 1:
                fdr_bundle.append({
                    "n_eff_contrast": max(1, min(n, int(round(proj.n_satt)) + ki_c)),
                    "n_eff_ln": max(1, min(n, n - n_levels + ki_c)),
                    "proj_df": float(proj.df_eff),
                })
            del z_isq, z_iln, z_ilg

    return ("dual_factor", z_sq), ("dual_factor", z_lg), profile_sub.cpu(), e, scale, dim, float(c_link), float(max_val), fdr_bundle
