"""Device dispatch. The CPU path needs no installed accelerator libraries."""
from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
import os
import sys

from . import _numpy

CPU = _numpy.CPU


def _cuda_present() -> bool:
    if os.environ.get('CUDA_VISIBLE_DEVICES', '0').strip() in ('', '-1'):
        return False
    from ._driver import _lib, I, ref
    try:
        driver = _lib('cuda')
        count = I()
        return (driver.cuInit(0) == 0 and
                driver.cuDeviceGetCount(ref(count)) == 0 and count.value > 0)
    except (OSError, AttributeError):
        return False


def resolve_device(name):
    label = str(name)
    if label == 'cpu' or (label.startswith('cpu:') and label[4:].isdigit()):
        return CPU
    if label == 'auto':
        if not _cuda_present():
            return CPU
        try:
            from ._cuda import device
            dev = device('cuda')
            with dev:
                dev.function('apply')
            return dev
        except (OSError, RuntimeError):
            return CPU
    from ._cuda import device
    try:
        return device(label)
    except OSError as exc:
        raise RuntimeError(
            "CUDA was requested, but no compatible NVIDIA driver (libcuda.so.1) "
            "was found; pass device='cpu' or device='auto'."
        ) from exc


def is_native_cuda(obj) -> bool:
    """True exclusively for NOMOS's native ctypes CUDA device."""
    return bool(getattr(obj, 'native', False))


def is_native(obj) -> bool:
    """True for NOMOS's unified FP64 CPU and native-CUDA backends."""
    return obj is CPU or is_native_cuda(obj)


def ops_for(obj):
    if obj is CPU or isinstance(obj, (_numpy.Tensor, _numpy.SparseRows)):
        return _numpy
    if is_native_cuda(obj):
        from . import _cuda
        return _cuda
    # Low-level callers may already hold an external tensor. Its owning
    # module will have been initialized by the caller, never by NOMOS.
    external = sys.modules.get('torch')
    if external is not None and isinstance(obj, (external.Tensor, external.device)):
        return external
    raise TypeError(f'Unsupported tensor or device {type(obj).__name__}')


def is_torch_tensor(value):
    module = sys.modules.get('torch')
    return module is not None and isinstance(value, module.Tensor)


def session(dev):
    """Scope only the contexts NOMOS itself owns."""
    return dev.session() if getattr(dev, 'native', False) else nullcontext()


def inference(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        dev = self._resolve_device()
        n_thr = getattr(self, "n_threads", None)
        t_ctx = _numpy.thread_scope(n_thr)
        with t_ctx, session(dev):
            return method(self, *args, **kwargs)
    return call


def work_dtype(ops):
    return ops.float64 if ops is _numpy or getattr(ops, "native", False) else ops.float32
