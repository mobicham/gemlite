# SPDX-License-Identifier: Apache-2.0
"""GemLite tensor frontend for the standalone CUDA Driver API library."""

import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
from threading import Lock
import weakref

import torch

from .packing import PACKERS, prepare_weights


DEFAULT_MANIFEST = Path(__file__).parent / "kernels" / "sm_120" / "a4w4_dense_nvfp4" / "manifest.json"


_dispatches = weakref.WeakSet()
_autotune = "fast"


def set_autotune(mode):
    """Select fast, max or None before loading plans. Existing GEMM handles stay fixed."""
    global _autotune
    if mode in ("none", "None", "off"):
        mode = None
    if mode not in ("fast", "max", None):
        raise ValueError("Expected PTX autotune mode fast, max or None")
    if mode != _autotune:
        for dispatch in list(_dispatches):
            dispatch.set_autotune(mode or "none")
        _autotune = mode
        _cached_plan.cache_clear()


# Keep ctypes callbacks alive for every dispatch using the Python adapter.
@ct.CFUNCTYPE(ct.c_uint64, ct.c_size_t, ct.c_void_p, ct.c_int)
def _allocate_eviction(size, stream, device):
    try:
        return torch.cuda.caching_allocator_alloc(size, device=device, stream=stream or 0)
    except RuntimeError:
        return 0


@ct.CFUNCTYPE(None, ct.c_uint64)
def _release_eviction(ptr):
    torch.cuda.caching_allocator_delete(ptr)


class _Format(ct.Structure):
    # glptx_format in gemlite_ptx.h. Read once with the plan.
    _fields_ = [(key, ct.c_char_p) for key in ("abi", "scale_dtype", "output_dtype", "acc_dtype")] + [
        (key, ct.c_int) for key in ("activation_bits", "weight_bits", "group_size", "has_alpha",
                                    "k_alignment", "scale_row_multiple")
    ]


_DTYPES = {b"fp8e4nv": torch.float8_e4m3fn, b"bf16": torch.bfloat16, b"fp32": torch.float32}


class _Buffers(ct.Structure):
    _fields_ = [(key, ct.c_uint64) for key in ("a", "b", "sa", "sb", "alpha", "c")]


@lru_cache(maxsize=1)
def _driver():
    path = Path(__file__).with_name("libgemlite_ptx.so")
    if not path.is_file():
        raise RuntimeError(f"Missing {path}. Reinstall the Linux wheel or run make -C {path.parent}")
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.glptx_error.argtypes = []
    lib.glptx_error.restype = ct.c_char_p
    lib.glptx_has_quantizer.argtypes = [ptr]
    lib.glptx_can_fuse_alpha.argtypes = [ptr]
    lib.glptx_load_quantizer.argtypes = [ptr, ct.POINTER(ptr)]
    lib.glptx_release_quantizer.argtypes = [ptr]
    lib.glptx_release_quantizer.restype = None
    dims = [ct.c_int] * 4
    lib.glptx_quantize_can_fuse.argtypes = [ptr, *dims, ct.c_uint64, ct.c_uint64]
    lib.glptx_quantize_for_gemm.argtypes = [ptr, *dims, *([ct.c_uint64] * 6), ptr]
    lib.glptx_plan_format.argtypes = [ptr]
    lib.glptx_plan_format.restype = ct.POINTER(_Format)
    lib.glptx_plan_operation.argtypes = [ptr]
    lib.glptx_plan_operation.restype = ct.c_char_p
    lib.glptx_bucket_m.argtypes = [ptr]
    lib.glptx_id.argtypes = [ptr]
    lib.glptx_id.restype = ct.c_char_p
    lib.glptx_load.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ptr)]
    lib.glptx_load_packer.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.POINTER(ptr)]
    lib.glptx_open.argtypes = [ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_open_tuned.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_set_autotune.argtypes = [ptr, ct.c_char_p]
    lib.glptx_set_allocator.argtypes = [ptr, type(_allocate_eviction), type(_release_eviction)]
    lib.glptx_tuning_results.argtypes = [ptr, ptr]
    lib.glptx_tuning_results.restype = ct.c_char_p
    lib.glptx_resolve.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int]
    lib.glptx_resolve.restype = ptr
    lib.glptx_layout.argtypes = [ptr]
    lib.glptx_layout.restype = ct.c_char_p
    lib.glptx_requires_pack.argtypes = [ptr]
    lib.glptx_pack_weights.argtypes = [ptr, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ptr]
    lib.glptx_bind_prepared.argtypes = [ptr, ct.POINTER(_Buffers), ct.POINTER(ptr)]
    lib.glptx_gemm_prepared.argtypes = [ptr, ct.POINTER(_Buffers), ptr]
    lib.glptx_launch.argtypes = [ptr, ptr]
    lib.glptx_bind_weights.argtypes = [ptr, ct.c_uint64, ct.c_uint64, ct.POINTER(ptr)]
    lib.glptx_launch_weights.argtypes = [ptr, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ptr]
    lib.glptx_unbind_weights.argtypes = [ptr]
    lib.glptx_unbind_weights.restype = None
    for release in (lib.glptx_close, lib.glptx_release, lib.glptx_unbind):
        release.argtypes = [ptr]
        release.restype = None
    return lib


def configure(manifest=None):
    """Resolve the explicit path, worker override, or bundled SM120 manifest."""
    if manifest is None:
        manifest = os.environ.get("GEMLITE_PTX_MANIFEST", DEFAULT_MANIFEST)
    if not manifest:
        raise ValueError("Expected a nonempty PTX manifest path")
    path = Path(manifest).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a PTX manifest file, got {path}")
    _driver()
    return str(path)


def _check_launch(status):
    if status:
        detail = _driver().glptx_error().decode() if status == 999 else ""
        raise RuntimeError(detail or f"PTX launch failed with CUDA driver error {status}")


class BoundGemm:
    """Retains the argument storage and tensors. Do not resize them while bound."""

    def __init__(self, plan, tensors):
        self._plan = plan
        a, b, sa, sb, alpha, out = tensors
        # Preserve direct binding from native input views. Layer-owned
        # W64 tensors are already tiled and pass through without conversion.
        if plan.requires_pack and b.ndim == 2:
            b, sb = prepare_weights(plan, b, sb)
        self._tensors = (a, b, sa, sb, alpha, out)
        buffers = plan.buffers(self._tensors)
        self.output = tensors[-1]
        self._call = ct.c_void_p()
        if plan.lib.glptx_bind_prepared(plan.handle, ct.byref(buffers), ct.byref(self._call)):
            raise RuntimeError(plan.lib.glptx_error().decode())
        weakref.finalize(self, plan.lib.glptx_unbind, self._call)

    def __call__(self):
        stream = torch.cuda.current_stream(self.output.device)
        _check_launch(self._plan.lib.glptx_launch(self._call, stream.cuda_stream))
        return self.output


class BoundWeights:
    """Keep one layer's prepared storage fixed while A, scales, alpha and C vary."""

    def __init__(self, plan, b, sb):
        self.plan, self.b, self.sb = plan, b, sb
        if b.device != plan.device or sb.device != plan.device:
            raise ValueError("Weights must be on the plan's CUDA device")
        plan.packer.validate(b, sb, plan.n, plan.k)
        self.pointers = (b.data_ptr(), sb.data_ptr())
        self.handle = ct.c_void_p()
        with torch.cuda.device(plan.device):
            if plan.lib.glptx_bind_weights(plan.handle, *self.pointers, ct.byref(self.handle)):
                raise RuntimeError(plan.lib.glptx_error().decode())
        weakref.finalize(self, plan.lib.glptx_unbind_weights, self.handle)

    def __call__(self, a, sa, alpha):
        plan = self.plan
        out = torch.empty((plan.m, plan.n), device=plan.device, dtype=plan.output_dtype)
        buffers = plan.buffers((a, self.b, sa, self.sb, alpha, out))
        if (buffers.b, buffers.sb) != self.pointers:
            raise RuntimeError("Weight storage changed, bind the weights again")
        stream = torch.cuda.current_stream(plan.device)
        _check_launch(plan.lib.glptx_launch_weights(
            self.handle, buffers.a, buffers.sa, buffers.alpha, buffers.c, stream.cuda_stream))
        return out


class _Dispatch:
    """Own the native manifest snapshot and all plans resolved from it."""

    def __init__(self, path, device):
        self.quant = None
        self.quant_lock = Lock()
        mode = _autotune or "none"
        lib = _driver()
        self.handle = ct.c_void_p()
        if lib.glptx_open_tuned(os.fsencode(path), None, mode.encode(), ct.byref(self.handle)):
            raise RuntimeError(lib.glptx_error().decode())
        weakref.finalize(self, lib.glptx_close, self.handle)
        if lib.glptx_set_allocator(self.handle, _allocate_eviction, _release_eviction):
            raise RuntimeError(lib.glptx_error().decode())
        self.has_quantizer = bool(lib.glptx_has_quantizer(self.handle))
        self.can_fuse_alpha = bool(lib.glptx_can_fuse_alpha(self.handle))
        _dispatches.add(self)

    def quant_handle(self):
        if self.quant is None:
            with self.quant_lock:
                if self.quant is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Warm up the PTX quantizer before CUDA graph capture")
                    lib = _driver()
                    handle = ct.c_void_p()
                    if lib.glptx_load_quantizer(self.handle, ct.byref(handle)):
                        raise RuntimeError(lib.glptx_error().decode())
                    weakref.finalize(self, lib.glptx_release_quantizer, handle)
                    self.quant = handle
        return self.quant

    def set_autotune(self, mode):
        if _driver().glptx_set_autotune(self.handle, mode.encode()):
            raise RuntimeError(_driver().glptx_error().decode())


_cached_dispatch = lru_cache(maxsize=None)(_Dispatch)


_ACTIVATION = {name: i for i, name in enumerate((
    "none", "silu", "gelu", "gelu_tanh", "relu2", "silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul"
))}


class Plan:
    def __init__(self, path, m, n, k, device):
        self.lib = _driver()
        self.m, self.n, self.k, self.device = m, n, k, device
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up this PTX GEMM before CUDA graph capture")
            # Materialize a current context even when load() precedes tensor allocation.
            torch.empty(1, device=device)
            self._dispatch = _cached_dispatch(path, device)
            self.can_fuse_alpha = self._dispatch.can_fuse_alpha
            rows = 0 if m is None else m
            self.handle = self.lib.glptx_resolve(self._dispatch.handle, rows, n, k)
            if not self.handle:
                raise RuntimeError(self.lib.glptx_error().decode())
        self.bucket_m = self.lib.glptx_bucket_m(self.handle)
        self.operation = self.lib.glptx_plan_operation(self.handle).decode()
        fmt = self.lib.glptx_plan_format(self.handle).contents
        self.abi = fmt.abi.decode()
        self.weight_metadata = [fmt.weight_bits, fmt.group_size]
        self.weight_elements_per_byte = 8 // fmt.weight_bits
        self.packed_k = k // (8 // fmt.activation_bits)
        self.scale_k = k // fmt.group_size
        self.scale_row_multiple = fmt.scale_row_multiple
        self.has_alpha = bool(fmt.has_alpha)
        self.scale_dtype = _DTYPES[fmt.scale_dtype]
        self.output_dtype = _DTYPES[fmt.output_dtype]
        self.requires_pack = bool(self.lib.glptx_requires_pack(self.handle))
        self.layout = self.lib.glptx_layout(self.handle).decode()
        self.packer = PACKERS[self.layout]

    @property
    def kernel_id(self):
        """An uncached measured plan has no winner until its first GEMM."""
        return self.lib.glptx_id(self.handle).decode() or None

    def buffers(self, tensors):
        a, b, sa, sb, alpha, out = tensors
        m, n, k = self.m, self.n, self.k
        for t in tensors:
            if t.device != self.device:
                raise ValueError("All PTX operands must be on the plan's CUDA device")
        rows = self.scale_row_multiple
        scale_rows = m if sa.shape[:1] == (m,) else (m + rows - 1) // rows * rows
        self.packer.validate(b, sb, n, k)
        for name, t, dtype, shape, stride in (
            ("A", a, torch.uint8, (m, self.packed_k), (self.packed_k, 1)),
            ("A scales", sa, self.scale_dtype, (scale_rows, self.scale_k), (self.scale_k, 1)),
            ("output", out, self.output_dtype, (m, n), (n, 1)),
        ):
            if t.dtype != dtype or t.shape != shape or t.stride() != stride:
                raise ValueError(
                    f"Invalid PTX {name} layout, expected {dtype} {shape} with strides {stride}"
                )
        if self.has_alpha and (alpha.dtype != torch.float32 or alpha.numel() != 1):
            raise ValueError("PTX alpha must be a single FP32 scale")
        return _Buffers(*(t.data_ptr() for t in tensors))

    def tuning_results(self):
        """Return measured misses for this dispatch. Exact hits do not create timing records."""
        d = self._dispatch
        result = self.lib.glptx_tuning_results(d.handle, d.quant)
        if result is None:
            raise RuntimeError(self.lib.glptx_error().decode())
        return json.loads(result)

    def _quantize(self, x, meta, activation, weight=None):
        """Allocate activation outputs in the frontend and submit through the CUDA driver ABI."""
        if not self._dispatch.has_quantizer:
            raise RuntimeError("No compatible PTX NVFP4 activation quantizer in this manifest")
        if activation not in _ACTIVATION:
            raise ValueError(f"Unsupported activation {activation!r}")
        if (x.device != self.device or x.dtype not in (torch.float16, torch.bfloat16)
                or x.ndim < 1 or not x.is_contiguous() or not self.m or not 0 < x.shape[-1] <= 2**31-1
                or x.numel() != self.m*x.shape[-1]):
            raise ValueError("Invalid NVFP4 activation input")
        for tensor in (meta, weight):
            if tensor is not None and (tensor.device != self.device or tensor.dtype != torch.float32 or tensor.numel() != 1):
                raise ValueError("Expected an FP32 multiplier on the activation device")
        with torch.cuda.device(self.device):
            handle = self._dispatch.quant_handle()
            stride = x.shape[-1]
            mode = _ACTIVATION[activation] + 8 * (x.dtype == torch.float16)
            out = x.new_empty((self.m, self.packed_k), dtype=torch.uint8)
            rows = self.scale_row_multiple
            scales = x.new_empty(((self.m + rows - 1) // rows * rows, self.scale_k), dtype=self.scale_dtype)
            scratch = 0
            if meta is None:
                mode |= 16  # GLPTX_DYNAMIC_SCALE
                fused = self.lib.glptx_quantize_can_fuse(
                    handle, self.m, stride, self.k, mode, x.data_ptr(), out.data_ptr())
                meta = x.new_empty((1 if fused else 2,), dtype=torch.float32)
                if not fused:
                    meta = meta[:1]
                    scratch = meta.data_ptr() + meta.element_size()
            stream = torch.cuda.current_stream(self.device)
            _check_launch(self.lib.glptx_quantize_for_gemm(
                handle, self.m, stride, self.k, mode, x.data_ptr(), out.data_ptr(), scales.data_ptr(),
                meta.data_ptr(), scratch, weight.data_ptr() if weight is not None else 0, stream.cuda_stream))
            return out, scales, meta


    def quantize(self, x, meta_scale=None, pre_activation="none"):
        return self._quantize(x, meta_scale, pre_activation)

    def quantize_for_gemm(self, x, weight_multiplier, pre_activation="none"):
        """Return packed A, scales and the final GEMM alpha for dynamic NVFP4."""
        if not self.can_fuse_alpha:
            raise RuntimeError("The activation profile does not support fused GEMM alpha")
        return self._quantize(x, None, pre_activation, weight_multiplier)

    def bind_weights(self, b, sb):
        """Bind the final packed weights once. The returned callable takes A, A scales and alpha."""
        return BoundWeights(self, b, sb)

    def bind(self, a, b, sa, sb, alpha):
        """Bind layer-owned tiles directly, or convert native input views once at bind time."""
        out = torch.empty((self.m, self.n), device=self.device, dtype=self.output_dtype)
        return BoundGemm(self, (a, b, sa, sb, alpha, out))

    def __call__(self, a, b, sa, sb, alpha):
        """Launch with weights already in the layout selected by this plan."""
        out = torch.empty((self.m, self.n), device=self.device, dtype=self.output_dtype)
        buffers = self.buffers((a, b, sa, sb, alpha, out))
        stream = torch.cuda.current_stream(self.device)
        _check_launch(self.lib.glptx_gemm_prepared(self.handle, ct.byref(buffers), stream.cuda_stream))
        return out


# Native dispatches own the plans and keep graph modules alive. Only the
# Python lookup cache is cleared when a new policy is requested.
_cached_plan = lru_cache(maxsize=None)(Plan)
set_autotune(os.getenv("GEMLITE_PTX_AUTOTUNE", "fast"))


def _load_packer(path, n, k, device):
    if any(not 0 < dim < 2**31 for dim in (n, k)):
        raise ValueError("Expected positive int32 dimensions")
    return _cached_plan(path, None, n, k, device)


def load(path, m, n, k, *, device=None):
    """Load a trusted manifest or PTX. Pass None for the configured manifest."""
    if path is None:
        path = configure()
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("The PTX backend requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if any(not 0 < dim < 2**31 for dim in (m, n, k)):
        raise ValueError("Expected positive int32 dimensions")
    return _cached_plan(os.path.abspath(path), m, n, k, device)
