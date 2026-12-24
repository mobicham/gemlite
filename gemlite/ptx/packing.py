# SPDX-License-Identifier: Apache-2.0
"""Layer-owned NVFP4 weight layouts. Conversion runs only during setup."""

import torch

from ..dtypes import DType, TORCH_TO_DTYPE


class NVFP4Linear:
    # Stable checkpoint IDs. Never reuse an ID for a different physical layout.
    id = 1

    @staticmethod
    def validate(b, sb, n, k):
        if b.dtype != torch.uint8 or b.shape != (k // 2, n) or b.stride() != (1, k // 2):
            raise ValueError("Expected PTX B to be a transposed [N, K/2] uint8 matrix")
        if sb.dtype != torch.float8_e4m3fn or sb.shape != (n, k // 16) or sb.stride() != (1, n):
            raise ValueError("Expected PTX B scales to be a transposed [K/16, N] E4M3 matrix")

    @staticmethod
    def pack(plan, b, sb):
        return b, sb


class NVFP4W64:
    id = 2

    @staticmethod
    def validate(b, sb, n, k):
        tiles = (k // 128, n // 64)
        if (n % 64 or k % 256 or b.dtype != torch.uint8 or b.shape != (*tiles, 4096)
                or not b.is_contiguous()):
            raise ValueError("Expected PTX W64 B tiles. Pack raw weights before calling the plan")
        if sb.dtype != torch.float8_e4m3fn or sb.shape != (*tiles, 512) or not sb.is_contiguous():
            raise ValueError("Expected PTX W64 B scales in 512-byte tiles")

    @staticmethod
    def pack(plan, b, sb):
        from . import _check_launch

        # Each 128 x 64 tile holds 4096 packed bytes and 512 scale bytes.
        tiles = (plan.k // 128, plan.n // 64)
        weights = b.new_empty((*tiles, 4096))
        scales = sb.new_empty((*tiles, 512))
        stream = torch.cuda.current_stream(plan.device)
        _check_launch(plan.lib.glptx_pack_weights(
            plan.handle, b.data_ptr(), sb.data_ptr(), weights.data_ptr(), scales.data_ptr(),
            stream.cuda_stream,
        ))
        # The caller may release both inputs immediately after the conversion.
        b.record_stream(stream)
        sb.record_stream(stream)
        return weights, scales


PACKERS = {
    "gemlite_2d_e4m3_g16": NVFP4Linear,
    "gemlite_nvfp4_w64_lane4": NVFP4W64,
}
_BY_ID = {packer.id: packer for packer in PACKERS.values()}


def _packed_width(k):
    # The dense NVFP4 ABI requires 16-byte rows of E4M3 scales (K / 16).
    return (k + 255) // 256 * 256


def validate_checkpoint(meta, weights, scales, n, k):
    layout_id, packed_n, packed_k = meta
    if layout_id not in _BY_ID:
        raise ValueError(f"Unknown GemLite PTX weight layout ID {layout_id}")
    if (min(n, k) <= 0 or packed_n != n or packed_k != _packed_width(k)
            or packed_n * packed_k >= 2**31):
        raise ValueError("PTX checkpoint dimensions disagree with the packed weight layout")
    if scales is None or scales.device != weights.device:
        raise ValueError("PTX checkpoint needs weight scales on the same device as the weights")
    _BY_ID[layout_id].validate(weights, scales, packed_n, packed_k)


def prepare_weights(plan, b, sb):
    """Convert native input views to the plan's storage layout once."""
    if b.device != plan.device or sb.device != plan.device:
        raise ValueError("PTX weights and scales must be on the plan's CUDA device")
    NVFP4Linear.validate(b, sb, plan.n, plan.k)
    with torch.cuda.device(plan.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Pack PTX weights before CUDA graph capture")
        return plan.packer.pack(plan, b, sb)


@torch.no_grad()
def pack_layer(layer, source, weight, scales, zeros, bias, *, packed):
    """Pack from plain E2M1 indices or nibble-packed checkpoint weights."""
    from . import _load_packer

    if not (layer.input_dtype == DType.NVFP4 and layer.scaled_activations
            and layer.output_dtype == DType.BF16 and layer.acc_dtype == DType.FP32
            and layer.W_nbits == 4 and layer.group_size == 16 and zeros is None):
        raise ValueError("PTX packing requires dense NVFP4 with BF16 output and FP32 accumulation")

    n, k = layer.out_features, layer.in_features
    if k <= 0 or k % layer.group_size:
        raise ValueError("PTX NVFP4 packing requires K to be a positive multiple of 16")
    if weight.dtype != torch.uint8 or weight.shape != (n, k // 2 if packed else k):
        raise ValueError("Expected uint8 NVFP4 weights with shape [N, K/2] packed or [N, K] unpacked")
    if scales is None or scales.shape != (n, k // 16) or scales.dtype not in (
        torch.float8_e4m3fn, torch.uint8
    ):
        raise ValueError("Expected NVFP4 E4M3 scales with shape [N, K/16]")
    if not weight.is_cuda or weight.device != scales.device:
        raise ValueError("Pack PTX weights and scales on the same CUDA device")

    packed_k = _packed_width(k)
    plan = _load_packer(source, n, packed_k, weight.device)
    if not packed:
        weight = weight[:, ::2] | (weight[:, 1::2] << 4)
    if packed_k != k:
        # Pad the nibble-packed rows only at load time. 0x38 is E4M3 1.0.
        weight = torch.nn.functional.pad(weight, (0, (packed_k - k) // 2))
        scales = torch.nn.functional.pad(scales.view(torch.uint8), (0, (packed_k - k) // 16), value=0x38)
    b = weight.contiguous().T
    sb = scales.view(torch.float8_e4m3fn).T.contiguous().T
    weights, weight_scales = prepare_weights(plan, b, sb)
    if bias is not None:
        bias = bias.to(device=weights.device, dtype=torch.bfloat16)

    layer._set_nvfp4_input_scale(None)
    layer.device = weights.device
    layer.elements_per_sample = 2
    layer.W_group_mode = 0
    layer.channel_scale_mode = 4
    layer.meta_dtype = TORCH_TO_DTYPE[weight_scales.dtype]
    layer.meta_is_channelwise = False
    layer.data_contiguous = weights.is_contiguous()
    layer._ptx_meta = (plan.packer.id, n, packed_k)
    zeros = weights.new_empty((1, 0), dtype=torch.int32)
    return layer._register_packed_state(weights, weight_scales, zeros, bias)

