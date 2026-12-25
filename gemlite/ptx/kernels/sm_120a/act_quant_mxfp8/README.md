# BF16 and FP16 to MXFP8 on SM120a

The kernels use the GemLite Triton activation export as their starting point. The three general tiles use 256 threads per CTA. Groups of four lanes find the maximum of 32 values, encode one E8M0 scale and write E4M3 activations. Scale order is [K/32, ceil(M/128), 2, 8, 2, 4]. Padded scale rows contain 127, the encoding of one.

| File | Behavior |
|---|---|
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | Aligned BF16 decode for M = 1–16 at physical K. Supports plain inputs and fused SiLU-mul on [gate \| up]. Each 64-thread CTA processes one live row segment. Row zero also fills the unused scale slots. |
| [act_quant_32x64.ptx](act_quant_32x64.ptx) | Small tile with packed BF16 maxima and a constant reciprocal of 448. Default for offline misses. |
| [act_quant_8x256.ptx](act_quant_8x256.ptx) | Wider row segments, streaming input loads, packed BF16 maxima and a constant reciprocal of 448. |
| [act_quant_16x128.ptx](act_quant_16x128.ptx) | Reversed grid axes, evict-first input reads, evict-last output stores and packed BF16 maxima. |

[Manifest](manifest.json) choices share activation keys across projections. Each general variant accepts contiguous BF16 and FP16. The main BF16 path uses aligned vector loads. For a logical K shorter than the packed width, `qact_padded` reads only the logical row and supplies zero for missing elements. Aligned inputs keep the `qact` entry point. A sliced base or non-vector row width selects masked scalar loads. Physical K is divisible by 32.

Separate entry points handle FP16, SiLU, GELU, tanh GELU and squared ReLU. The first three nonlinearities also support gated products. For a gated input, the second half starts at the logical width, before padding. Quantization rounds the product to the input dtype first.

A NaN sets the K32 scale byte to 255. Infinity without a NaN uses 254 with reciprocal 2⁻¹²⁷. Finite inputs retain the minimum exponent of −30. One scale byte per row belongs to each K32 plane, including an odd final plane.
