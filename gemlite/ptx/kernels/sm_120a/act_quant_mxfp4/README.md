# BF16 and FP16 to MXFP4 on SM120a

The [manifest](manifest.json) uses the shared activation autotuner. Starting from GemLite's Triton MXFP4 quantizer, each variant uses four lanes per group of 32 inputs, packed BF16 maxima, a power-of-two E8M0 scale and direct FP32 to E2M1 pair conversion. The smaller column index occupies the low nibble.

| File | Behavior |
|---|---|
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | Aligned BF16 decode for M = 1–16 at physical K. Supports plain inputs and fused SiLU-mul on [gate \| up]. Each 64-thread CTA processes one live row segment. Row zero also fills the unused scale slots. |
| [act_quant_32x64.ptx](act_quant_32x64.ptx) | Processes consecutive rows with short K segments and permutes only scale positions. Default for offline misses. |
| [act_quant_16x128.ptx](act_quant_16x128.ptx) | Reverses the grid axes and favors output retention in L2. |
| [act_quant_8x256.ptx](act_quant_8x256.ptx) | Processes longer row segments with streaming input loads. |

The three general variants accept contiguous BF16 or FP16. Physical K is a multiple of 64. `qact` handles aligned BF16 rows. `qact_padded` masks the logical row and uses scalar loads when the address or stride prevents a vector load. Separate entry points handle plain FP16, SiLU, GELU, tanh GELU and squared ReLU. The first three nonlinearities optionally multiply by the up projection before packing. Gated input is `[gate | up]` split at the logical width. The result rounds to the input dtype before quantization.

A NaN in a K32 group sets its scale byte to 255. Infinity without a NaN uses scale byte 254 with reciprocal 2⁻¹²⁷. Finite groups retain GemLite’s minimum exponent of −30.

The output has shape [M,K/2] in bytes. E8M0 scale order is [K/64,ceil(M/128),2,8,2,4,2]. Padded rows store the exponent byte 127. Pass null meta, weight multiplier and scratch to the driver API.

The saved plain BF16 choices include the flat decode candidate where it won repeat measurements using 16 independent layers in CUDA graphs on eight RTX PRO 6000 Server Edition devices. The [dense kernels](../a4w4_dense_mxfp4/README.md) consume the result directly.
