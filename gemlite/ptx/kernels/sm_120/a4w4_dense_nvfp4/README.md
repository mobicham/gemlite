# A4W4 dense NVFP4 on SM120

[manifest.json](manifest.json) selects a kernel for prequantized activations and W64 packed weights.
All kernels accumulate in FP32, apply alpha and write BF16. Each file includes the same W64 weight packer. The six TMA kernels write 32 BF16 columns per store row with a 64-byte swizzle.

Names give the algorithm and block tile in `M×N×K` order. A suffix distinguishes implementations of the same tile.
GEMV uses integer dot products on unpacked values. GEMM uses block-scaled FP4 Tensor Core instructions.

| PTX | Work per block |
|---|---|
| [gemv_1x16x128_v1.ptx](gemv_1x16x128_v1.ptx) | All 16 warps share the K reduction for 16 channels. |
| [gemv_1x16x128_v2.ptx](gemv_1x16x128_v2.ptx) | Two groups of eight warps each reduce eight channels. |
| [gemv_2x16x128.ptx](gemv_2x16x128.ptx) | Sixteen warps reuse the weights for two input rows. |
| [gemv_2x32x128.ptx](gemv_2x32x128.ptx) | Two input rows share weights across a wider 32-channel tile. |
| [gemm_1x32x128.ptx](gemm_1x32x128.ptx) | One warp uses Tensor Core MMA for exactly one row. |
| [gemm_2x32x128.ptx](gemm_2x32x128.ptx) | One warp uses Tensor Core MMA for exactly two rows. |
| [gemm_8x32x128.ptx](gemm_8x32x128.ptx) | One warp stages eight rows and computes two 16-channel fragments. |
| [gemm_16x32x128.ptx](gemm_16x32x128.ptx) | One warp reuses weights across two groups of eight rows. |
| [gemm_16x64x128.ptx](gemm_16x64x128.ptx) | One warp reuses activations across all 64 channels of a weight tile. |
| [gemm_32x32x128.ptx](gemm_32x32x128.ptx) | Two warps share 32 channels and compute 16 rows each. |
| [gemm_32x64x128.ptx](gemm_32x64x128.ptx) | Two warps share one 64-channel tile and compute 16 rows each. |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | Four compute warps use two TMA stages with one thread issuing copies. |
| [gemm_128x128x128_v1.ptx](gemm_128x128x128_v1.ptx) | Four compute warps use two stages. Separate warps issue activation and weight copies. |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | One producer warp feeds eight compute warps through five stages. |
| [gemm_128x256x128_v1.ptx](gemm_128x256x128_v1.ptx) | Eight compute warps issue their own copies and process one tile per block. |
| [gemm_128x256x128_v2.ptx](gemm_128x256x128_v2.ptx) | Persistent blocks traverse M first to reuse weights. |
| [gemm_128x256x128_v3.ptx](gemm_128x256x128_v3.ptx) | Persistent blocks traverse N first to reuse activations. |
| [gemm_splitk_8x32x128.ptx](gemm_splitk_8x32x128.ptx) | Four warps split K within one block and reduce eight rows in FP32. |
| [gemm_splitk_16x32x128.ptx](gemm_splitk_16x32x128.ptx) | Four warps split K within one block and reduce 16 rows in FP32. |

See the [algorithm guide](../README.md) for dispatch rules and measurements.
The [activation bundle](../act_quant_nvfp4/README.md) converts FP16 and BF16 inputs to NVFP4.
