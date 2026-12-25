# Dense MXFP8 on SM120a

The [manifest](manifest.json) maps exact M × K × N measurements to files. Each name gives the output tile and K stage. The shared packer rounds K up to a multiple of 32. Native GEMM uses the rounded K and requires N divisible by 64. Individual tiles require N divisible by their width unless the header specifies n_tail. GEMVs require their stated M. Other files accept M tails.

Weights are compact W64 panels of E4M3. The last K32 half panel occupies only its logical bytes. E8M0 scales are stored in lane order [K/32, N/64, 8, 4, 2]. Every module contains the same weight packer. GEMV decodes E8M0 byte 0 as 2⁻¹²⁷ and byte 255 as NaN, matching the Tensor Core paths. A full K128 stage uses one 128-byte-wide 2D activation transfer and a 3D map for the two packed weight panels. It reads four K32 scale groups. All kernels accumulate in FP32 and output BF16 without a global alpha.

| File | K multiple | Algorithm |
|---|---:|---|
| [gemm_128x128x64_v3.ptx](gemm_128x128x64_v3.ptx) | 32 | Four warps and two pipeline stages with packed scale loads and a compact final K32 transfer. |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | 32 | Eight compute warps with paired K64 panels, a compact K tail and N64 edge handling. |
| [gemm_32x128x128.ptx](gemm_32x128x128.ptx) | 32 | Four compute warps share three stages for short, wide projections with K32 tails. |
| [gemm_streamk_128x128x64.ptx](gemm_streamk_128x128x64.ptx) | 32 | Handles an N64 edge and processes a compact final K32 panel outside the main loop. A continuous three-stage ring brings in the next tile while the output uses a dedicated BF16 buffer. The reducer combines FP32 partials. |
| [gemm_streamk_128x256x64_v2.ptx](gemm_streamk_128x256x64_v2.ptx) | 32 | Supports unequal worker intervals for grids between half and one wave. Partials use worker plus tile as their slot when workers outnumber tiles. The original file retains the equal-split reduction order. |
| [gemv_1x8x64.ptx](gemv_1x8x64.ptx) | 32 | Eight warps share eight channels. The main loop advances packed pointers and handles the final K32 panel separately. |
| [gemm_128x128x128.ptx](gemm_128x128x128.ptx) | 128 | Eight compute warps use two stages and packed adjacent scale loads. TMA handles a final 64-column tile for the LM head. |
| [gemm_128x128x64_v1.ptx](gemm_128x128x64_v1.ptx) | 64 | Four compute warps issue copies with separate lanes for data and scale tensors. |
| [gemm_128x128x64_v2.ptx](gemm_128x128x64_v2.ptx) | 64 | One producer warp feeds eight compute warps through a five-stage TMA ring. |
| [gemm_128x256x64_v2.ptx](gemm_128x256x64_v2.ptx) | 32 | Persistent M-first traversal with one barrier arrival per consumer warp and alternating BF16 strips. |
| [gemm_128x256x64_v3.ptx](gemm_128x256x64_v3.ptx) | 32 | Persistent N-first traversal with warp specialization and alternating BF16 output strips. Clips the last weight transfer and its barrier transaction count to support 64-column tails. |
| [gemm_128x64x64_v2.ptx](gemm_128x64x64_v2.ptx) | 64 | One producer feeds 4 compute warps from a 7-stage TMA ring with packed scale loads. Each stage starts on a 512-byte boundary. |
| [gemm_16x64x64.ptx](gemm_16x64x64.ptx) | 32 | Two warps process adjacent 32-channel panels in separate 24 KiB shared-memory regions. |
| [gemm_16x32x64.ptx](gemm_16x32x64.ptx) | 32 | One warp shares the weight tile between two eight-row fragments. |
| [gemm_32x64x64.ptx](gemm_32x64x64.ptx) | 32 | Two warps share a 64-channel tile. Lanes within a quad supply distinct activation scales. Weight scales load in pairs. |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | 32 | Eight compute warps and one producer use three K128 stages. The same 2D activation map and clipped W64 copies handle a final 32, 64 or 96 values. Also supports a final 64-column tile. |
| [gemm_64x128x64.ptx](gemm_64x128x64.ptx) | 64 | Four warps consume two TMA stages. One thread issues the copies. |
| [gemm_64x64x128.ptx](gemm_64x64x128.ptx) | 128 | Four compute warps consume four stages with warp-group register redistribution and packed activation scale loads. |
| [gemm_64x64x64.ptx](gemm_64x64x64.ptx) | 64 | One producer feeds 2 compute warps from a 5-stage TMA ring. Each stage starts on a 512-byte boundary. |
| [gemm_8x32x64.ptx](gemm_8x32x64.ptx) | 32 | One warp pipelines eight rows and two sets of sixteen output channels. |
| [gemm_splitk_16x32x64.ptx](gemm_splitk_16x32x64.ptx) | 32 | Four warps split K within the CTA, reusing sixteen activation rows before a shared FP32 reduction. |
| [gemm_splitk_64x64x128.ptx](gemm_splitk_64x64x128.ptx) | 128 | Two or four CTAs per tile process disjoint K intervals with packed activation scale loads. A second kernel combines FP32 partials and writes BF16 once. Each partial uses 16 KiB. |
| [gemm_splitk_8x32x64.ptx](gemm_splitk_8x32x64.ptx) | 32 | Four warps split K within the CTA and reduce eight rows in shared memory. |
| [gemm_streamk_128x256x64.ptx](gemm_streamk_128x256x64.ptx) | 32 | Distribute contiguous tile and K-panel intervals among resident CTAs. Write complete tiles directly. A second kernel adds FP32 partials across boundaries and rounds once to BF16. |
| [gemv_1x16x64_v1.ptx](gemv_1x16x64_v1.ptx) | 32 | All sixteen warps share sixteen channels, four lanes per dot product. |
| [gemv_1x16x64_v2.ptx](gemv_1x16x64_v2.ptx) | 32 | Two groups of eight warps each reduce eight channels. Independent, streaming weight loads overlap the E4M3 conversion. |
| [gemv_2x16x64.ptx](gemv_2x16x64.ptx) | 32 | Sixteen warps split K for two rows and 16 channels. Narrower tiles increase the number of CTAs while preserving the 2×32 reduction order. |
| [gemv_2x32x64.ptx](gemv_2x32x64.ptx) | 32 | Two rows share each 32-channel weight panel and the four-lane reductions. |

The smaller within-CTA split-K kernels need at least 256 elements in K. For the cross-CTA 64×64 split-K, the driver takes the largest power of two up to four that fits the SM count and the number of full K128 stages. It rejects fewer than two workers per tile. Both this kernel and Stream-K use caller-owned scratch, reusable in stream order. See [the driver API](../../../gemlite_ptx.h).
