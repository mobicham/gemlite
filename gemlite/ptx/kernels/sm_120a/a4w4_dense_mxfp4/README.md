# Dense MXFP4 on SM120a

The [manifest](manifest.json) selects among 25 kernels. All take packed E2M1 inputs with one E8M0 scale per 32 elements, accumulate in FP32 and write BF16. There is no global multiplier. Tile names give M × N × K in elements. The minimum K multiple below applies to the physical width after packing. N must be divisible by 64 and by the tile width unless the kernel handles a final N64 panel. Only GEMVs require a fixed M.

| File | K multiple | Algorithm |
|---|---:|---|
| [gemv_1x8x128.ptx](gemv_1x8x128.ptx) | 64 | Eight warps share one row, advance through K128 panels and handle an optional K64 panel separately. Weights bypass L1 and can stay in L2. |
| [gemv_1x16x128_v1.ptx](gemv_1x16x128_v1.ptx) | 64 | Sixteen warps share a row and reduce sixteen outputs. Each lane unpacks a K32 group with PRMT and uses DP4A. |
| [gemv_1x16x128_v2.ptx](gemv_1x16x128_v2.ptx) | 64 | Two groups of eight warps reduce eight channels each with streaming weight loads. |
| [gemv_2x32x128.ptx](gemv_2x32x128.ptx) | 64 | Two rows share weight loads. A two-panel loop unpacks eight weights at a time for DP4A and handles K64 separately. |
| [gemm_8x32x128.ptx](gemm_8x32x128.ptx) | 64 | One warp pipelines eight input rows and two 16-channel fragments. |
| [gemm_16x32x128.ptx](gemm_16x32x128.ptx) | 64 | One warp shares each weight tile between two eight-row fragments. |
| [gemm_32x128x256.ptx](gemm_32x128x256.ptx) | 64 | Four compute warps consume three stages with compact K tails and an optional N64 panel. |
| [gemm_32x64x128.ptx](gemm_32x64x128.ptx) | 64 | Two warps share a 64-channel tile and read adjacent scale pairs together. |
| [gemm_splitk_8x32x128.ptx](gemm_splitk_8x32x128.ptx) | 64 | Four warps divide K and reduce eight rows in shared memory. Requires K ≥ 512. |
| [gemm_splitk_16x32x128.ptx](gemm_splitk_16x32x128.ptx) | 64 | Four warps split K across sixteen rows and reduce before rounding. Requires K ≥ 512. |
| [gemm_64x64x128.ptx](gemm_64x64x128.ptx) | 128 | One producer feeds two compute warps through five TMA stages. |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | 128 | Four compute warps share a two-stage pipeline with a single TMA issuer. |
| [gemm_128x64x128_v2.ptx](gemm_128x64x128_v2.ptx) | 128 | Four compute warps consume seven stages with packed 32-bit scale reads. |
| [gemm_128x128x128_v1.ptx](gemm_128x128x128_v1.ptx) | 128 | Four warps, two stages and separate lanes issuing data and scale transfers. |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | 128 | One producer warp supplies eight compute warps through five stages. |
| [gemm_128x128x128_v3.ptx](gemm_128x128x128_v3.ptx) | 64 | Four warps, two stages and packed shared scale loads. The final K64 panel uses half the normal weight transfer. |
| [gemm_128x256x128_v2.ptx](gemm_128x256x128_v2.ptx) | 64 | Persistent M-first traversal with warp-group register redistribution and alternating output strips. |
| [gemm_128x256x128_v3.ptx](gemm_128x256x128_v3.ptx) | 64 | Persistent N-first traversal with a K64 countdown. Clips transfers and barrier byte counts for final N64 panels. |
| [gemm_streamk_128x128x128.ptx](gemm_streamk_128x128x128.ptx) | 64 | Handles an N64 edge and processes a compact final K64 panel outside the main loop. Eight compute warps share a continuous three-stage pipeline across tiles. A dedicated BF16 output buffer keeps the input stages available during stores. The smaller tile exposes twice as many output tiles as the wider Stream-K kernel. |
| [gemm_streamk_128x256x128.ptx](gemm_streamk_128x256x128.ptx) | 64 | Distributes contiguous tile and K intervals among resident blocks. A second kernel combines partial tiles when needed. |
| [gemm_64x64x256.ptx](gemm_64x64x256.ptx) | 256 | Four compute warps consume two weight panels per stage with warp-group register redistribution. |
| [gemm_splitk_64x64x256.ptx](gemm_splitk_64x64x256.ptx) | 256 | Two or four blocks per tile reduce through FP32 workspace. Requires K ≥ 512 and two available workers per tile. |
| [gemm_64x128x256.ptx](gemm_64x128x256.ptx) | 64 | Three stages with two-panel transfers and compact final K64, K128 or K192 fragments. Handles N64 tails. |
| [gemm_128x128x256.ptx](gemm_128x128x256.ptx) | 256 | Two stages with eight compute warps, paired panels and N64 tails. |
| [gemm_128x128x256_v2.ptx](gemm_128x128x256_v2.ptx) | 64 | Four producer lanes issue TMA copies. The last stage handles K64, K128 or K192 and the last N64 panel. |

For grids between half and one full wave, both Stream-K kernels can divide K unevenly across the available SMs. The producer and reducer agree on intervals of K stages. When workers outnumber tiles, a partial uses slot `worker + tile`. A tile owned by one worker bypasses reduction. Query the plan for its workspace size.

Every module includes the same `gemlite_pack_mxfp4` entry point. It rearranges row-major [N,K/2] bytes and [N,K/32] scale bytes once. Each K128 × N64 panel occupies 4,096 weight bytes. A final K64 panel occupies 2,048 bytes. Scale order is [K/64,N/64,8,4,2,2]. The innermost pair holds successive K32 exponents. The [activation quantizers](../act_quant_mxfp4/README.md) produce the matching A layout. The native ABI takes K in elements.

The initial RTX PRO 6000 measurements cover ten K,N pairs. Four GPUs ran fast tuning and four ran max. Unanimous winners were retained. The manual group records 16-layer CUDA graph comparisons on all eight cards, including every disagreement and subsequent comparisons for the compact tails and Stream-K schedules. Other shapes use the normal bucket and tuning rules. Numerical agreement on these inputs does not guarantee identical rounding for every reduction order.
