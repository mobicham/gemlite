# SM120 kernel guide

| Bundle | Contents |
|---|---|
| [a4w4_dense_nvfp4](a4w4_dense_nvfp4/README.md) | Dense GEMV, GEMM and intra-block split-K with packed NVFP4 weights. |
| [act_quant_nvfp4](act_quant_nvfp4/README.md) | Activation quantization from BF16 or FP16 to NVFP4. |

## NVFP4 dense kernel algorithms

Each output tile belongs to one thread block (CTA) for its full K reduction. Persistent CTAs can process several tiles. Four files implement cooperative GEMV with integer dot products and FP32 accumulation. The other 15 use native block-scaled FP4 Tensor Core MMA. None shares a reduction across CTAs.

## What one block computes

M counts input rows, K is the reduction length and N counts output channels. Write the logical inputs as `A[M,K]` and `W[N,K]`. Each group of 16 consecutive K values has one E4M3 scale. The inputs are already quantized. For each output element the operation is

```text
acc = 0
for g in range(K // 16)
    acc += scale_A[m,g] * scale_W[n,g] * dot(A[m,16*g : 16*g+16], W[n,16*g : 16*g+16])
C[m,n] = round_to_bf16(alpha * acc)
```

This describes the math. All 19 files accumulate in FP32 and write BF16. The MMA path keeps E2M1 operands packed. The GEMV path expands a few values per lane into registers.

1. **Pack once.** Every file contains the same `gemlite_pack_nvfp4` entry point. A 256-thread block rearranges 64 output channels × 128 K values. Each thread moves 16 bytes of packed E2M1 weights into a swizzled tile. The first 128 threads also arrange four consecutive scales per 32-bit word in the order needed by the MMA lanes. The resulting W64 buffers have byte shapes `[K/128,N/64,4096]` and `[K/128,N/64,512]`. All 19 kernels reuse them.
2. **Assign output tiles.** There are `ceil(M/BM) × (N/BN)` logical tiles. The persistent variants cap physical CTAs at one per SM. Each maps its linear block ID to an output rectangle of BM rows × BN channels. Traversing M first gives neighboring blocks the same weight tile. Traversing N first gives them the same activation tile. This can improve L2 reuse.
3. **Reduce K on Tensor Cores.** Each stage advances 128 K values. Warps use `ldmatrix` to read packed fragments from shared memory and issue two sets of `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X` operations. Weights are the first MMA operand, activations the second. Each instruction therefore contributes to 8 input rows × 16 output channels. Each K64 fragment uses four scale groups per operand. The accumulators stay in registers across the full K loop.
4. **Write C for the general MMA kernels.** Multiply by the FP32 scalar `alpha`, round pairs to BF16 and transpose the fragments with `stmatrix` into shared memory. Small kernels use predicated vector stores. Larger kernels use asynchronous tensor stores. The gate/up GEMM writes both halves of the projection. SiLU, multiplication by up and activation quantization happen outside this GEMM.

The first line of each dense PTX file records metadata. Use `constexpr`, `launch` and the PTX instructions to check the live geometry. Some `autotune.config` entries describe an earlier Triton configuration. For example, `gemm_64x128x128.ptx` actually advances K by 128 and computes 64 rows despite the original 128-row, K256 configuration.

## M=1 and M=2

The six fixed-M kernels reuse the same W64 storage and the same bound-call ABI as the other files. Their scalar launch packet has no tensor map parameters. The loader selects a `dispatch_profiles` entry by kernel type (`dense`), GPU, SM count, target, operation and layout. Driver versions record the tuning environment. Exact `autotuned_shapes` entries take priority. With autotuning off, all ranges in a rule must match. Otherwise the loader measures uncached shapes. See [manifest.json](a4w4_dense_nvfp4/manifest.json) for the inclusive M, K and N limits. The regular rankings still handle uncovered sizes.

### Cooperative GEMV on CUDA cores

Each lane reads 16 packed bytes per operand at a time. Weight and weight-scale loads use the streaming cache policy. The two 16-channel, width-16 variants issue loads for both channel groups before processing the first group. Two `prmt` lookups select positive and negative E2M1 magnitudes and produce signed bytes in quarter units. Four `dp4a` operations sum a group of 16 exactly in INT32. Its pair of E4M3 scales converts the contribution into FP32. At M=2 the thread reuses the weight data for both input rows.

Four lanes cooperate on 128 consecutive K elements per channel. The `$gv` loop interleaves successive K tiles across warps. At `$out` each four-lane group reduces with shuffles. Its leader writes a partial to shared memory. A block barrier lets the final lanes combine the warp partials in order, multiply by `alpha / 16` to compensate for the two quarter-unit operands and write one BF16 per result. This requires no global atomics or second kernel. The order of FP32 additions can change BF16 rounding compared with native MMA.

| File | CTA output | Warp assignment |
|---|---|---|
| [gemv_1x16x128_v1.ptx](a4w4_dense_nvfp4/gemv_1x16x128_v1.ptx) | 1 × 16 | All 16 warps share K for the same 16 channels. |
| [gemv_1x16x128_v2.ptx](a4w4_dense_nvfp4/gemv_1x16x128_v2.ptx) | 1 × 16 | Two sets of eight warps each work on eight channels. |
| [gemv_2x16x128.ptx](a4w4_dense_nvfp4/gemv_2x16x128.ptx) | 2 × 16 | All 16 warps share K. Each lane maintains two sets of dot products. |
| [gemv_2x32x128.ptx](a4w4_dense_nvfp4/gemv_2x32x128.ptx) | 2 × 32 | Each warp covers twice as many channels and reuses its activation fragments across them. |

### Fixed-M Tensor Core kernels

[gemm_1x32x128.ptx](a4w4_dense_nvfp4/gemm_1x32x128.ptx) and [gemm_2x32x128.ptx](a4w4_dense_nvfp4/gemm_2x32x128.ptx) use one warp and eight stages. The warp copies only the one or two real activation rows into shared memory. Repeated addresses in `ldmatrix` fill the eight-row MMA fragment. The warp stores just the required BF16 rows from registers. Unlike the general decode kernels, each fixed-M file requires its exact M even when loaded directly.


## Four-way split-K for small batches

The two split-K kernels use CTA barrier 0 and a warp barrier for the final reduction. The CUDA occupancy query reports two resident blocks per SM. One CTA owns each output tile. Four warps partition the reduction into contiguous ranges of K128 stages. For `L = K / 128`, warp `w` starts at `floor(w * L / 4)` and ends before `floor((w + 1) * L / 4)`. This also handles K values with uneven partition lengths. A direct launch needs at least four stages in total, so K must be at least 512 and divisible by 256.

Each warp pipelines four stages of W64 weights and activations and accumulates native NVFP4 MMA results in FP32. After a block barrier, the last three warps write their partials into the shared memory previously used for staging. Warp 0 adds those partials in order, applies alpha once and writes BF16. Changing the order of the sums can affect the last bits. There is one kernel launch per projection, with no atomics or global workspace.

| Kernel | M | N limit | K range |
|---|---|---:|---|
| [gemm_splitk_8x32x128.ptx](a4w4_dense_nvfp4/gemm_splitk_8x32x128.ptx) | 4 or 8 | 4608 | 768–33280 |
| [gemm_splitk_16x32x128.ptx](a4w4_dense_nvfp4/gemm_splitk_16x32x128.ptx) | 16 | 3072 | 768–33280 |
| [gemm_splitk_16x32x128.ptx](a4w4_dense_nvfp4/gemm_splitk_16x32x128.ptx) | 24 or 32 | 2048 | 768–33280 |

These limits apply with autotuning off. They are inclusive and specific to the bundled RTX PRO 6000 NVFP4 profile. Other shapes continue through the existing rankings. For example, the Glimmer QKV projection at K=6656 and N=4608 uses split-K for M=4 and 8. The wider Glimmer gate/up and down projections stay on their previous routes.

## Small tiles with ordinary asynchronous copies

These five files use an eight-slot shared-memory ring. Threads issue 16-byte `cp.async` copies of A and W and prefetch scales directly into registers. Look at `$loop` for the order of copies, waits and math, then `$end` for the final stores. Invalid input rows in a partial tile reuse valid row addresses. Only real rows are written.

| File | Block tile M × N | Warps | What each block does |
|---|---:|---:|---|
| [gemm_8x32x128.ptx](a4w4_dense_nvfp4/gemm_8x32x128.ptx) | 8 × 32 | 1 | Walk M first. Issue the next copy before waiting for the oldest slot. Compute two 8 × 16 fragments per K64 half. This also handles small M outside the specialized profile. |
| [gemm_16x32x128.ptx](a4w4_dense_nvfp4/gemm_16x32x128.ptx) | 16 × 32 | 1 | Walk N first. Wait for the current slot, then issue the next copy before loading the current fragments. Reuse each weight fragment across two groups of eight rows. |
| [gemm_16x64x128.ptx](a4w4_dense_nvfp4/gemm_16x64x128.ptx) | 16 × 64 | 1 | Walk M first and issue copies before the wait. One warp covers all 64 channels of a W64 tile and reuses its activation fragments across four 16-channel groups. |
| [gemm_32x32x128.ptx](a4w4_dense_nvfp4/gemm_32x32x128.ptx) | 32 × 32 | 2 | Walk M first. Each warp owns 16 different rows. The two warps cooperate on the weight copy, synchronize the block and consume the same 32 channels. |
| [gemm_32x64x128.ptx](a4w4_dense_nvfp4/gemm_32x64x128.ptx) | 32 × 64 | 2 | Walk M first. Each warp computes 16 × 64. The warps share one W64 tile and issue the next copies after loading the first set of current fragments into registers. |

## Larger tiles with bulk transfers

These six files use the Tensor Memory Accelerator (TMA) for A, its scales and C. W64 weights arrive via contiguous bulk copies. Each activation-scale transfer covers 256 K values, shared by two K128 iterations. Tensor map bounds handle partial M tiles. The stage count below counts input buffers, independent of how many iterations are unrolled at `$K`.

### Compute warps also issue copies

A few lanes issue asynchronous transfers. All warps participate in MMA. Transaction barriers track copy completion and block barriers protect buffer reuse.

| File | Block tile M × N | Warps × warp tile | Stages | Work assignment |
|---|---:|---|---:|---|
| [gemm_64x128x128.ptx](a4w4_dense_nvfp4/gemm_64x128x128.ptx) | 64 × 128 | 4 × (32 × 64) | 2 | Thread 0 issues all four input streams. Traverse N first. Two buffers let a block fetch the next tile while computing the current one. The wide N tile reduces the number of blocks reading A. |
| [gemm_128x128x128_v1.ptx](a4w4_dense_nvfp4/gemm_128x128x128_v1.ptx) | 128 × 128 | 4 × (64 × 64) | 2 | Traverse N first in groups of eight column tiles. Warp 0 issues A and its scales, warp 1 issues W and its scales. The consumers use `ldmatrix` for the activation scales as well as the FP4 operands. |
| [gemm_128x256x128_v1.ptx](a4w4_dense_nvfp4/gemm_128x256x128_v1.ptx) | 128 × 256 | 8 × (64 × 64) | 3 | Traverse M first in groups of eight row tiles. Warp leaders 0, 1, 2 and 3 issue W, A, weight scales and activation scales respectively. Doubling the channel tile lets eight warps reuse the same 128 rows. |

### A dedicated warp issues copies

Thread 256 issues copies and threads 0–255 execute the MMA path. The 128 × 128 variant uses a single producer warp. The two persistent 128 × 256 kernels dedicate an entire warpgroup to the producer so that `setmaxnreg` can move register capacity to the eight compute warps. Every producer warp executes the register decrease before unused lanes exit.

| File | Block tile M × N | Math warps × warp tile | Stages | Work assignment |
|---|---:|---|---:|---|
| [gemm_128x128x128_v2.ptx](a4w4_dense_nvfp4/gemm_128x128x128_v2.ptx) | 128 × 128 | 8 × (32 × 64) | 5 | Traverse N first in groups of 16 column tiles. A narrower tile leaves room for five stages. Each warp signals once after the stage's MMA operations. |
| [gemm_128x256x128_v2.ptx](a4w4_dense_nvfp4/gemm_128x256x128_v2.ptx) | 128 × 256 | 8 × (64 × 64) | 3 | Traverse M first in groups of 64 row tiles, favoring weight reuse. All 256 math threads arrive at the free-stage barrier after the final shared loads. They can finish the last MMAs from registers while that stage refills. |
| [gemm_128x256x128_v3.ptx](a4w4_dense_nvfp4/gemm_128x256x128_v3.ptx) | 128 × 256 | 8 × (64 × 64) | 3 | Traverse N first in groups of 64 column tiles, favoring activation reuse. At the same early release point the lanes synchronize within each warp and one lane per warp signals the barrier, for eight arrivals. |

The persistent kernels start with a 168-register limit. The producer warpgroup releases registers down to 40 per thread and the two consumer warpgroups increase to 232. A stage holds 8,192 bytes of A, 16,384 bytes of W and 2,048 bytes of weight scales. Three stages, two activation-scale buffers and barriers use 84,096 bytes. The epilogue starts at offset 84,992 for swizzle alignment. Two 8 KiB buffers bring total dynamic shared memory to 101,376 bytes.

The producer waits for the free-stage barrier and executes the async proxy fence before reusing the input stage. The consumers signal after the last shared-memory reads. The K ring continues across tiles and the scale buffers swap on odd K256 counts. Each pair of compute warps writes a 64 × 64 output strip. Thread 0 alternates TMA stores between the two buffers. The final store can overlap the next tile's computation.

## How a Glimmer layer gets a kernel

[manifest.json](a4w4_dense_nvfp4/manifest.json) ranks compatible files offline by GPU, M interval and power-of-two buckets for N and K. Exact `MxKxN` winners in `autotuned_shapes` take precedence in all modes. The default measures compatible PTX files on a miss. The `validated_shapes` audit lists do not select winners. See [autotuning](../../README.md#autotuning) for the shared timing policy.

With `set_autotune(None)`, the loader consults range rules, ranking and finally `tile_knn_v2` for unranked shapes. The following table describes this offline policy.

These are the first choices for the Glimmer TP1 MLP on an RTX PRO 6000 Blackwell Server Edition with driver 580.95.05. The M ranges are inclusive. See the [loader guide](../../README.md) for supported dimensions, packing and binding.

| M | Gate/up, K=6656 and N=39936 | Down, K=19968 and N=6656 |
|---:|---|---|
| 1 | `gemm_8x32x128` | `gemv_1x16x128_v1` |
| 2 | `gemm_8x32x128` | `gemv_2x32x128` |
| 3–8 | `gemm_8x32x128` | `gemm_8x32x128` |
| 9–16 | `gemm_16x32x128` | `gemm_8x32x128` |
| 17–32 | `gemm_64x128x128` | `gemm_16x32x128` |
| 33–48 | `gemm_64x128x128` | `gemm_16x64x128` |
| 49–64 | `gemm_64x128x128` | `gemm_32x64x128` |
| 65–96 | `gemm_128x128x128_v1` | `gemm_32x64x128` |
| 97–128 | `gemm_128x128x128_v1` | `gemm_128x128x128_v2` |
| 129–320 | `gemm_128x256x128_v1` | `gemm_128x128x128_v2` |
| 321–640 | `gemm_128x128x128_v2` | `gemm_128x128x128_v2` |
| 641–4096 | `gemm_128x256x128_v2` | `gemm_128x128x128_v2` |
| 4097+ | `gemm_128x256x128_v2` | `gemm_128x256x128_v3` |

Other projection shapes have their own rankings. For example, K=6656 and N=4608 selects `gemm_32x32x128` at M=33–64.

## Where another algorithm could help

### Large M — full tiles, persistence and Stream-K

Persistent scheduling lets a resident block compute successive output tiles. It can still reduce each tile's entire K locally. Stream-K distributes a sequence of tile/K iterations across blocks. Only tiles crossing a work boundary need partial-result coordination. A hybrid scheduler can keep most tiles whole and use Stream-K for a small portion of the grid.

The persistent grid uses up to 188 CTAs on the RTX PRO 6000 server. At M=8192, gate/up covers 9,984 tiles and down covers 1,664. All measurements below are microseconds per GEMM. The full-K and Stream-K columns use the fastest tested tactic in each family.

| M | Projection | Earlier PTX | Persistent PTX | CUTLASS full-K | CUTLASS Stream-K |
|---:|---|---:|---:|---:|---:|
| 8192 | Gate/up | 2911.7 | 2851.6 | 2878.5 | 2869.1 |
| 8192 | Down | 1416.1 | 1401.3 | 1409.4 | 1396.6 |
| 16384 | Gate/up | 5854.7 | 5714.1 | 5760.0 | 5796.4 |
| 16384 | Down | 2834.6 | 2808.4 | 2818.2 | 2795.6 |

The benchmark used synthetic prequantized inputs with Glimmer TP1 dimensions (K=6656, N=39936 for gate/up and K=19968, N=6656 for down). Each CUDA graph contained 16 independent layers. Times are medians of two per-card medians, each from 21 interleaved samples after warmup. FlashInfer 0.7.7 tactics 24, 25, 26 and 27 were retested after screening all tactics at M=8192. Activation quantization and packing were excluded. These small differences are hardware- and driver-specific.

## Native activation quantization

The [offline exporter](../../helper/export_activation.py) starts with GemLite's Triton activation kernel and rewrites its PTX. The resulting module keeps the exported activation math, group max, E4M3 scale conversion, E2M1 rounding and pair packing. Runtime addressing handles non-square projections and partial input groups. Each lane normally reads eight values. Gated activations read the up vector at the logical width before padding. Scalar predicated loads cover unaligned rows. A single reciprocal normalizes eight values after the E4M3 scale round trip and clamp.

Dynamic decode uses a CTA reduction for eligible aligned inputs up to 8,192 elements. Plain inputs and SiLU-and-multiply support up to 32,768 elements by retaining four fragments per thread. Larger shapes use one maximum update per CTA and a stream-ordered packing launch. Plain rows have a contiguous fast path and packed BF16/FP16 maximum reduction. Fused alpha writes `1 / (weight_multiplier × activation_multiplier)` in the same launch for uncalibrated GemLite layers.
