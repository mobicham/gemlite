# Native NVFP4, MXFP4 and MXFP8 GEMM

`libgemlite_ptx.so` loads a trusted precomputed manifest or an explicit aligned GemLite PTX file. The native benchmark needs the NVIDIA driver and standard Linux C/C++ system libraries. It runs without Python, PyTorch, Triton, nvcc or the CUDA runtime library. It uses Linux AF_ALG for SHA-256. Driver versions in the manifest and kernel headers record where measurements were taken. They are optional at runtime. The loader never queries the installed driver version. CUDA must still be able to compile the supplied PTX for the current GPU.

## Installation and benchmarks

Install GemLite in your PyTorch environment. Linux wheels contain `libgemlite_ptx.so`. The same wheel works with multiple PyTorch versions because the standalone library uses the CUDA driver and exposes a C ABI. The Python frontend is responsible for PyTorch tensors, allocation and stream selection.

For `pip install .` or `pip install -e .` on Linux, the package build runs the Makefile once. pip supplies CUDA 13 and nlohmann/json headers in the isolated build environment. Source builds require Make, a C++17 compiler and the CUDA driver link library. Building the wheel does not import PyTorch. The GPU driver is provided by the host.

To build the standalone library or benchmarks manually, use a C++17 compiler, CUDA 13 headers, the NVIDIA driver link library and the header-only nlohmann/json library. Set `CUDA_HOME` to the toolkit root and `JSON_INCLUDE` to the directory containing `nlohmann/json.hpp` if it is outside the compiler's include paths. From this directory run

```bash
make
make benchmarks
./helper/bench_lookup kernels/sm_120a/a4w4_dense_nvfp4/manifest.json --bundled
./helper/bench_nvfp4 kernels/sm_120a/a4w4_dense_nvfp4/manifest.json 37 16384 8192
./helper/bench_nvfp4 kernels/sm_120a/a4w4_dense_nvfp4/manifest.json 4096 8192 8192
```

`make` builds the standalone driver library. `make benchmarks` builds the optional tools under `helper/`. The runtime does not import the offline tools. For a machine-specific build add `ARCH_FLAGS=-march=native`. Rebuild the loader when upgrading the bundled kernel signatures.

Pass the manifest path followed by M, N and K to `bench_nvfp4`. You can also pass an explicit PTX file for a kernel experiment. That bypasses selection and still validates compatibility. Only load trusted files. The checksum detects corruption. The Python wheel includes the standalone library, build sources, kernels and manifests.

The benchmark binds 16 independent sets of prepacked E2M1 operands with E4M3 scales. It checks a full-K element of each layer against a CPU reference and requires a 16-kernel CUDA graph. The driver loads and compiles PTX before capture. Activation quantization, host packing, validation and graph setup are outside the timed region.

### Reading timings

- Warmup replays the captured graph for at least 2 seconds of GPU time. The last four windows of roughly 100 ms or more must agree within 1%. A run that fails to settle within 6 seconds exits with an error.
- The workload determines the number of graph replays per sample, targeting at least 30 ms. After an untimed lead replay the benchmark queues 24 samples with CUDA events on the same stream. It synchronizes once at the end. Each time is divided by the number of graph replays and 16 layers.
- `gpu_ms` is median GPU time per GEMM. `TFLOPs` uses 2MNK FLOPs and this median. `min_ms` is the smallest **sample average** and `p10_ms` and `p90_ms` describe the spread. `drift_pct` compares the second half's median with the first half's. `checks=pass` indicates output checks passed. Require `timing=stable` and exit code zero as well. Runs with more than 1% absolute drift or more than 1% p90/p10 spread exit nonzero.
- `host_submit_us`, `prepared_us` and `weights_us` report median CPU submission time per GEMM for fully bound calls, dynamic buffers and fixed weights respectively. The benchmark rotates their order, submits 16 calls per sample and synchronizes outside the timer. It poisons and checks a full-K output sample on each path before measuring.
- For close comparisons, alternate variants on one card with identical addresses and data, and compare paired medians. Repeat on multiple cards. A single low latency sample can reflect transient boost clocks.

## Bundled kernels and dispatch

### Device routing

The C++ library queries the CUDA device name, compute capability, SM count and L2 size once per visible device. A process can use multiple CUDA devices. The frontend checks an already initialized current device at backend selection. If CUDA is not initialized yet, as in a vLLM parent process, validation waits until the worker opens its first dispatch. The native GEMM launch path does no device-name lookup.

In Python, PTX packing helpers preserve the weight tensor's CUDA device by default. Pass an explicit device to change the packing destination. For CPU weights the default destination is the current GPU. Each forward requires the input, weights and scales on the same device. The frontend selects that device's plan and stream, then restores the caller's previous CUDA device. Two layers on different GPUs can run concurrently in one process. Direct Python callers can use `ptx.load(path, m, n, k, device=x.device)`. Native C callers must make the corresponding context current on each calling thread.

1. Compute capability 12.0 selects `kernels/sm_120a/`. The [architecture manifest](kernels/sm_120a/manifest.json) must match the target and list the exact CUDA name in `supported_devices`. An unknown device or missing architecture raises an error.
2. The activation dtype, weight bit width and group size select a dense bundle. Its operation descriptor locates the activation bundle. Each has its own PTX files and tuning groups.
3. The loader merges all `autotuned_shapes` groups matching the device into a single integer index. Duplicate keys for the same device are an error. An absent group starts empty. On a miss, `fast` and `max` measure compatible kernels. With tuning disabled, the architecture defaults work without device measurements.
4. SM count determines valid worker counts and launch grids. A saved route that cannot run with the available workers becomes a miss for that shape. The recorded driver and SM count are measurement metadata.

Add a device to the architecture list only after checking its target and exact driver name. Each operation groups results by device, selection method (`fast`, `max` or `manual`) and actual layer count. Both metadata fields are optional. An untagged entry has unknown provenance. The mode records the most recent confirmed selection, including a remeasurement that retained an earlier choice. A manual entry is a deliberate override, for example to preserve model output. Metadata has no effect on lookup priority. This example shows two groups for one device.

```json
"autotuned_shapes": [
  {
    "device": ["NVIDIA RTX PRO 6000 Blackwell Server Edition"],
    "mode": "max",
    "layers": 16,
    "shapes": {"128x6656x256": "gemm_8x32x64.ptx"}
  },
  {
    "device": ["NVIDIA RTX PRO 6000 Blackwell Server Edition"],
    "mode": "manual",
    "shapes": {"1x6656x4608": "gemm_8x32x64.ptx"}
  }
]
```

The bundled RTX PRO 6000 groups share Server Edition measurements with the Workstation and Max-Q Workstation editions. Other supported devices tune independently. A distinct device group can supply its own choices without duplicating PTX. Restart workers when changing manifests.

For a standalone C++ application, initialize CUDA and call `glptx_architecture(kernels_dir, ordinal)`. Open the desired operation under the returned directory with `glptx_open`. Direct opens under an architecture directory enforce the same allowlist. Standalone exports outside the architecture tree retain their target and ABI checks.

### Operation bundles
Dense bundles use `a<bits>w<bits>_dense_<format>`, such as [a4w4_dense_nvfp4](kernels/sm_120a/a4w4_dense_nvfp4/README.md).
Activation bundles use `act_quant_<format>`, such as [act_quant_nvfp4](kernels/sm_120a/act_quant_nvfp4/README.md).
Dense files use `<algorithm>_<M>x<N>x<K>.ptx` with `gemv`, `gemm`, `gemm_splitk` or `gemm_streamk`.
When implementations share an algorithm and tile, append `_v1`, `_v2`, etc. before `.ptx`.
The suffix identifies an implementation. The manifest determines its priority.

GemLite selects a dense manifest from each layer's format. An explicit `GEMLITE_PTX_MANIFEST` overrides its own format only. Leave it unset to use all bundled manifests.
Rebuild the native library when switching to the split manifests. An operation's optional `activation_bundle` names a sibling directory.
A dense bundle works alone for prequantized inputs. When the activation directory is installed, the loader reads its own manifest
and resolves PTX paths relative to that directory. For standalone quantization, pass the activation manifest to `glptx_open`
and call `glptx_load_quantizer`. Older schema-1 manifests with inline activation profiles remain supported.

See the [SM120 kernel algorithms](kernels/sm_120a/README.md) for the work assigned to each warp, Glimmer dispatch examples and comparisons with CUTLASS scheduling.

The NVFP4 measurements came from NVIDIA RTX PRO 6000 Blackwell Server Edition (188 SMs) with Linux driver 580.95.05. A driver update can change which kernel is fastest. The decode and prefill kernels implement dense NVFP4 projections with FP32 accumulation and BF16 output. The native kernels accept arbitrary positive M including partial tiles, N divisible by 64, and physical K divisible by 256. The GemLite layer accepts a positive logical K and rounds the physical width up during conversion. The selected kernel must also divide N and K into whole tiles. Each pairwise product of M, N and K must fit in a signed 32-bit index.

### Offline shape catalog

[`helper/shapes.json`](helper/shapes.json) lists logical **[K, N]** targets by model, tensor parallel degree and projection. Each pair is the input and output width of one local linear. Fused projections and their individual components can both appear. The Gemma 4 entries include sliding and full attention, tied K/V and expanded QKV forms, shared-KV query-only paths, dense and expert MLPs, and auxiliary linear layers where present. These are dimensions for testing across backends. A model entry makes no claim about its original weight format.

Run `python -m gemlite.ptx.helper.shapes` to print all unique K,N pairs. Use `--model "Gemma 4 E2B"` to select one entry. Offline tools can call `gemlite.ptx.helper.shapes.reference_shapes()` for the same keys with their model and projection references. Combine these dimensions with the M values and alignment requirements for the backend being tuned. For example the Gemma 4 26B-A4B expert down projection has logical K=704 and uses physical K=768. Report both widths and use logical K to compare useful FLOPs. Keep the logical pair in the catalog. The loader never reads this catalog.

### Selecting a kernel

1. The manifest selects the weight layout at packing time. All kernels for a layer share its prepared buffers.
2. Opening a dense manifest selects the profile by target, kernel type, operation and weight layout. Its active device groups map exact `MxKxN` keys to local PTX filenames under `shapes`. The loader checks each winner against the variant constraints and builds an integer index once. Legacy flat tables with a device-specific enclosing profile remain readable.
3. A matching `autotuned_shapes` entry skips timing in every mode. On a miss the loader uses the policy below. It validates the operation ABI, target, shape constraints, PTX header and checksum before using a kernel.
4. A dispatch keeps loaded modules and measured bucket choices. The Python frontend retains up to 512 launch plans, keyed by actual shape, source and device. Prebound launches and CUDA graph replay bypass selection.

### Autotuning

Set `GEMLITE_PTX_AUTOTUNE` to `fast`, `max` or `none` before importing GemLite, or call `gemlite.set_autotune` or `ptx.set_autotune` in Python.

```python
import gemlite
from gemlite import ptx

gemlite.set_backend("ptx")
gemlite.set_autotune("fast")
plan = ptx.load(None, 7, 4608, 6656)  # API order M, N, K
# Supply packed tensors for this layer, on the current CUDA stream.
output = plan(a, b, a_scales, b_scales, alpha)
print(plan.kernel_id)
print(plan.m, plan.bucket_m)  # Actual M and lookup M
print(plan.tuning_results()["dense"].get(f"{plan.bucket_m}x6656x4608"))  # M, K, N
```

| Python mode | Behavior on a tuning cache miss |
|---|---|
| `"fast"` (default) | Apply optional profile hints before JIT and screen the remaining candidates twice. Keep all within 3% of the best. If fewer than four qualify, fill up to four places within 10%. Run eight fresh trials if multiple finalists remain. |
| `"max"` | Time two warmup replays of each compatible candidate on a 16-layer CUDA Graph. Keep the fastest ten and compare them across 16 fresh replays without L2 eviction. Reduce the layer count if memory is tight. |
| `None` | Use the first compatible entry in `default_files` for the actual M. Activation quantization uses `default_file` when compatible. No timing. |

### M buckets

Each kernel bundle can define a top-level `buckets` array of strictly increasing positive int32 values. Missing or empty arrays keep exact-M tuning. The bundled dense and activation manifests have independent lists.

In every mode the loader checks `autotuned_shapes` for the actual shape first, then for the M bucket. The bucket is the first bound at or above M, clamped at the last bound. A saved winner must support the actual dimensions. With `None`, a miss uses the manifest default. With `fast` or `max`, the first real call measures its inputs and the dispatch saves the choice for that bucket. To measure the upper bound itself, warm that size first.

For example, M=1,029 and M=1,103 can share a winner for bucket 1,536. Each launch uses its actual M for allocation sizes, grid dimensions, tensor maps and output rows. A dense miss with a different legal candidate set from the bucket gets its own timing key. K, N and all other key fields remain exact.

`plan.bucket_m` and `glptx_bucket_m(plan)` expose the dense lookup size. Tuning reports use the bucket as the first dimension of each key. Each record also gives `bucket_m` and `measured_m`, the actual row count timed. Only promote a result to a verified manifest entry after checking the intended shape. Warm up each shape before capture. If a launch plan has since been evicted from the Python LRU, `glptx_acquire_cached` can reconstruct its grid and tensor maps from the resident kernel and known selection. A missing kernel or unmeasured choice still needs warmup outside capture. No timing or JIT compilation runs during capture.

With `split_at_l2`, activation buckets keep separate winners for working sets below and at or above the device L2 size. For dynamic scaling the working set is X, which packing rereads after the maximum reduction. For static scaling it includes X, packed output and scales. Both use the actual stride, including both halves of a gated activation. A bucket crossing the boundary uses the last row count that fits or the first that exceeds the budget. Exact `autotuned_shapes` entries still take priority.

### Candidate selection and measurement

A dense profile may set `fast_m_ranges`, a map from PTX file names to inclusive `[min_m, max_m]` hints. The tuner applies these ranges to the bucket M. A missing hint leaves the file eligible. If the hints exclude every compatible file, fast considers all compatible files. Hard kernel constraints always apply. Max ignores the hints for eligibility. Only the profile for the active GPU, operation, layout and architecture supplies these hints.

List dense defaults in priority order with `file` and an inclusive `m_range`. Include an entry that covers the smallest supported K and N. In disabled mode a dense miss without a compatible default raises an error. Older manifests relying on rankings or calibration alone need `default_files` for disabled-mode misses.

Set the policy **before resolving** a plan. On an uncached dense shape the loader filters and loads the eligible candidates. The first GEMM measures them with the caller's real packed operands, scales and output. Candidates share the same set of layer buffers. Until the winner is available, `plan.kernel_id` is `None` and `glptx_id` returns an empty string. Run an unbound GEMM before binding inputs or weights on a timed miss. Exact manifest entries, offline selections and explicit PTX files can bind immediately.

The [shared tuner](autotune.h) uses the eligible dense default or the quantizer's `default_file` as the pilot. If the shortlist lacks that choice, the first eligible file is the pilot. On the first measurement per GPU and after two seconds without tuning, the pilot primes clocks with roughly 5 ms of work. Each stage shuffles candidates and reverses the order on the next round. Only the last stage's medians decide between finalists. Each dynamic activation trial includes scratch initialization and reduction.

#### Max mode and offline retuning

Max builds one CUDA Graph per candidate. Layer zero uses the supplied tensors. Each additional layer has its own buffers with copies of the same input values. A GEMM rotates A, B, both scale arrays, alpha when present, and C. Quantization rotates the input, packed output, padded scales and any scaling state. Sequential GEMMs can reuse the caller's reduction workspace. There is no simulated L2 eviction or input pre-read. The tuner measures two warmup replays in shuffled and reversed order. It ranks candidates by their average per-layer warmup latency. Up to ten candidates advance, with ties resolved by candidate order. All candidates advance if there are ten or fewer. Only the 16 fresh interleaved rounds determine the final median and winner. It reports time per layer. GEMM and quantization are timed separately.

All candidates share one allocation per extra layer. If the allocator cannot supply another complete layer, all candidates use the same smaller batch, down to one layer. A large prefill can use tens of GiB. Prefer running max offline. The actual layer count is available in `plan.tuning_results()`.

Use `retune=True` for a fresh plan that bypasses saved winners, M buckets and the inference cache. It applies to both operations for this plan only. In C++ use `glptx_open_for_tuning` for a fresh dispatch. A second call on the same plan uses the measured choice. Neither API writes the manifest.

```python
ptx.set_autotune("max")
trial = ptx.load(ptx.MXFP8_MANIFEST, m, n, k, retune=True)
a, sa, _ = trial.quantize(x)
y = trial(a, packed_b, sa, packed_sb)
report = trial.tuning_results()
```

The timing winner can change accumulation order. Check output parity and compare with the previous choice on independent inputs before publishing any replacement. Use `helper.build_profiles.tuning_groups` to turn verified records for one operation into manifest groups. Replace existing entries for the same device and key when merging. Keep intentional overrides in a separate `manual` group.

#### Fast mode

For a pilot below 50 µs the tuner captures a batch of distinct inputs. When more than 64 inputs fit, it times a 64-input pilot and grows the batch if needed to target 128 µs. Dense calls rotate packed weights and weight scales while sharing A and its scales. Activation quantization rotates inputs. Timings exclude replication, graph setup, eviction and JIT.

Static activation quantization times two passes per sample when the input batch and packed output with scales fit in L2. The first follows the cache sweep. The second reuses the same inputs to model activations just written by the preceding operation. Both passes share an event pair and the score is elapsed time divided by `layers × replays`. Large static inputs, dynamic quantization and dense GEMM use one pass. These extra launches occur only while tuning a miss.

Input copies and cache eviction share one temporary buffer of the GPU's reported L2 size (256 MiB only if the query fails or returns a nonpositive size). The reader sweeps the unused part before a timed sample. To reduce carryover between candidates, activation copies use at most one quarter of L2 for static scaling and one eighth for dynamic scaling. If a copy would exceed this budget, the graph contains just the original input. Dense GEMM then reads A and its scales even when copies fill the whole buffer. Tuners with a common CUDA context share the reader module. When an operation's input and output footprint reaches twice L2, the tuner skips the allocation and sweep. The Python frontend uses PyTorch's caching allocator. The standalone C API uses stream-ordered allocation unless the caller installs callbacks. The tuner serializes timing per GPU and synchronizes only the caller's stream.

#### Results and lifetime

`plan.tuning_results()` reports measured misses under `dense` and `activation_quant`. Each record includes the selected `file`, `mode`, per-candidate `median_us` and total `samples` counts, winner's total `trials`, `pilot` filename and `warmup` count, `layers` per graph, `replays` per event pair, `l2_bytes` and `eviction_bytes` swept per sample. Fast candidates eliminated in screening retain their screen medians. For max, `warmup_us` covers all eligible candidates. The `median_us`, `samples` and `trials` fields cover only the fresh finalist measurements. Max reports zero eviction bytes and one graph replay per event pair. Activation keys encode `M x input_stride x K x mode x dynamic x fused_alpha x aligned16`. The mode is the activation index (0–7) plus 8 for FP16. The last three values are flags. N is irrelevant to quantization.

Python keeps a native dispatch per manifest and device. After changing the policy, call `ptx.load` again. In C++ call `glptx_set_autotune` then `glptx_resolve`. Existing dense plans keep their policy, including plans awaiting their first GEMM. Fast can reuse a completed max winner. Quantization selects the current policy on each call. Existing bindings and CUDA graphs keep their original launches. Warm up both operations before recording a new graph.

Keep a dispatch open to share measurements across resolutions. `glptx_tuning_results(dispatch, quant)` returns the JSON snapshot. Each one-shot `glptx_load` owns an independent plan and may tune again.

To reuse verified results in another process, copy the reviewed shape keys and winning filenames into the matching device group's `shapes` table in each manifest. Runtime calls never rewrite files.

The bundled profiles cover Glimmer 1.5 30B, its 3B assistant and the non-vision TP1 projections of Gemma 4 31B, 26B-A4B, 12B, E4B and E2B. Some Glimmer entries deliberately select full-K accumulation to preserve reference rounding in the target and drafter. Unseen shapes still use the normal selection policy.

For both formats, the Glimmer profiles cover all 19 distinct aligned projection shapes in the reference list. They exclude the vision patch input (K=1,176). The vocabulary head exceeds the signed 32-bit output indexing limit at M=12,288 and 16,384 for Glimmer (N=202,048) and at M=8,192, 12,288 and 16,384 for Gemma 4 (N=262,144).

A manifest snapshot lasts until the dispatch handle is closed. To load a new file in Python, use a new path or restart the worker.

### MXFP4

The [dense kernels](kernels/sm_120a/a4w4_dense_mxfp4/README.md) use two E2M1 values per byte, low nibble first, and one E8M0 exponent per 32 values. The [native activation quantizer](kernels/sm_120a/act_quant_mxfp4/README.md) accepts contiguous BF16 and FP16. Use `plan.quantize(x, pre_activation="silu_and_mul")` to quantize the product of two adjacent input halves without an intermediate tensor. The GEMM output remains BF16. N must be divisible by 64. The shared packer rounds K up to 64.

```python
import torch
import gemlite
from gemlite import ptx

gemlite.set_backend("ptx")
layer = gemlite.helper.A4W4_MXFP_dynamic(dtype=torch.bfloat16).from_packed_weights(
    weight_packed, scales=weight_scales  # [N,K/2] uint8 and [N,ceil(K/32)] E8M0 or uint8
)
y = layer(x)  # contiguous BF16 [M,K], warms both kernels

# Direct driver path, reusing the layer's packed weights
plan = ptx.load(ptx.MXFP4_MANIFEST, x.shape[0], layer.out_features,
                layer.get_meta_args()[14], device=x.device)
a, sa, _ = plan.quantize(x)
run = plan.bind(a, layer.W_q, sa, layer.scales)
y = run()
```

The native ABI takes physical K in elements. The activation buffer holds M×K/2 bytes. Its scales use round_up(M,128)×K/32 bytes in lane order with adjacent K32 exponents stored together. The Python plan exposes those bytes as [K/64,2×round_up(M,128)]. GEMM takes null alpha. Query workspace sizes for split-K and Stream-K as described below.

### MXFP8

The [dense bundle](kernels/sm_120a/a8w8_dense_mxfp8/README.md) takes E4M3 inputs and E8M0 scales per 32 values. Use positive M and K with N divisible by 64. The native GEMM expects physical K divisible by 32. W64 packing keeps a final K32 half panel compact. The [activation bundle](kernels/sm_120a/act_quant_mxfp8/README.md) accepts contiguous BF16 and FP16. It supports the same fused activations as MXFP4, including gated products. The activation scale is local to each group of 32 values. The shared measurement engine uses exact shape priority and M buckets.

```python
import torch
import gemlite
from gemlite import ptx

gemlite.set_backend("ptx")
layer = gemlite.helper.A8W8_MXFP_dynamic(dtype=torch.bfloat16).from_packed_weights(
    weight, scales=weight_scales  # [N,K] E4M3 and [N,K/32] E8M0 or uint8
)
y = layer(x)  # [M,K] BF16 -> [M,N] BF16
m, k = x.shape
plan = ptx.load(ptx.MXFP8_MANIFEST, m, layer.out_features, k)
a, sa, _ = plan.quantize(x)
run = plan.bind(a, layer.W_q, sa, layer.scales)
y = run()
```

The frontend splits oversized vocabulary projections by rows when M×N or M×K exceeds signed 32-bit indexing. Individual driver launches require M×K, N×K and M×N to fit. For `glptx_quantize`, pass the logical K as the input stride, physical K as the output width, mode 0 and null meta and scratch. A occupies M×K bytes and its lane-ordered scales occupy round_up(M,128)×K/32 bytes. Pass null alpha to GEMM. Query `glptx_workspace_bytes` before measuring and again after selection. Stream-K and multi-CTA split-K may need caller-owned FP32 partial storage. Use `glptx_gemm_workspace`, `glptx_bind_workspace` or `glptx_launch_weights_workspace`. A bound call submits both kernels when reduction is needed. Keep workspace live through all graph replays and use separate storage for concurrent launches.

GEMV and split reductions can round differently from a full-K GEMM. Matching quantized activations does not guarantee identical sampled tokens.

### Operation descriptors

A manifest can name several entries in `operations`. Each descriptor specifies its kernel type, ABI, activation and weight precision, group size, scale dtype, output and accumulator types, alpha requirement and alignment. An entry can override the default weight layout. The loader validates these fields against the supported ABI registry when opening the file. The Python frontend reads storage widths, scale shapes and tensor types from the resolved format once per plan.

`glptx_open` selects `default_operation`. Use `glptx_open_operation(path, name, &dispatch)` to select another operation explicitly. A handle isolates the variants, exact shapes and measured choices for that operation. `glptx_plan_format` and `glptx_plan_operation` expose the format and name.

The native [format registry](formats.h) connects [NVFP4](formats/nvfp4.h) and [MXFP4 and MXFP8](formats/mx.h) to the shared dispatcher. Each adapter validates its ABI, describes its packer and launch packets, and handles activation quantization. The [Python layouts](packing.py) define storage, padding and scale handling. To add a format, register its adapters and ship its operation bundles. Scheduling, measurement and module lifetime are shared.

### Shape keys by kernel type

The loader checks `kernel_type` before reading type-specific fields. Dense GEMM uses `ShapeDense{m, n, k}` in C++ and `MxKxN` in JSON. The type is fixed at manifest open and adds no work to a warm lookup.

The `activation_quant` profile selects among [GemLite-derived quantizers](kernels/sm_120a/act_quant_nvfp4/README.md) for BF16 and FP16. `ShapeActivationQuant` uses M, input stride and padded output K. The activation profile lists one dense operation name or an array of names in `for_operation`. Each consumer must reference the same registered activation layout. A fused gate/up input holds two logical projections. N belongs only to GEMM.

Use `glptx_load_quantizer` and warm up the required activation entries before capture. For supplied scales, pass the FP32 multiplier and zero scratch to `glptx_quantize`. For dynamic scaling set `GLPTX_DYNAMIC_SCALE` and use `glptx_quantize_can_fuse` with the actual addresses and loaded module. A fused call needs no scratch. Otherwise supply four private bytes per in-flight call. The v2 output address must be four-byte aligned. `glptx_quantize_for_gemm` can also take the weight multiplier and write the final alpha during dynamic quantization.

### NVFP4 dense launch ABI

The PTX header's `launch.abi` selects `dense_nvfp4_v1`. Launch metadata specifies the CTA, dynamic shared memory, argument types and ordered tensor map boxes. The loader checks parameter offsets and sizes with the driver before launch. It checks the shape, data types, grid contract and hardware limits independently of the kernel algorithm. A new tile or K split using the same ABI does not require a new C++ geometry rule. A new operand format or addressing convention needs its own implementation.

| Launch | Parameters | Driver buffer |
|---|---|---:|
| Scalar | A, B, C, A scales, B scales, alpha, M, N, K | 60 B |
| TMA | B, B scales, alpha, M, N, K and maps for A, A scales, C | 512 B |
| TMA with a weight-scale map | Same scalars and maps for A, A scales, B scales, C | 640 B |

The W64 packer remains available for all three signatures. TMA plans encode map templates once and update addresses on private copies. The bundled prefill kernels store 32 BF16 columns per row with a 64-byte swizzle. The loader also accepts older maps with 64 BF16 columns and a 128-byte swizzle. Rebuild the native library when updating the kernels. Legacy exports without an ABI field keep their original signature. Every launch supplies the full declared parameter buffer.

### Small batch split-K

A four-warp split-K kernel reduces its own partials in FP32. The [kernel guide](kernels/sm_120a/README.md) describes the algorithm and its constraints.

### Glimmer prefill

The two 128 × 256 kernels use 384 threads, a producer warpgroup and two compute warpgroups. Each CTA advances through its assigned output tiles by the grid size. `launch.persistent` and `launch.scheduler = "grid_stride"` tell the loader to cap the grid at the device's SM count. The producer continues loading the next tile while two alternating buffers each supply two 64 × 32 output strips. Each tile keeps its full K reduction local.

### Audited shapes

Each entry in `variants` stores `validated_shapes` alongside the file name and PTX body checksum. The top-level `validated_shape_order` is `["M", "K", "N"]`. For example, `[16384,6656,39936]` refers to the Glimmer gate/up projection. The C++ launch API takes M, N, K.

Record a shape only after direct offline kernel comparison and output validation for that PTX body. A bucket hit or default choice alone does not qualify. Leave the list empty for a new kernel until audited. Clear and revalidate entries if the PTX body changes, and recheck selections after changing rankings. The list documents measured coverage. Only entries in the matching profile’s `autotuned_shapes` override the range rules. Recording an audit does not select a winner.

To refresh coverage without changing dispatch, supply a complete CSV of reviewed results with columns `m,k,n,file,body_sha256`. Extra columns are ignored. Each hash must match the PTX body in the manifest.

```bash
python helper/build_profiles.py kernels/sm_120a/a4w4_dense_nvfp4/manifest.json kernels/sm_120a/a4w4_dense_nvfp4/updated.json \
    --validated-shapes validated_shapes.csv
```

This replaces the audit lists. Kernels absent from the CSV receive an empty list. Keep benchmark timings in the offline experiment directory. The loader uses standard JSON parsing and never consults the audit lists for dispatch.

## Starting a new kernel

**Generate the first PTX with GemLite.** Save the untouched export, tuning configuration, shape and compiler provenance before editing any instructions. Clean the exported parameter list and optimize that PTX directly. Compare against the original GemLite kernel at identical shapes, then validate and benchmark using the NVIDIA driver before updating the manifest.

### Reproduce NVFP4 activation PTX

The exporter selects a 1 × 1024 tile with four warps so each lane processes eight values. It calls GemLite's `scale_activations_nvfp4_triton_kernel` and saves the original PTX for the activation modes and input types. It checks the expected instruction patterns before adapting the addressing, scaling and launch ABI. An unknown compiler pattern raises an error.

```bash
run=$(mktemp -d)
python -m gemlite.ptx.helper.export_activation "$run/originals" "$run/act_quant_1x1024.ptx"
cmp "$run/act_quant_1x1024.ptx" gemlite/ptx/kernels/sm_120a/act_quant_nvfp4/act_quant_1x1024.ptx
```

Use `--reuse` with the saved originals and a new output path when iterating on the PTX rewrite. Pass `--tile 512` or `--tile 2048` with `--reuse` to regenerate the corresponding variant from the same originals.

## Capture a Triton baseline offline

From the GemLite checkout, use the Python environment that runs Triton and has `pynvml`. Run each offline export in its own process. The positional dimensions for this exporter are M, K, N, matching `examples/eval_flops.py`.

```bash
out=$(mktemp -d)
python -m gemlite.ptx.helper.export_dense "$out" 4096 8192 8192
python -m gemlite.ptx.helper.export_dense "$out" 16384 16384 16384
```

The exporter runs GemLite's fast CUDA graph autotuner. It saves the winner's original PTX and CUBIN byte for byte in `sm_120a/a4w4_dense_nvfp4/references/<M>x<K>x<N>/`. The adjacent `reference.json` records the launch ABI, selected tile, compiler versions, target, assembler path, flags and hashes. The exporter invokes the installed Triton NVIDIA backend's assembler stage again and stops on a CUBIN mismatch. Existing references are protected from overwrites.

To also generate driver candidates, append `--driver-ptx-version 90` to an export command in a fresh directory. This requests PTX ISA 9.0 from Triton. Each reference directory keeps `original.ptx` untouched. The fixed control is `gemm_<M>x<N>x<K>_v1.ptx` and the reusable aligned candidate is `gemm_<M>x<N>x<K>_v2.ptx`. These names use tile sizes. Candidate suffixes are local to the reference directory. Benchmark the aligned candidates through the target driver before publishing any manifest rankings. The original CUBIN stays offline. This command uses the Triton 3.9 NVIDIA backend API and does not run during inference.

## Native shape lookup

Keep one dispatch per manifest and CUDA context. The C API takes **M, N, K**. An M of zero requests a packing-only plan.

For variable shapes, `glptx_acquire(dispatch, M, N, K)` returns a caller-owned plan. Release it with `glptx_release`. The dispatch retains the kernel choices and modules for later shapes. Python uses this API and a 512-entry LRU. Eviction drops the cache reference only. Live plans and bindings keep their resources. Warm the required shapes before capture and keep the dispatch alive for graph replay.

For a fixed set of shapes, `glptx_resolve` returns a borrowed pointer with stable identity until close. The dispatch pins each such plan, so prefer `glptx_acquire` for unbounded input lengths.

```cpp
glptx_dispatch* dispatch = nullptr;
if (glptx_open(manifest, &dispatch))
    throw std::runtime_error(glptx_error());
const glptx_plan* plan = glptx_resolve(dispatch, M, N, K);
if (!plan) {
    glptx_close(dispatch);
    throw std::runtime_error(glptx_error());
}
// Use the borrowed plan for glptx_gemm_prepared, then bind if desired.
// Close once, after all users have finished.
glptx_close(dispatch);
```

Concurrent resolves on the same CUDA context are safe. Never call `glptx_release` on a borrowed plan. The one-shot `glptx_load` and `glptx_load_packer` APIs return individually owned plans and reopen the source on each call.

The lookup benchmark explicitly selects `none` to verify the saved routing table. Use `./helper/bench_lookup kernels/sm_120a/a4w4_dense_nvfp4/manifest.json --bundled` to report exact and non-exact hits separately using all matching device groups and distinct audited shapes. The manual example below reads every group for the selected device. To select a custom workload, pass rows of `M K N expected_file` on standard input. For the bundled profile, run the following from the PTX directory.

```bash
make bench_lookup
manifest=kernels/sm_120a/a4w4_dense_nvfp4/manifest.json
jq -r --arg device 'NVIDIA RTX PRO 6000 Blackwell Server Edition' '
       .dispatch_profiles[0].autotuned_shapes[] | select(.device | index($device)) |
       .shapes | to_entries[] |
       (.key | split("x") | join(" ")) + " " + .value' "$manifest" |
    ./helper/bench_lookup "$manifest"
```

The benchmark reports manifest open time separately. It resolves each query, checks the kernel ID and plan reuse, then measures shuffled and repeated lookups. The median and percentiles describe 21 batches of at least one million calls each. The timing includes the shared-library call and excludes Python, PTX loading, graph setup and GPU execution.

## Direct call from C or C++

Include `gemlite_ptx.h`, link `-lgemlite_ptx -lcuda` and make the CUDA context current. Raw device pointers use the packed layouts documented in the header. The example assumes initialized `glptx_buffers buffers`, a stream, and positive M, N and K.

Before M is known, `glptx_load_packer(manifest, N, K, &plan)` creates a handle for packing only. Use `glptx_layout(plan)` to identify the layout. Release the handle after packing, then bind the prepared buffers to GEMM plans with the same layout and dimensions.

W64 artifacts contain a second entry point, `gemlite_pack_nvfp4`. It reorders static weights and E4M3 scale words once. The activation bytes, activation scales and output use the original layouts. If `glptx_requires_pack(plan)` is true, provide two disjoint, 16-byte aligned allocations `w64` and `w64_scales` with N × K/2 and N × K/16 bytes respectively. Keep the source tensors live until packing completes. Reuse the packed buffers for the same N and K across W64 plans. Prepare them on the launch stream or use an event to order the first launch after packing.

```cpp
glptx_plan* plan = nullptr;
glptx_call* call = nullptr;
if (glptx_load(manifest, M, N, K, &plan))
    throw std::runtime_error(glptx_error());
if (glptx_requires_pack(plan)) {
    CUresult result = glptx_pack_weights(plan, buffers.b, buffers.b_scales, w64, w64_scales, stream);
    if (result != CUDA_SUCCESS) {
        glptx_release(plan);
        throw std::runtime_error("Weight packing failed");
    }
    buffers.b = w64;
    buffers.b_scales = w64_scales;
}
if (!*glptx_id(plan) && glptx_gemm_prepared(plan, &buffers, stream) != CUDA_SUCCESS) {
    glptx_release(plan);
    throw std::runtime_error("NVFP4 GEMM warmup failed");
}
if (glptx_bind_prepared(plan, &buffers, &call)) {
    glptx_release(plan);
    throw std::runtime_error(glptx_error());
}
glptx_release(plan);  // The bound call keeps the module alive.

// Only this line belongs in the measurement loop or CUDA graph capture.
CUresult status = glptx_launch(call, stream);

CUresult completion = cuStreamSynchronize(stream);
glptx_unbind(call);
if (status != CUDA_SUCCESS || completion != CUDA_SUCCESS)
    throw std::runtime_error("NVFP4 GEMM failed");
```

For eager serving, call `glptx_bind_weights(plan, b, sb, &weights)` after packing and warmup, then `glptx_launch_weights(weights, a, sa, alpha, c, stream)` for each new activation. A binding is specific to its M, N, K plan. Rebind if the weight addresses change. The binding holds the module and prepatches the weight-scale tensor map where used. Release it with `glptx_unbind_weights` after all streams and graphs finish.

The bound call retains parameter values and function handles. You own the device storage and context. Keep both and the bound call alive until all work and graph replays complete. Rebind if addresses change. For a new set of buffers each time, keep the plan and use `glptx_gemm_prepared(plan, &buffers, stream)`. The legacy `glptx_bind` and `glptx_gemm` interfaces continue to work for the original layout and reject W64 plans to prevent accidental use of unpacked weights.

## Regular GemLite interface

Build the shared library and select the backend **before packing weights**. The `manifest=` argument to `set_backend` takes precedence over `GEMLITE_PTX_MANIFEST`. With both unset, the PTX backend uses the bundled manifest. Triton remains the default.

```python
import torch
import gemlite
from gemlite.helper import A4W4_NVFP_dynamic

gemlite.set_backend("ptx")
layer = A4W4_NVFP_dynamic(dtype=torch.bfloat16).from_packed_weights(
    weight_packed, scales=weight_scales, meta_scale=weight_multiplier,
)
output = layer(x)
```

`weight_packed` is a uint8 tensor of shape `[N,K/2]` with two E2M1 values per byte. Supply `weight_scales` as E4M3 values or their byte representation with shape `[N,K/16]`. The helper's `from_weights` also accepts unpacked uint8 E2M1 indices with shape `[N,K]`.

`pack()` dispatches to `pack_triton()` or `pack_ptx()`. The PTX path converts weights and scales once and registers the final storage as `W_q` and `scales`. W64 stores 128 × 64 tiles in contiguous tensors with shapes `[packed_k/128,N/64,4096]` and `[packed_k/128,N/64,512]`. Conversion temporarily needs source and destination storage. Release your own references to the original tensors when they are no longer needed. All M sizes share the layer's storage.

### Logical and packed K

The manifest selects the weight layout. Each entry in `packing.PACKERS` declares a `PackingRule` with alignments, group size, storage types and fill bytes. The shared packer rounds logical K up to the next aligned width, zero-fills the extra weights and fills any additional scale groups with one. N must already meet its alignment. The layer retains one packed copy.

| Layout | K alignment | N alignment | Logical K = 4,001 | Scale groups in the source |
|---|---:|---:|---:|---:|
| NVFP4 W64 | 256 | 64 | 4,096 | 251 |
| MXFP4 W64 | 64 | 64 | 4,032 | 126 |
| MXFP8 W64 | 32 | 64 | 4,032 | 126 |

Pass the original width to `from_linear` or `from_weights`. Quantized weights need one scale per group including the final partial group. For an odd logical K use unpacked E2M1 values with `from_weights`. A nibble-packed checkpoint without an explicit width implies two values per source byte. The layer dispatches GEMM with physical K and keys activation tuning by both widths.

The activation quantizer reads the original input and writes directly to the packed width. For gated activations the second half starts at the logical K. No separate padding kernel runs at inference. A padded NVFP4 dynamic input uses the existing reduction and pack kernels. Each MX format uses a stride-aware entry point in each quantizer file. Aligned layers keep their original paths.

With NVFP4, Gemma 4 26B-A4B uses physical K=768 for K=704 and K=2304 for K=2112. Both incur 9.09% more packed weight storage and theoretical GEMM work. The native C API and direct `ptx.load` callers must supply the physical K. Use `layer.get_meta_args()[14]` to retrieve it from a PTX layer.

### Checkpoints and additional layouts

PTX checkpoints extend the twelve legacy metadata fields with a stable layout ID, N and physical K. A padded layer appends its logical K as field 16. The loader checks it against `orig_shape` and continues to accept existing 15-field PTX checkpoints. The loader restores the packed tensors directly. Use the matching backend when executing a checkpoint. To change layout, repack from the original weights or reload a compatible checkpoint. Changing the backend setting alone leaves existing tensors unchanged.

Register additional layouts in `packing.py` with a unique ID, a packing rule, a conversion routine and a storage validator. Use the same layout name in the manifest, PTX header and native loader. Keep the ABI and validation rules in sync. The regular path checks the selected plan's layout against the checkpoint before launching.

### Python frontend

GemLite allocates tensors and passes their device pointers and the current stream to `libgemlite_ptx.so`.
The driver-only library handles NVFP4, MXFP4 and MXFP8 GEMM and activation quantization.
A PTX layer with BF16 or FP16 inputs requires a compatible activation bundle. Direct GEMM with prequantized inputs can still use a dense-only manifest.

Keep bound buffers live until asynchronous work and graph replay have finished. Bind again after changing storage, dtype or layout.

### Prequantized activations

```python
from gemlite import ptx

k = layer.get_meta_args()[14]  # Physical K, including any alignment padding
plan = ptx.load(None, m, n, k)  # Environment override or bundled manifest
if plan.kernel_id is None:
    plan(a, layer.W_q, a_scales, layer.scales, alpha)
run = plan.bind(a, layer.W_q, a_scales, layer.scales, alpha)
output = run()  # Asynchronous, reuses the bound output on every call
project = plan.bind_weights(layer.W_q, layer.scales)
output = project(a, a_scales, alpha)  # New activations and a fresh output
# With an activation_quant profile, optional standalone quantization
q, scales, alpha = plan.quantize_for_gemm(x, layer.meta_scale)
output = project(q, scales, alpha)
```

A has shape `[M,K/2]` and A scales have shape `[M,K/16]`, both row-major. A scales may include padding up to the next multiple of 16 rows. A direct `plan(...)` call expects weights in the plan's layout. For standalone experiments, `bind` also accepts the native input views of B and B scales with shapes `[K/2,N]` and `[N,K/16]`, and unit K and N strides respectively. This form converts raw inputs once per binding. Pass the layer's own tensors to share its buffers across bindings.

Warm up each device and shape before graph capture. Keep bindings and tensors alive until replay completes. Rebind and recapture after changing weights or backends. Model loading and execution on different CUDA streams require the usual stream synchronization. The adapter caches plans for the process lifetime. Use a new process for changed artifacts. The direct C++ GEMM benchmark takes prequantized activations.

For NVFP4, MXFP4 and MXFP8 checkpoints in vLLM, set these variables before starting the workers. This enables PTX for both activation quantization and GEMM. Use `VLLM_GEMLITE_ENABLE_LIST=A4W4_NVFP_DYNAMIC` to keep MXFP8 on the stock vLLM path for comparison. Use the supported BF16 output and 2D scale layout. The optional manifest override must be readable by each worker.

```bash
export VLLM_GEMLITE_ENABLE=1
export GEMLITE_BACKEND=ptx
```
