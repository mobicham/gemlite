# Native NVFP4 GEMM

`libgemlite_ptx.so` loads a trusted precomputed manifest or an explicit aligned GemLite PTX file. The native benchmark needs the NVIDIA driver and standard Linux C/C++ system libraries. It runs without Python, PyTorch, Triton, nvcc or the CUDA runtime library. It uses Linux AF_ALG for SHA-256. Driver versions in the manifest and kernel headers record where measurements were taken. They are optional at runtime. The loader never queries the installed driver version. CUDA must still be able to compile the supplied PTX for the current GPU.

## Build and benchmark

Build with a C++17 compiler, CUDA 13 headers, the NVIDIA driver link library and the header-only nlohmann/json library. Set `CUDA_HOME` to the toolkit root and `JSON_INCLUDE` to the directory containing `nlohmann/json.hpp` if it is outside the compiler's include paths. From this directory run

```bash
make
make benchmarks
./helper/bench_lookup kernels/sm_120/a4w4_dense_nvfp4/manifest.json --bundled
./helper/bench_nvfp4 kernels/sm_120/a4w4_dense_nvfp4/manifest.json 37 16384 8192
./helper/bench_nvfp4 kernels/sm_120/a4w4_dense_nvfp4/manifest.json 4096 8192 8192
```

For the optional PyTorch bridge, run `make torch` in the worker's PyTorch environment using a C++20 compiler. Use `make -B torch` when switching PyTorch or CUDA versions. `make` builds the standalone driver library. `make benchmarks` builds the optional tools under `helper/`. The runtime does not import the offline tools. For a machine-specific build add `ARCH_FLAGS=-march=native`. Rebuild the loader when upgrading the bundled kernel signatures.

Pass the manifest path followed by M, N and K to `bench_nvfp4`. You can also pass an explicit PTX file for a kernel experiment. That skips ranking and still validates compatibility. Only load trusted files. The checksum detects corruption. The Python wheel includes the build sources, kernels and manifests. Build the native library in the installed `gemlite/ptx` directory on hosts using this backend.

The benchmark binds 16 independent sets of prepacked E2M1 operands with E4M3 scales. It checks a full-K element of each layer against a CPU reference and requires a 16-kernel CUDA graph. The driver loads and compiles PTX before capture. Activation quantization, host packing, validation and graph setup are outside the timed region.

### Reading timings

- Warmup replays the captured graph for at least 2 seconds of GPU time. The last four windows of roughly 100 ms or more must agree within 1%. A run that fails to settle within 6 seconds exits with an error.
- The workload determines the number of graph replays per sample, targeting at least 30 ms. After an untimed lead replay the benchmark queues 24 samples with CUDA events on the same stream. It synchronizes once at the end. Each time is divided by the number of graph replays and 16 layers.
- `gpu_ms` is median GPU time per GEMM. `TFLOPs` uses 2MNK FLOPs and this median. `min_ms` is the smallest **sample average** and `p10_ms` and `p90_ms` describe the spread. `drift_pct` compares the second half's median with the first half's. `checks=pass` indicates output checks passed. Require `timing=stable` and exit code zero as well. Runs with more than 1% absolute drift or more than 1% p90/p10 spread exit nonzero.
- `host_submit_us`, `prepared_us` and `weights_us` report median CPU submission time per GEMM for fully bound calls, dynamic buffers and fixed weights respectively. The benchmark rotates their order, submits 16 calls per sample and synchronizes outside the timer. It poisons and checks a full-K output sample on each path before measuring.
- For close comparisons, alternate variants on one card with identical addresses and data, and compare paired medians. Repeat on multiple cards. A single low latency sample can reflect transient boost clocks.

## Bundled kernels and dispatch

Each GPU directory contains operation bundles. Each bundle owns its PTX files, `manifest.json` and a compact README.
Dense bundles use `a<bits>w<bits>_dense_<format>`, such as [a4w4_dense_nvfp4](kernels/sm_120/a4w4_dense_nvfp4/README.md).
Activation bundles use `act_quant_<format>`, such as [act_quant_nvfp4](kernels/sm_120/act_quant_nvfp4/README.md).
Dense files use `<algorithm>_<M>x<N>x<K>.ptx` with `gemv`, `gemm`, `gemm_splitk` or `gemm_streamk`.
When implementations share an algorithm and tile, append `_v1`, `_v2`, etc. before `.ptx`.
The suffix identifies an implementation. The manifest determines its priority.

Set `GEMLITE_PTX_MANIFEST` to the dense manifest or leave it unset to use the bundled default.
Rebuild the native library when switching to the split manifests. An operation's optional `activation_bundle` names a sibling directory.
A dense bundle works alone for prequantized inputs. When the activation directory is installed, the loader reads its own manifest
and resolves PTX paths relative to that directory. For standalone quantization, pass the activation manifest to `glptx_open`
and call `glptx_load_quantizer`. Older schema-1 manifests with inline activation profiles remain supported.

See the [SM120 kernel algorithms](kernels/sm_120/README.md) for the work assigned to each warp, the Glimmer dispatch table and comparisons with CUTLASS scheduling.

`kernels/sm_120/a4w4_dense_nvfp4/manifest.json` targets NVIDIA RTX PRO 6000 Blackwell Server Edition (188 SMs) and was measured on Linux driver 580.95.05. A driver update can change which kernel is fastest. Retune when useful. Keep one profile per GPU, SM count, target, kernel type, operation and layout. The decode and prefill kernels implement dense NVFP4 projections with FP32 accumulation and BF16 output. The bundled layout accepts arbitrary positive M including partial tiles, N divisible by 64, and K divisible by 256. The selected kernel must also divide N and K into whole tiles. Each pairwise product of M, N and K must fit in a signed 32-bit index.

### Offline shape catalog

[`helper/shapes.json`](helper/shapes.json) lists logical **[K, N]** targets by model, tensor parallel degree and projection. Each pair is the input and output width of one local linear. Fused projections and their individual components can both appear. The Gemma 4 entries include sliding and full attention, tied K/V and expanded QKV forms, shared-KV query-only paths, dense and expert MLPs, and auxiliary linear layers where present. These are dimensions for testing across backends. A model entry makes no claim about its original weight format.

Run `python -m gemlite.ptx.helper.shapes` to print all unique K,N pairs. Use `--model "Gemma 4 E2B"` to select one entry. Offline tools can call `gemlite.ptx.helper.shapes.reference_shapes()` for the same keys with their model and projection references. Combine these dimensions with the M values and alignment requirements for the backend being tuned. For example the 26B-A4B expert down projection has logical K=704. A run padded to K=768 measures that physical width only. Keep the logical pair in the catalog. The loader never reads this catalog.

### Selecting a kernel

1. The manifest selects the weight layout at packing time. All kernels for a layer share its prepared buffers.
2. Opening the manifest selects a `dispatch_profiles` entry with `"kernel_type": "dense"` and the matching GPU name, SM count, target, operation and weight layout. Older schema-1 profiles without `kernel_type` retain dense dispatch. Its optional `autotuned_shapes` object maps exact `"MxKxN"` keys to local PTX filenames. Each dimension is a positive decimal integer without leading zeros. The loader checks each winner against the variant constraints and builds an integer index once.
3. A matching `autotuned_shapes` entry skips timing in every mode. On a miss the loader uses the policy below. It validates the operation ABI, target, shape constraints, PTX header and checksum before using a kernel.
4. The dispatch retains the winning plan in an integer-keyed table. Warm lookups avoid locks, string formatting and CUDA calls. Prebound launches and CUDA graph replay bypass selection.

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
print(plan.tuning_results()["dense"].get("7x6656x4608"))  # Manifest order M, K, N
```

| Python mode | Behavior on an exact miss |
|---|---|
| `"fast"` (default) | Run three warmups and three timed samples per compatible PTX. |
| `"max"` | Run five warmups and nine timed samples per compatible PTX. |
| `None` | Use dense range rules, then rankings and the neighbor estimate. Activation quantization uses `default_file`. No timings are collected. |

On an uncached dense shape, plan resolution checks the available files against the operation, layout, device and exact dimensions. The first GEMM benchmarks with the caller’s packed operands, scales and output. Until then `plan.kernel_id` is `None` and `glptx_id` returns an empty string. Prebinding inputs or weights works before the first GEMM. Each candidate overwrites the same disjoint output, and the selected kernel produces the result. An activation module is loaded only when needed. An exact manifest hit loads just the selected implementation for that shape.

The [shared tuner](autotune.h) clears a temporary buffer before each warmup and timed operation on the launch stream. One CUDA graph replay covers one whole operation, including scratch initialization and reduction for dynamic activation quantization. CUDA events exclude the cache clear, graph setup and JIT compilation. Candidate order rotates between rounds. The lowest median wins. Warm up with real tensors outside graph capture. Tuning synchronizes the launch stream. Packing and explicit dense PTX files never tune.

Opening a dispatch queries `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` once on its CUDA device for both operations. Only an unavailable or invalid size uses the 192 MiB default. The PyTorch bridge and ctypes adapter use PyTorch’s caching allocator. The standalone C API uses a stream-ordered allocation unless the caller installs allocator callbacks. The buffer is released after each tuning pass. Timings are serialized per device to bound peak tuning memory. Exact hits and repeats allocate no eviction buffer.

`plan.tuning_results()` reports measured misses under `dense` and `activation_quant`. Each record contains the selected `file`, per-candidate `median_us`, `warmup`, `trials`, `layers` and `l2_bytes`. Activation keys encode `M x input_stride x K x mode x dynamic x fused_alpha x aligned16`. The mode is the activation index (0–7) plus 8 for FP16. The last three values are flags. N is irrelevant to quantization.

Python retains one dispatch per manifest path and device. Switching between fast and max reuses measured winners. A pending plan reads the policy at its first real launch. Disabling timing after loading such a plan uses the offline route and leaves the shape eligible for measurement when timing resumes. A binding created before warmup installs its launch packet once and keeps it until release. Offline dense routes stay separate so they cannot mask an unmeasured shape. For C++ use `glptx_open_tuned(path, operation, mode, &dispatch)` with null operation for the default, then `glptx_set_autotune` to change modes. `glptx_open` reads the environment. `glptx_tuning_results(dispatch, quant)` returns the same JSON snapshot. One-shot `glptx_load` calls reuse measurements through a bounded process cache keyed by CUDA context, path and manifest content.

To reuse verified results in another process, copy the reviewed shape keys and winning filenames into the matching profile's `autotuned_shapes` in each manifest. Runtime calls never rewrite files.

For example, the bundled profile contains `"512x8192x8192": "gemm_128x256x128_v3.ptx"`. Its 12 K=N=8192 entries use three-card timing sweeps with 16 independent layers per graph. Close results were retested in interleaved trials. Recheck the entries when changing a PTX body or hardware profile. A manifest snapshot lasts until the dispatch handle is closed. To pick up a new file in Python, use a new path or restart the worker.

The profile data contains all M,K,N thresholds. The loader checks the launch contract independently, including `fixed_m` on specialized kernels. For another GPU or an operation such as MXFP8, measure and store a separate profile. A different operation also needs its own supported entry point, packing and launch contract. Adding rules alone cannot enable a new format. Existing schema-1 manifests without profiles retain their prior selection behavior.

### Operation descriptors

A manifest can name several entries in `operations`. Each descriptor specifies its kernel type, ABI, activation and weight precision, group size, scale dtype, output and accumulator types, alpha requirement and alignment. An entry can override the default weight layout. The loader validates these fields against the supported ABI registry when opening the file. The Torch bridge reads storage widths, scale shapes and tensor types from the resolved format once per plan.

`glptx_open` selects `default_operation`. Use `glptx_open_operation(path, name, &dispatch)` to select another operation explicitly. A handle isolates variants, exact shapes, ranking and calibration to that operation. Unscoped legacy rankings and fallback data belong to the default operation. `glptx_plan_format` and `glptx_plan_operation` expose the selected format and name. Legacy manifests without descriptors retain NVFP4 behavior. Only the NVFP4 dense ABI is implemented today. Adding another format requires its kernel, packing and ABI implementation before it can be selected.

### Shape keys by kernel type

The loader checks `kernel_type` before reading type-specific fields. Dense GEMM uses `ShapeDense{m, n, k}` in C++ and `MxKxN` in JSON. The type is fixed at manifest open and adds no work to a warm lookup.

The `activation_quant` profile selects among [GemLite-derived quantizers](kernels/sm_120/act_quant_nvfp4/README.md) for BF16 and FP16. `ShapeActivationQuant` uses M, input stride and padded output K. The activation profile names its associated dense operation with `for_operation`. A fused gate/up input holds two logical projections. N belongs only to GEMM.

Use `glptx_load_quantizer` and warm up the required activation entries before capture. For supplied scales, pass the FP32 multiplier and zero scratch to `glptx_quantize`. For dynamic scaling set `GLPTX_DYNAMIC_SCALE` and use `glptx_quantize_can_fuse` with the actual addresses and loaded module. A fused call needs no scratch. Otherwise supply four private bytes per in-flight call. The v2 output address must be four-byte aligned. `glptx_quantize_for_gemm` can also take the weight multiplier and write the final alpha during dynamic quantization.

### Dense launch ABI

The PTX header's `launch.abi` selects `dense_nvfp4_v1`. Launch metadata specifies the CTA, dynamic shared memory, argument types and ordered tensor map boxes. The loader checks parameter offsets and sizes with the driver before launch. It checks the shape, data types, grid contract and hardware limits independently of the kernel algorithm. A new tile or K split using the same ABI does not require a new C++ geometry rule. A new operand format or addressing convention needs its own implementation.

| Launch | Parameters | Driver buffer |
|---|---|---:|
| Scalar | A, B, C, A scales, B scales, alpha, M, N, K | 60 B |
| TMA | B, B scales, alpha, M, N, K and maps for A, A scales, C | 512 B |
| TMA with a weight-scale map | Same scalars and maps for A, A scales, B scales, C | 640 B |

The W64 packer remains available for all three signatures. TMA plans encode map templates once and update addresses on private copies. Legacy exports without an ABI field keep their original signature. Every launch supplies the full declared parameter buffer.

### Small batch split-K

With `set_autotune(None)` at M=4, 8, 16, 24 and 32 the bundled profile can select a four-warp split-K kernel for narrow projections. The [kernel guide](kernels/sm_120/README.md) lists the tested thresholds. Each block reduces its own partials in FP32. Existing prepared weights, bindings and graph capture work unchanged. Rebuild the native library when updating from an older checkout.

### Glimmer prefill

The two 128 × 256 kernels use 384 threads, a producer warpgroup and two compute warpgroups. Each CTA advances through its assigned output tiles by the grid size. `launch.persistent` and `launch.scheduler = "grid_stride"` tell the loader to cap the grid at the device's SM count. The producer continues loading the next tile during the 64 × 64 ping-pong epilogue. Each tile keeps its full K reduction local.

With autotuning off, the gate/up bucket selects the M64 kernel from M=641. The down bucket selects N64 from M=4097. Both rankings keep the earlier kernel as a second choice for incompatible N tiles. The optional `fallback_min_blocks_per_sm` variant field keeps these large tiles out of the neighbor estimate for small grids. Explicit rankings and direct PTX loads bypass this performance threshold.

### Audited shapes

Each entry in `variants` stores `validated_shapes` alongside the file name and PTX body checksum. The top-level `validated_shape_order` is `["M", "K", "N"]`. For example, `[16384,6656,39936]` refers to the Glimmer gate/up projection. The C++ launch API takes M, N, K.

Record a shape only after direct offline kernel comparison and output validation for that PTX body. An interval hit, a fallback prediction or a calibration sample by itself does not qualify. Leave the list empty for a new kernel until audited. Clear and revalidate entries if the PTX body changes, and recheck selections after changing rankings. The list documents measured coverage. Only entries in the matching profile’s `autotuned_shapes` override the range rules. Recording an audit does not select a winner.

To refresh coverage without changing dispatch, supply a complete CSV of reviewed results with columns `m,k,n,file,body_sha256`. Extra columns are ignored. Each hash must match the PTX body in the manifest.

```bash
python helper/build_profiles.py kernels/sm_120/a4w4_dense_nvfp4/manifest.json kernels/sm_120/a4w4_dense_nvfp4/updated.json \
    --validated-shapes validated_shapes.csv
```

This replaces all audit lists. Kernels absent from the CSV receive an empty list. You can also supply the flag when rebuilding the fallback profiles. Updating timings alone preserves existing audits and never promotes a timing sample to a validated shape.

### Extend the offline profiles

Add each kernel and its metadata to `variants` and keep the PTX in the same directory. The manifest field `weight_layout` selects the common format for ranked kernels and fallback candidates. A legacy manifest with a single layout can omit this field. Provide a CSV with columns `file,body_sha256,gpu,driver,sm_count,m,n,k,us`. Use the same GPU, driver and layout throughout, and record median microseconds per GEMM. The builder replaces the profiles, so include measurements for every kernel you want eligible for fallback. It preserves explicit rankings.

```bash
python helper/build_profiles.py kernels/sm_120/a4w4_dense_nvfp4/manifest.json timings.csv kernels/sm_120/a4w4_dense_nvfp4/updated.json
```

Validate the new manifest before deploying it. The CSV is only used offline.

## Starting a new kernel

**Generate the first PTX with GemLite.** Save the untouched export, tuning configuration, shape and compiler provenance before editing any instructions. Clean the exported parameter list and optimize that PTX directly. Compare against the original GemLite kernel at identical shapes, then validate and benchmark using the NVIDIA driver before updating the manifest.

### Reproduce NVFP4 activation PTX

The exporter selects a 1 × 1024 tile with four warps so each lane processes eight values. It calls GemLite's `scale_activations_nvfp4_triton_kernel` and saves the original PTX for the activation modes and input types. It checks the expected instruction patterns before adapting the addressing, scaling and launch ABI. An unknown compiler pattern raises an error.

```bash
run=$(mktemp -d)
python -m gemlite.ptx.helper.export_activation "$run/originals" "$run/act_quant_1x1024.ptx"
cmp "$run/act_quant_1x1024.ptx" gemlite/ptx/kernels/sm_120/act_quant_nvfp4/act_quant_1x1024.ptx
```

Use `--reuse` with the saved originals and a new output path when iterating on the PTX rewrite. Pass `--tile 512` or `--tile 2048` with `--reuse` to regenerate the corresponding variant from the same originals.

## Capture a Triton baseline offline

From the GemLite checkout, use the Python environment that runs Triton and has `pynvml`. Run each offline export in its own process. The positional dimensions for this exporter are M, K, N, matching `examples/eval_flops.py`.

```bash
out=$(mktemp -d)
python -m gemlite.ptx.helper.export_dense "$out" 4096 8192 8192
python -m gemlite.ptx.helper.export_dense "$out" 16384 16384 16384
```

The exporter runs GemLite's fast CUDA graph autotuner. It saves the winner's original PTX and CUBIN byte for byte in `sm_120/a4w4_dense_nvfp4/references/<M>x<K>x<N>/`. The adjacent `reference.json` records the launch ABI, selected tile, compiler versions, target, assembler path, flags and hashes. The exporter invokes the installed Triton NVIDIA backend's assembler stage again and stops on a CUBIN mismatch. Existing references are protected from overwrites.

To also generate driver candidates, append `--driver-ptx-version 90` to an export command in a fresh directory. This requests PTX ISA 9.0 from Triton. Each reference directory keeps `original.ptx` untouched. The fixed control is `gemm_<M>x<N>x<K>_v1.ptx` and the reusable aligned candidate is `gemm_<M>x<N>x<K>_v2.ptx`. These names use tile sizes. Candidate suffixes are local to the reference directory. Benchmark the aligned candidates through the target driver before publishing any manifest rankings. The original CUBIN stays offline. This command uses the Triton 3.9 NVIDIA backend API and does not run during inference.

## Native shape lookup

For multiple shapes, keep a dispatch handle on one CUDA context. The C API takes **M, N, K**. Pass zero for M to obtain a packing-only plan. The Python adapter uses one dispatch per path and device and caches each resolved plan.

```cpp
glptx_dispatch* dispatch = nullptr;
if (glptx_open(manifest, &dispatch))
    throw std::runtime_error(glptx_error());
const glptx_plan* plan = glptx_resolve(dispatch, M, N, K);
if (!plan) {
    glptx_close(dispatch);
    throw std::runtime_error(glptx_error());
}
// Use the borrowed plan for binding or glptx_gemm_prepared.
// Close once, after all users have finished.
glptx_close(dispatch);
```

Concurrent resolves on the same CUDA context are safe. The dispatch owns every returned plan. Never call `glptx_release` on a borrowed plan. The one-shot `glptx_load` and `glptx_load_packer` APIs below still return individually owned plans and reopen the source on each call.

The lookup benchmark explicitly selects `none` to verify the saved routing table. Use `./helper/bench_lookup kernels/sm_120/a4w4_dense_nvfp4/manifest.json --bundled` to report exact and non-exact hits separately using the first dense profile and the audit lists. To select a custom workload, pass rows of `M K N expected_file` on standard input. For the bundled profile, run the following from the PTX directory.

```bash
make bench_lookup
manifest=kernels/sm_120/a4w4_dense_nvfp4/manifest.json
jq -r '.dispatch_profiles[0].autotuned_shapes | to_entries[] |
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

For eager serving, call `glptx_bind_weights(plan, b, sb, &weights)` after packing, then `glptx_launch_weights(weights, a, sa, alpha, c, stream)` for each new activation. A binding is specific to its M, N, K plan. Rebind if the weight addresses change. The binding holds the module and prepatches the weight-scale tensor map where used. Release it with `glptx_unbind_weights` after all streams and graphs finish.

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

`pack()` dispatches to `pack_triton()` or `pack_ptx()`. The PTX path converts weights and scales once and registers the final storage as `W_q` and `scales`. W64 stores 128 × 64 tiles in contiguous tensors with shapes `[K/128,N/64,4096]` and `[K/128,N/64,512]`. Conversion temporarily needs source and destination storage. Release your own references to the original tensors when they are no longer needed. All M sizes share the layer's storage.

### Checkpoints and additional layouts

PTX checkpoints extend the twelve legacy metadata fields with a stable layout ID, N and physical K. The loader restores the packed tensors directly. Use the matching backend when executing a checkpoint. To change layout, repack from the original weights or reload a compatible checkpoint. Changing the backend setting alone leaves existing tensors unchanged.

Register additional layouts in `packing.py` with a unique ID, conversion routine and storage validator. Use the same layout name in the manifest, PTX header and native loader. Keep the ABI and validation rules in sync. The regular path checks the selected plan's layout against the checkpoint before launching.

### Eager execution

With `make torch`, the adapter loads a separate `TORCH_LIBRARY` extension for the current environment. The C++ operators check tensor layouts, allocate outputs and use PyTorch's current CUDA stream. The direct C API remains available independently. Without the extension Python uses the ctypes adapter and the existing Triton activation quantizer.

With the extension and the bundled profile, the PTX backend uses native NVFP4 activation quantization for BF16 and FP16. Set `GEMLITE_PTX_ACTIVATION=triton` before creating plans to compare with the Triton path. Performance depends on M, scale mode and any fused activation. Profiles without a quantizer retain the earlier Triton path. Warm up the desired mode before graph capture.

The bridge keeps plan and weight tokens in indexed slots. The generation in each token protects against stale calls after a slot is reused. Lookups pin the slot until the call returns. Creation and recycling use a writer lock. Buffer lifetimes must still cover asynchronous execution and graph replay. Bind again after changing storage, dtype or layout.

### Prequantized activations

```python
from gemlite import ptx

plan = ptx.load(None, m, n, k)  # Environment override or bundled manifest
run = plan.bind(a, layer.W_q, a_scales, layer.scales, alpha)
output = run()  # Asynchronous, reuses the bound output on every call
project = plan.bind_weights(layer.W_q, layer.scales)
output = project(a, a_scales, alpha)  # New activations and a fresh output
# With make torch and an activation_quant profile, optional standalone quantization
q, scales, alpha = plan.quantize_for_gemm(x, layer.meta_scale)
output = project(q, scales, alpha)
```

A has shape `[M,K/2]` and A scales have shape `[M,K/16]`, both row-major. A scales may include padding up to the next multiple of 16 rows. A direct `plan(...)` call expects weights in the plan's layout. For standalone experiments, `bind` also accepts the native input views of B and B scales with shapes `[K/2,N]` and `[N,K/16]`, and unit K and N strides respectively. This form converts raw inputs once per binding. Pass the layer's own tensors to share its buffers across bindings.

Warm up each device and shape before graph capture. Keep bindings and tensors alive until replay completes. Rebind and recapture after changing weights or backends. Model loading and execution on different CUDA streams require the usual stream synchronization. The adapter caches plans for the process lifetime. Use a new process for changed artifacts. GemLite uses fixed launch settings for Triton activation quantization. The direct C++ path takes prequantized activations.

For prequantized NVFP4 checkpoints in vLLM, set these variables before starting the workers. Use the supported BF16 output and 2D scale layout. The optional manifest override must be readable by each worker.

```bash
export VLLM_GEMLITE_ENABLE=1
export VLLM_GEMLITE_ENABLE_LIST=A4W4_NVFP_DYNAMIC
export GEMLITE_BACKEND=ptx
```
