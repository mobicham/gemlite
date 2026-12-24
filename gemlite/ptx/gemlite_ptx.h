// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#define GLPTX_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

// Dense NVFP4 -> BF16. All addresses are 16-byte aligned device pointers.
// A [M,K/2] and B [N,K/2] store consecutive E2M1 pairs, low nibble first.
// A scales [M,K/16] and B scales [K/16,N] store E4M3. All four are row-major.
// alpha points to one FP32 scalar. C [M,N] is row-major BF16, disjoint from inputs.
typedef struct {
    CUdeviceptr a, b, a_scales, b_scales, alpha, c;
} glptx_buffers;

typedef struct glptx_plan glptx_plan;
typedef struct glptx_call glptx_call;

// ABI capabilities are checked once when the manifest or direct PTX is
// opened. The returned format belongs to the plan. Dtypes are PTX names.
typedef struct {
    const char *abi, *scale_dtype, *output_dtype, *acc_dtype;
    int activation_bits, weight_bits, group_size, has_alpha, k_alignment, scale_row_multiple;
} glptx_format;
GLPTX_API const glptx_format* glptx_plan_format(const glptx_plan* plan);
GLPTX_API const char* glptx_plan_operation(const glptx_plan* plan);

// Open a dense or activation manifest once per CUDA context and file.
// Standalone activation dispatches only support the quantizer API.
// Resolve dense plans on that context before graph capture. Concurrent
// resolves are safe. M=0 requests a packing-only plan.
// Returns a borrowed plan valid until close, or NULL on error (glptx_error).
// Never glptx_release a borrowed plan. Finish all users before calling close.
typedef struct glptx_dispatch glptx_dispatch;
GLPTX_API int glptx_open(const char* path, glptx_dispatch** dispatch);
// Scope the profile, rankings, and plan cache to one declared operation.
GLPTX_API int glptx_open_operation(const char* path, const char* operation, glptx_dispatch** dispatch);
// Null mode reads GEMLITE_PTX_AUTOTUNE once at open (fast by default).
// Run uncached GEMMs before graph capture. Pass "none" for manifest routing.
GLPTX_API int glptx_open_tuned(const char* path, const char* operation, const char* mode, glptx_dispatch** out);
// Set the mode before resolving a plan. Changing it affects subsequent
// resolutions and quantizer calls. Existing GEMM plans and bindings stay
// fixed. Resolve again and warm up before capturing a different winner.
GLPTX_API int glptx_set_autotune(glptx_dispatch* dispatch, const char* mode);
// Optional stream-aware allocator for the temporary L2 eviction buffer.
// Install before resolving plans or loading a quantizer. Keep callbacks live
// until all handles are released. Return zero on allocation failure.
typedef CUdeviceptr (*glptx_alloc_fn)(size_t bytes, CUstream stream, int device);
typedef void (*glptx_free_fn)(CUdeviceptr ptr);
GLPTX_API int glptx_set_allocator(glptx_dispatch*, glptx_alloc_fn, glptx_free_fn);
GLPTX_API const glptx_plan* glptx_resolve(glptx_dispatch* dispatch, int m, int n, int k);
GLPTX_API void glptx_close(glptx_dispatch* dispatch);

// Optional activation_quant profile. A nonzero scratch address points to
// four private bytes and requests dynamic scaling (meta is written). With
// scratch=0, meta is the supplied FP32 multiplier unless the caller sets
// GLPTX_DYNAMIC_SCALE for fused decode. Inputs are contiguous.
// mode: BF16 0..7 or FP16 8..15. The low bits select none, silu, gelu,
// gelu_tanh, relu2, silu_and_mul, gelu_and_mul, gelu_tanh_and_mul.
// Output sizes: M*K/2 bytes and round_up(M,16)*K/16 E4M3 scale bytes.
typedef struct glptx_quant glptx_quant;
enum { GLPTX_DYNAMIC_SCALE = 16 };
// Test the input and output addresses before omitting dynamic scratch.
// The normal dimension and buffer checks still apply to every launch.
static inline int glptx_quantize_fused(int m, int stride, int k, int mode,
                                       CUdeviceptr x, CUdeviceptr out) {
    return stride == k && !(mode & 7) && !(x & 15) && !(out & 3) &&
           m > 0 && k > 0 && (long long)m * k <= 8192;
}

// The old inline helper describes the original ABI. Query the loaded module
// for the actual fused limit before allocating reduction scratch.
GLPTX_API int glptx_quantize_can_fuse(const glptx_quant* q, int m, int stride, int k, int mode,
                                      CUdeviceptr x, CUdeviceptr out);
GLPTX_API int glptx_has_quantizer(const glptx_dispatch* dispatch);
GLPTX_API int glptx_load_quantizer(const glptx_dispatch* dispatch, glptx_quant** out);
// Measured cache misses with median GPU microseconds. The JSON snapshot
// is valid until the next call on this thread. Either handle may be null.
GLPTX_API const char* glptx_tuning_results(const glptx_dispatch* dispatch, const glptx_quant* quant);
GLPTX_API void glptx_release_quantizer(glptx_quant* quant);
GLPTX_API CUresult glptx_quantize(const glptx_quant* quant, int m, int stride, int k, int mode,
                                  CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales, CUdeviceptr meta,
                                  CUdeviceptr scratch, CUstream stream);

// Optional dynamic-only path. With a non-null FP32 weight multiplier,
// meta receives the final GEMM alpha, 1/(weight * activation multiplier).
GLPTX_API int glptx_can_fuse_alpha(const glptx_dispatch* dispatch);
GLPTX_API CUresult glptx_quantize_for_gemm(const glptx_quant* q, int m, int stride, int k, int mode,
                                          CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales,
                                          CUdeviceptr meta, CUdeviceptr scratch, CUdeviceptr weight,
                                          CUstream stream);

// One-shot calls return independent plans. Release each with glptx_release.
// Keep a dispatch open with glptx_open to reuse measurements across resolves.
// Use a current CUDA context. Load a trusted manifest.json or one aligned PTX.
// Loading uses the dispatch policy, validates the ABI and JITs once per live module.
// Setup calls return zero on success. glptx_error() is thread-local.
GLPTX_API int glptx_load(const char* path, int m, int n, int k, glptx_plan** plan);
// Set up the weight format before M is known. This handle only supports
// layout queries, packing and release. Use glptx_load for each GEMM shape.
GLPTX_API int glptx_load_packer(const char* path, int n, int k, glptx_plan** plan);
GLPTX_API const char* glptx_layout(const glptx_plan* plan);
GLPTX_API const char* glptx_error(void);
// Empty until the first real GEMM for an untuned shape. No input or output
// pointers are retained by a plan after measuring the candidates.
GLPTX_API const char* glptx_id(const glptx_plan* plan);
// M used for lookup only. All operands and launch geometry use the requested M.
GLPTX_API int glptx_bucket_m(const glptx_plan* plan);
GLPTX_API void glptx_release(glptx_plan* plan);

// Query once when loading a plan. W64 kernels require a one-time rearrangement
// of B and B scales before binding. Supply two disjoint output buffers of
// N*K/2 and N*K/16 bytes, separate from the two GemLite source buffers.
// Use the packed addresses in glptx_buffers.b and .b_scales thereafter.
// W64 weights are reusable for all W64 plans with the same N and K.
GLPTX_API int glptx_requires_pack(const glptx_plan* plan);
GLPTX_API CUresult glptx_pack_weights(const glptx_plan* plan, CUdeviceptr b, CUdeviceptr sb, CUdeviceptr w64,
                           CUdeviceptr scales, CUstream stream);
// Both binding APIs require a winner. If glptx_id is empty, run
// glptx_gemm_prepared once with real buffers outside CUDA graph capture.
GLPTX_API int glptx_bind_prepared(const glptx_plan* plan, const glptx_buffers* buffers, glptx_call** call);
GLPTX_API CUresult glptx_gemm_prepared(const glptx_plan* plan, const glptx_buffers* buffers, CUstream stream);

// Hold one layer's prepared W64 buffers fixed and vary activations and output.
// The binding retains the module. Keep the two device buffers live and
// immovable until all launches and graph replays have completed.
typedef struct glptx_weights glptx_weights;
GLPTX_API int glptx_bind_weights(const glptx_plan* plan, CUdeviceptr b, CUdeviceptr sb, glptx_weights** out);
GLPTX_API CUresult glptx_launch_weights(const glptx_weights* weights, CUdeviceptr a, CUdeviceptr sa,
                               CUdeviceptr alpha, CUdeviceptr c, CUstream stream);
GLPTX_API void glptx_unbind_weights(glptx_weights* weights);

// Original two-dimensional layout only. These reject W64 plans.
GLPTX_API CUresult glptx_gemm(const glptx_plan* plan, const glptx_buffers* buffers, CUstream stream);

// Direct path. Bind once outside timing, then call glptx_launch on the same
// context. Keep buffers and the bound call alive through replay and completion.
GLPTX_API int glptx_bind(const glptx_plan* plan, const glptx_buffers* buffers, glptx_call** call);
GLPTX_API CUresult glptx_launch(const glptx_call* call, CUstream stream);
GLPTX_API void glptx_unbind(glptx_call* call);

#ifdef __cplusplus
}
#endif
