// SPDX-License-Identifier: Apache-2.0
// Optional adapter. Keep libgemlite_ptx independent of PyTorch and libcudart.
#include "gemlite_ptx.h"
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <mutex>
#include <string_view>
#include "handles.h"
#include <c10/cuda/CUDACachingAllocator.h>

namespace {
using at::Tensor;
using c10::intrusive_ptr;

CUdeviceptr allocate_eviction(size_t bytes, CUstream stream, int device) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    try {
        auto ptr = c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(
            bytes, reinterpret_cast<cudaStream_t>(stream));
        return reinterpret_cast<CUdeviceptr>(ptr);
    } catch (const c10::OutOfMemoryError&) {
        // The driver adapter translates a null allocation into the same
        // actionable error for the native, ctypes and PyTorch paths.
        return 0;
    }
}

void release_eviction(CUdeviceptr ptr) {
    c10::cuda::CUDACachingAllocator::raw_delete(reinterpret_cast<void*>(ptr));
}

struct Dispatch final : torch::CustomClassHolder {
    glptx_dispatch* ptr = nullptr;
    int device;
    glptx_quant* quant = nullptr;
    std::once_flag init;
    std::atomic<bool> quant_ready{false};
    std::string tuning_results() const {
        const char* result = glptx_tuning_results(ptr, quant_ready.load() ? quant : nullptr);
        TORCH_CHECK(result, glptx_error());
        return result;
    }
    void set_autotune(const std::string& mode) {
        TORCH_CHECK(!glptx_set_autotune(ptr, mode.c_str()), glptx_error());
    }
    bool can_fuse_alpha() const { return glptx_can_fuse_alpha(ptr); }
    bool has_quantizer() const { return glptx_has_quantizer(ptr); }
    Dispatch(const std::string& path, const std::string& mode) : device(c10::cuda::current_device()) {
        TORCH_CHECK(!glptx_open_tuned(path.c_str(), nullptr, mode.empty() ? nullptr : mode.c_str(), &ptr), glptx_error());
        TORCH_CHECK(!glptx_set_allocator(ptr, allocate_eviction, release_eviction), glptx_error());
    }
    ~Dispatch() override { glptx_release_quantizer(quant); glptx_close(ptr); }
};

CUdeviceptr address(const Tensor& t) {
    return reinterpret_cast<CUdeviceptr>(t.data_ptr());
}

// The boxed op takes a checked integer token instead of a Python custom
// class. Only creation and retirement modify the registry's free list.
template<class T> struct Handle : torch::CustomClassHolder {
    inline static gemlite_ptx::Handles<T> objects;
    const int64_t id;
    explicit Handle(std::shared_ptr<T> value) : id(objects.add(std::move(value))) {}
    static auto get(int64_t token) { return objects.get(token); }
    ~Handle() override { objects.close(id); }
};

struct Plan final {
    intrusive_ptr<Dispatch> owner;
    const glptx_plan* ptr;
    int64_t m, n, k;
    bool packed;
    int64_t packed_k, weight_k, scale_k, scale_rows, tile_bytes, tile_scales;
    at::ScalarType scale_type, output_type;
    bool has_alpha;

    Plan(intrusive_ptr<Dispatch> owner, int64_t m, int64_t n, int64_t k)
        : owner(std::move(owner)), m(m), n(n), k(k) {
        TORCH_CHECK(m >= 0 && n > 0 && k > 0 && m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX,
                    "Expected int32 dimensions");
        c10::cuda::CUDAGuard guard(this->owner->device);
        ptr = glptx_resolve(this->owner->ptr, m, n, k);
        TORCH_CHECK(ptr, glptx_error());
        packed = glptx_requires_pack(ptr);
        const auto& f = *glptx_plan_format(ptr);
        packed_k = k/(8/f.activation_bits);
        weight_k = k/(8/f.weight_bits);
        scale_k = k/f.group_size;
        scale_rows = ((m+f.scale_row_multiple-1)/f.scale_row_multiple)*f.scale_row_multiple;
        tile_bytes = 128*64/(8/f.weight_bits);
        tile_scales = 128*64/f.group_size;
        has_alpha = f.has_alpha;
        scale_type = dtype(f.scale_dtype);
        output_type = dtype(f.output_dtype);
    }
    static at::ScalarType dtype(std::string_view name) {
        if (name == "bf16") return at::kBFloat16;
        if (name == "fp8e4nv") return at::kFloat8_e4m3fn;
        TORCH_CHECK(false, "Unsupported GemLite tensor type ", name);
    }

    int64_t handle() const { return reinterpret_cast<int64_t>(ptr); }
    void device(const Tensor& t) const {
        TORCH_CHECK_VALUE(t.is_cuda() && t.get_device() == owner->device && t.layout() == at::kStrided,
                          "Expected a strided tensor on the plan's CUDA device");
    }
    void weights(const Tensor& b, const Tensor& sb) const {
        device(b);
        device(sb);
        if (packed) {
            TORCH_CHECK_VALUE(b.scalar_type() == at::kByte && b.is_contiguous() &&
                              b.sizes().equals({k/128, n/64, tile_bytes}), "Expected W64 B tiles");
            TORCH_CHECK_VALUE(sb.scalar_type() == scale_type && sb.is_contiguous() &&
                              sb.sizes().equals({k/128, n/64, tile_scales}), "Expected W64 B scales");
        } else {
            TORCH_CHECK_VALUE(b.scalar_type() == at::kByte && b.sizes().equals({weight_k, n}) &&
                              b.strides().equals({1, weight_k}), "Expected transposed B");
            TORCH_CHECK_VALUE(sb.scalar_type() == scale_type && sb.sizes().equals({n, scale_k}) &&
                              sb.strides().equals({1, n}), "Expected transposed B scales");
        }
    }
    Tensor output(const Tensor& a, const Tensor& sa, const Tensor& alpha) const {
        device(a);
        device(sa);
        if (has_alpha) device(alpha);
        TORCH_CHECK_VALUE(m && a.scalar_type() == at::kByte && a.sizes().equals({m,packed_k}) &&
                          a.strides().equals({packed_k,1}), "Invalid PTX A layout");
        TORCH_CHECK_VALUE(sa.scalar_type() == scale_type && sa.dim() == 2 &&
                          (sa.size(0) == m || sa.size(0) == scale_rows) &&
                          sa.size(1) == scale_k && sa.strides().equals({scale_k,1}), "Invalid PTX A scales");
        TORCH_CHECK_VALUE(!has_alpha || (alpha.scalar_type() == at::kFloat && alpha.numel() == 1),
                          "PTX alpha must be a single FP32 scale");
        return at::empty({m,n}, a.options().dtype(output_type));
    }
};

struct Weights final {
    std::shared_ptr<Plan> plan;
    Tensor b, sb;
    CUdeviceptr b_ptr, sb_ptr;
    int64_t b_elements, sb_elements;
    glptx_weights* binding = nullptr;

    Weights(std::shared_ptr<Plan> p, Tensor data, Tensor scales)
        : plan(std::move(p)), b(std::move(data)), sb(std::move(scales)) {
        c10::cuda::CUDAGuard guard(plan->owner->device);
        plan->weights(b, sb);
        b_ptr = address(b);
        sb_ptr = address(sb);
        b_elements = b.numel();
        sb_elements = sb.numel();
        TORCH_CHECK(!glptx_bind_weights(plan->ptr, b_ptr, sb_ptr, &binding), glptx_error());
    }
    ~Weights() { glptx_unbind_weights(binding); }
};

CUstream current_stream(c10::DeviceIndex device) {
    return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device).stream());
}

std::tuple<Tensor, Tensor, Tensor> quantize_impl(const Tensor& input, const std::optional<Tensor>& meta,
                                           const Tensor* weight,
                                           int64_t token, int64_t activation) {
    auto plan = Handle<Plan>::get(token);
    c10::cuda::CUDAGuard guard(plan->owner->device);
    plan->device(input);
    TORCH_CHECK_VALUE(input.dim() >= 1 && input.is_contiguous() && input.size(-1) > 0 &&
                      input.size(-1) <= INT32_MAX && plan->m > 0 &&
                      input.numel() == plan->m * input.size(-1) &&
                      (input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kHalf) &&
                      activation >= 0 && activation <= 7, "Invalid NVFP4 activation input");
    auto& d = *plan->owner;
    auto stream = current_stream(d.device);
    std::call_once(d.init, [&] {
        CUstreamCaptureStatus status;
        TORCH_CHECK(cuStreamIsCapturing(stream, &status) == CUDA_SUCCESS &&
                    status == CU_STREAM_CAPTURE_STATUS_NONE, "Warm up the quantizer before CUDA capture");
        TORCH_CHECK(!glptx_load_quantizer(d.ptr, &d.quant), glptx_error());
        d.quant_ready.store(true);
    });
    if (meta) {
        plan->device(*meta);
        TORCH_CHECK_VALUE(meta->scalar_type() == at::kFloat && meta->numel() == 1, "Expected FP32 meta scale");
    }
    auto options = input.options();
    auto out = at::empty({plan->m, plan->packed_k}, options.dtype(at::kByte));
    auto scales = at::empty({plan->scale_rows,plan->scale_k}, options.dtype(plan->scale_type));
    const auto x = address(input), y = address(out);
    int mode = int(activation) + 8*(input.scalar_type() == at::kHalf);
    Tensor scale;
    CUdeviceptr scratch = 0;
    if (meta) {
        scale = *meta;
    } else {
        mode |= GLPTX_DYNAMIC_SCALE;
        bool fused = glptx_quantize_can_fuse(d.quant, plan->m, input.size(-1), plan->k, mode, x, y);
        scale = at::empty({fused ? 1 : 2}, options.dtype(at::kFloat));
        if (!fused) {
            // Keep the private reduction word in the same allocation. Shrinking
            // the logical shape retains storage and avoids another tensor.
            scale.resize_({1});
            scratch = address(scale) + sizeof(float);
        }
    }
    if (weight) {
        plan->device(*weight);
        TORCH_CHECK_VALUE(weight->scalar_type() == at::kFloat && weight->numel() == 1,
                          "Expected FP32 weight multiplier");
    }
    auto status = glptx_quantize_for_gemm(d.quant, plan->m, input.size(-1), plan->k, mode, x, y,
                                         address(scales), address(scale), scratch,
                                         weight ? address(*weight) : 0, stream);
    TORCH_CHECK(status != CUDA_ERROR_UNKNOWN, glptx_error());
    TORCH_CHECK(status == CUDA_SUCCESS, "PTX activation quantization error ", int(status));
    return {out,scales,scale};
}

std::tuple<Tensor, Tensor, Tensor> quantize(const Tensor& input, const std::optional<Tensor>& meta,
                                           int64_t token, int64_t activation) {
    return quantize_impl(input, meta, nullptr, token, activation);
}

std::tuple<Tensor, Tensor, Tensor> quantize_for_gemm(const Tensor& input, const Tensor& weight,
                                                    int64_t token, int64_t activation) {
    return quantize_impl(input, std::nullopt, &weight, token, activation);
}

Tensor gemm(const Tensor& a, const Tensor& b, const Tensor& sa, const Tensor& sb,
            const Tensor& alpha, int64_t token) {
    auto plan = Handle<Plan>::get(token);
    c10::cuda::CUDAGuard guard(plan->owner->device);
    plan->weights(b, sb);
    auto out = plan->output(a, sa, alpha);
    glptx_buffers bufs{address(a),address(b),address(sa),address(sb),address(alpha),address(out)};
    auto status = glptx_gemm_prepared(plan->ptr, &bufs, current_stream(plan->owner->device));
    TORCH_CHECK(status != CUDA_ERROR_UNKNOWN, glptx_error());
    TORCH_CHECK(status == CUDA_SUCCESS, "PTX GEMM failed, check aligned buffers, CUDA error ", int(status));
    return out;
}

Tensor gemm_bound(const Tensor& a, const Tensor& sa, const Tensor& alpha,
                  int64_t token) {
    auto w = Handle<Weights>::get(token);
    c10::cuda::CUDAGuard guard(w->plan->owner->device);
    // Packed kernels address flat W64 storage. A metadata-only reshape is
    // safe if the same contiguous bytes are still at the bound addresses.
    if (!w->plan->packed) w->plan->weights(w->b, w->sb);
    TORCH_CHECK(w->b.numel() == w->b_elements && w->sb.numel() == w->sb_elements &&
                (!w->plan->packed || (w->b.is_contiguous() && w->sb.is_contiguous())) &&
                w->b.scalar_type() == at::kByte && w->sb.scalar_type() == w->plan->scale_type &&
                address(w->b) == w->b_ptr && address(w->sb) == w->sb_ptr,
                "Weight storage changed, bind the weights again");
    auto out = w->plan->output(a, sa, alpha);
    auto status = glptx_launch_weights(w->binding, address(a), address(sa), address(alpha), address(out),
                                       current_stream(w->plan->owner->device));
    TORCH_CHECK(status != CUDA_ERROR_UNKNOWN, glptx_error());
    TORCH_CHECK(status == CUDA_SUCCESS, "PTX GEMM failed, check aligned buffers, CUDA error ", int(status));
    return out;
}
struct PlanHandle final : Handle<Plan> {
    PlanHandle(intrusive_ptr<Dispatch> owner, int64_t m, int64_t n, int64_t k)
        : Handle(std::make_shared<Plan>(std::move(owner),m,n,k)) {}
    int64_t handle() const { return get(id)->handle(); }
    int64_t key() const { return id; }
};
struct WeightHandle final : Handle<Weights> {
    WeightHandle(int64_t key, Tensor b, Tensor sb)
        : Handle(std::make_shared<Weights>(Handle<Plan>::get(key).share(),std::move(b),std::move(sb))) {}
    int64_t key() const { return id; }
};
} // namespace

TORCH_LIBRARY(gemlite_ptx, m) {
    m.class_<Dispatch>("Dispatch")
        .def(torch::init<std::string,std::string>(), "", {torch::arg("path"),torch::arg("mode") = std::string()})
        .def("set_autotune", &Dispatch::set_autotune)
        .def("tuning_results", &Dispatch::tuning_results)
        .def("has_quantizer", &Dispatch::has_quantizer)
        .def("can_fuse_alpha", &Dispatch::can_fuse_alpha);
    m.class_<PlanHandle>("Plan").def(torch::init<intrusive_ptr<Dispatch>,int64_t,int64_t,int64_t>())
        .def("handle", &PlanHandle::handle).def("key", &PlanHandle::key);
    m.class_<WeightHandle>("Weights").def(torch::init<int64_t,Tensor,Tensor>()).def("key", &WeightHandle::key);
    m.def("quantize", &quantize);
    m.def("quantize_for_gemm", &quantize_for_gemm);
    m.def("gemm", &gemm);
    m.def("gemm_bound", &gemm_bound);
}
