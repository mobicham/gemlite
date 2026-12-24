// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gemlite_ptx.h"
#include <atomic>
#include <memory>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <string_view>
#include <type_traits>
#include <utility>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// The operation adapter supplies compatible candidates, the shape key and
// an enqueue callback. Timing and recording never inspect an operation ABI.
namespace gemlite_ptx {
namespace tuning {
using json = nlohmann::json;
enum class Mode { Disabled, Fast, Max };

inline Mode mode(const char* name) {
    if (!name) name = std::getenv("GEMLITE_PTX_AUTOTUNE");
    if (!name || std::string_view(name) == "fast") return Mode::Fast;
    if (std::string_view(name) == "max") return Mode::Max;
    if (std::string_view(name) == "none" || std::string_view(name) == "None" ||
        std::string_view(name) == "off") return Mode::Disabled;
    throw std::invalid_argument("PTX autotune must be fast, max or none");
}

inline void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    throw std::runtime_error(std::string("PTX autotune: ") + (reason ? reason : std::to_string(status)));
}

inline void require_uncaptured(CUstream stream) {
    CUstreamCaptureStatus status;
    check(cuStreamIsCapturing(stream, &status));
    if (status != CU_STREAM_CAPTURE_STATUS_NONE)
        throw std::runtime_error("Warm up this PTX shape before CUDA graph capture");
}

struct Stream {
    CUstream value = nullptr;
    Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING)); }
    Stream(const Stream&) = delete;
    ~Stream() { cuStreamDestroy(value); }
};

struct Event {
    CUevent value = nullptr;
    Event() { check(cuEventCreate(&value, CU_EVENT_DEFAULT)); }
    Event(const Event&) = delete;
    ~Event() { cuEventDestroy(value); }
};

struct Graph {
    CUgraphExec exec = nullptr;
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() { if (exec) cuGraphExecDestroy(exec); }

    template<class Enqueue>
    void record(CUstream stream, Enqueue enqueue) {
        CUgraph graph = nullptr;
        check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        try {
            enqueue();
        } catch (...) {
            cuStreamEndCapture(stream, &graph);
            if (graph) cuGraphDestroy(graph);
            throw;
        }
        check(cuStreamEndCapture(stream, &graph));
        const auto status = cuGraphInstantiate(&exec, graph, 0);
        cuGraphDestroy(graph);
        check(status);
    }
};

struct Options {
    std::atomic<Mode> policy;
    glptx_alloc_fn alloc = nullptr;
    glptx_free_fn release = nullptr;
    CUdevice device{};
    int l2_bytes = 0;

    void set_device(CUdevice active) {
        device = active;
        if (cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device) != CUDA_SUCCESS ||
                l2_bytes <= 0)
            l2_bytes = 256 * 1024 * 1024;
    }

    explicit Options(Mode mode) : policy(mode) {}
};

// One temporary L2-sized allocation holds both rotated inputs and eviction
// storage. Large streaming operations do not need either.
struct Eviction {
    CUdeviceptr ptr = 0;
    CUstream stream;
    int bytes = 0;
    glptx_free_fn release;
    Eviction(CUstream stream, const Options& opts, bool streaming) : stream(stream), release(opts.release) {
        if (streaming) return;
        bytes = opts.l2_bytes;
        if (opts.alloc) {
            ptr = opts.alloc(bytes, stream, opts.device);
        } else {
            const auto rc = cuMemAllocAsync(&ptr, bytes, stream);
            if (rc != CUDA_ERROR_OUT_OF_MEMORY) check(rc);
        }
        if (!ptr) throw std::runtime_error("Insufficient memory for PTX L2 eviction. "
                                           "Use set_autotune(None) or precompute the shape.");
    }
    Eviction(const Eviction&) = delete;
    ~Eviction() {
        if (!ptr) return;
        if (release) release(ptr);
        else cuMemFreeAsync(ptr, stream);
    }
};

// A cache-sized memset leaves dirty lines that can be written back during
// the next sample. Issue only loads after initializing the scratch once.
// Derived from GemLite's vectorized load_ptr (two 16-byte loads per lane).
// Volatile retains the reads without a destination or a per-device build.
struct CacheReader {
    CUcontext ctx{};
    CUmodule module{};
    CUfunction function{};

    CacheReader() {
        static constexpr char source[] = R"ptx(
.version 7.0
.target sm_75
.address_size 64
.visible .entry touch(.param .u64 data, .param .u32 bytes)
.reqntid 128
{
    .reg .pred %p<2>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd0, [data];
    ld.param.u32 %r0, [bytes];
    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 12;
    mov.u32 %r2, %tid.x;
    shl.b32 %r2, %r2, 4;
    or.b32 %r1, %r1, %r2;
    add.u32 %r2, %r1, 2048;
    cvt.u64.u32 %rd1, %r1;
    add.s64 %rd1, %rd0, %rd1;
    setp.lt.u32 %p0, %r1, %r0;
    setp.lt.u32 %p1, %r2, %r0;
    @%p0 ld.volatile.global.v4.b32 {%r3,%r4,%r5,%r6}, [%rd1];
    @%p1 ld.volatile.global.v4.b32 {%r3,%r4,%r5,%r6}, [%rd1+2048];
    ret;
}
)ptx";
        check(cuCtxGetCurrent(&ctx));
        check(cuModuleLoadData(&module, source));
        const auto rc = cuModuleGetFunction(&function, module, "touch");
        if (rc != CUDA_SUCCESS) {
            cuModuleUnload(module);
            check(rc);
        }
    }
    CacheReader(const CacheReader&) = delete;
    ~CacheReader() {
        if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }

    void read(CUdeviceptr ptr, unsigned bytes, CUstream stream) const {
        bytes &= ~15u;
        if (!bytes) return;
        void* args[] = {&ptr, &bytes};
        check(cuLaunchKernel(function, 1 + (bytes - 1) / 4096, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
    }
};

// Serialize timing and clock warmup per device. CUDA modules belong to
// contexts, so share the reader only across tuners in the same context.
struct DeviceTiming {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    Clock::time_point last_measure{};
    std::map<unsigned long long, std::weak_ptr<CacheReader>> readers;
    static DeviceTiming& get(CUdevice device) {
        static std::mutex lock;
        static std::map<CUdevice, DeviceTiming> devices;
        std::lock_guard<std::mutex> guard(lock);
        return devices[device];
    }
    std::shared_ptr<CacheReader> reader() {
        CUcontext ctx;
        unsigned long long id;
        check(cuCtxGetCurrent(&ctx));
        check(cuCtxGetId(ctx, &id));
        for (auto it = readers.begin(); it != readers.end(); ) {
            if (it->second.expired()) it = readers.erase(it);
            else ++it;
        }
        auto& slot = readers[id];
        if (auto shared = slot.lock()) return shared;
        auto shared = std::make_shared<CacheReader>();
        slot = shared;
        return shared;
    }
};
// One read-only operand and its optional scale tensor can rotate between
// launches. Other traffic counts toward cache capacity but needs no copy.
struct Inputs {
    CUdeviceptr data;
    size_t bytes;
    CUdeviceptr scales;
    size_t scale_bytes, other_bytes;
    size_t max_copy_bytes = SIZE_MAX;  // The remainder is reserved for read-only eviction.

    bool measure_reuse = false;
    size_t scale_offset() const { return ((data & 15) + bytes + 15) & ~size_t(15); }
    size_t stride() const { return scale_offset() + ((scale_bytes + 15) & ~size_t(15)); }
    bool streaming(size_t cache) const { return bytes + scale_bytes + other_bytes >= 2*cache; }
};

inline float elapsed(const Event& start, const Event& stop) {
    float ms;
    check(cuEventElapsedTime(&ms, start.value, stop.value));
    return ms * 1000.f;
}

inline float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size()-1)/2] + values[values.size()/2]) * 0.5f;
}
// Only dispatch keys are rounded. A missing or empty list keeps exact M.
struct Buckets {
    std::vector<int> bounds;

    void load(const json& doc) {
        if (!doc.contains("buckets")) return;
        const auto& items = doc.at("buckets");
        if (!items.is_array()) throw std::invalid_argument("Expected buckets array");
        for (const auto& item : items) {
            if (!item.is_number_integer() || item <= 0 || item > INT32_MAX ||
                    (!bounds.empty() && item <= bounds.back()))
                throw std::invalid_argument("Expected strictly increasing positive int32 buckets");
            bounds.push_back(item.get<int>());
        }
    }

    int operator()(int m) const {
        if (!m || bounds.empty()) return m;
        const auto it = std::lower_bound(bounds.begin(), bounds.end(), m);
        return it == bounds.end() ? bounds.back() : *it;
    }
};

struct Tuner {
    std::shared_ptr<CacheReader> reader;  // Lazy, accessed under the device timing lock.
    const std::shared_ptr<Options> options;
    mutable std::mutex mutex;
    json records = json::object();
    explicit Tuner(std::shared_ptr<Options> options) : options(std::move(options)) {}

    json results() const {
        std::lock_guard<std::mutex> lock(mutex);
        return records;
    }

    // Dispatch owns the typed lookup cache. JSON is only a measurement report.
    // Each layer captures one complete operation including scratch initialization.
    template<class Key, class Enqueue, class Prepare = std::nullptr_t>
    size_t measure(const Key& key, int measured_m, const std::vector<std::string>& names,
                   Mode policy, CUstream stream, const Inputs& in, size_t pilot_index,
                   Enqueue enqueue, Prepare prepare = nullptr) {
        const size_t count = names.size();
        if (pilot_index >= count || policy == Mode::Disabled)
            throw std::logic_error("No compatible candidates for PTX autotuning");
        require_uncaptured(stream);
        auto& device = DeviceTiming::get(options->device);
        std::lock_guard<std::mutex> device_lock(device.mutex);
        const bool exhaustive = policy == Mode::Max;
        const bool streaming = in.streaming(options->l2_bytes);
        if (!streaming && !reader) reader = device.reader();
        Eviction cache(stream, *options, streaming);
        if (cache.ptr & 15) throw std::runtime_error("Unaligned PTX cache buffer");
        if (cache.bytes) check(cuMemsetD8Async(cache.ptr, 0, cache.bytes, stream));

        Stream recorder;
        Graph pilot;
        pilot.record(recorder.value, [&] { check(enqueue(pilot_index, recorder.value, in.data, in.scales)); });
        auto time_once = [&](const Graph& g) {
            Event begin, end;
            check(cuEventRecord(begin.value, stream));
            check(cuGraphLaunch(g.exec, stream));
            check(cuEventRecord(end.value, stream));
            check(cuEventSynchronize(end.value));
            return elapsed(begin, end);
        };
        check(cuGraphUpload(pilot.exec, stream));
        using Clock = DeviceTiming::Clock;
        unsigned warmup = 1;
        if (device.last_measure == Clock::time_point{} ||
                Clock::now() - device.last_measure >= std::chrono::seconds(2)) {
            // Prime the GPU on a representative kernel after a gap in timing.
            const float us = std::max(1.f, time_once(pilot));
            warmup = std::clamp(unsigned(std::ceil(5000.f/us)), 1u, 1024u);
            for (unsigned r = 1; r < warmup; ++r) check(cuGraphLaunch(pilot.exec, stream));
        }
        const float estimate = time_once(pilot);
        // Each timed graph consumes distinct inputs once. When scratch fills
        // up, accept a shorter window instead of repeating hot addresses.
        const size_t capacity = 1 + std::min<size_t>(cache.bytes, in.max_copy_bytes) / in.stride();
        std::vector<std::pair<CUdeviceptr, CUdeviceptr>> inputs{{in.data, in.scales}};
        size_t used = 0;
        auto extend = [&](size_t target) {
            while (inputs.size() < std::min(target, capacity)) {
                const auto base = cache.ptr + used;
                const auto ptr = base + (in.data & 15);
                const auto scales = in.scale_bytes ? base + in.scale_offset() : 0;
                check(cuMemcpyDtoDAsync(ptr, in.data, in.bytes, stream));
                if (in.scale_bytes)
                    check(cuMemcpyDtoDAsync(scales, in.scales, in.scale_bytes, stream));
                inputs.emplace_back(ptr, scales);
                used += in.stride();
            }
        };
        auto clear = [&] {
            if (streaming) return;
            reader->read(cache.ptr + used, cache.bytes - used, stream);
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) prepare(*reader, stream);
        };
        auto capture = [&](Graph& graph, size_t i) {
            graph.record(recorder.value, [&] {
                for (auto [data, scales] : inputs)
                    check(enqueue(i, recorder.value, data, scales));
            });
            check(cuGraphUpload(graph.exec, stream));
        };
        if (estimate < 50.f) {
            // A short batch amortizes the event/launch floor on tiny kernels.
            constexpr float window_us = 128.f;
            extend(64);
            if (inputs.size() < capacity) {
                Graph batch;
                capture(batch, pilot_index);
                clear();
                const float us = std::max(1.f, time_once(batch));
                extend(size_t(std::ceil(window_us * inputs.size() / us)));
            }
        }
        const size_t layers = inputs.size();
        // Include one warm pass when the operation can consume recently
        // produced data. Both passes share the same buffers and event pair.
        const size_t footprint = used + in.stride() + in.other_bytes;
        const unsigned replays = in.measure_reuse && footprint < size_t(cache.bytes) ? 2 : 1;
        std::vector<Graph> graphs(count);
        for (size_t i = 0; i < count; ++i) capture(graphs[i], i);
        std::vector<size_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> medians(count);
        std::vector<unsigned> counts(count);
        std::minstd_rand random;
        auto run = [&](unsigned rounds) {
            const size_t n = order.size();
            struct Sample { Event start, stop; size_t index; };
            std::vector<Sample> batch(n * rounds);
            for (unsigned r = 0; r < rounds; ++r) {
                if (r % 2 == 0) std::shuffle(order.begin(), order.end(), random);
                else std::reverse(order.begin(), order.end());
                for (size_t j = 0; j < n; ++j) {
                    auto& sample = batch[r*n+j];
                    sample.index = order[j];
                    clear();
                    check(cuEventRecord(sample.start.value, stream));
                    for (unsigned pass = 0; pass < replays; ++pass)
                        check(cuGraphLaunch(graphs[sample.index].exec, stream));
                    check(cuEventRecord(sample.stop.value, stream));
                }
            }
            check(cuStreamSynchronize(stream));
            // A single score per candidate, computed only from this stage.
            std::vector<std::vector<float>> samples(count);
            for (const auto& sample : batch)
                samples[sample.index].push_back(elapsed(sample.start, sample.stop)/(layers * replays));
            for (size_t i : order) {
                medians[i] = median(std::move(samples[i]));
                counts[i] += rounds;
            }
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return medians[a] == medians[b] ? a < b : medians[a] < medians[b];
            });
        };

        constexpr unsigned screen = 2;
        run(screen);
        const float fastest = medians[order.front()];
        while (order.size() > 1) {
            // Max screens every compatible kernel. Fast keeps the full
            // near-tie band and caps only the wider band at four.
            const float ratio = exhaustive ? 2.f : (order.size() > 4 ? 1.03f : 1.10f);
            if (medians[order.back()] <= fastest * ratio) break;
            order.pop_back();
        }
        if (order.size() > 1 || exhaustive) run(exhaustive ? 16 : 8);
        device.last_measure = Clock::now();
        const size_t best = order.front();
        json times = json::object(), samples_per_file = json::object();
        for (size_t i = 0; i < count; ++i) {
            times[names[i]] = medians[i];
            samples_per_file[names[i]] = counts[i];
        }
        std::lock_guard<std::mutex> lock(mutex);
        records[key.str()] = {
            {"bucket_m", key.m}, {"measured_m", measured_m},
            {"file", names[best]}, {"median_us", times}, {"trials", counts[best]},
            {"mode", exhaustive ? "max" : "fast"}, {"samples", samples_per_file},
            {"pilot", names[pilot_index]}, {"warmup", warmup},
            {"layers", layers}, {"replays", replays},
            {"l2_bytes", options->l2_bytes}, {"eviction_bytes", cache.bytes-used}
        };
        return best;
    }
};
} // namespace tuning
} // namespace gemlite_ptx
