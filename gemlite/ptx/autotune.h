// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gemlite_ptx.h"
#include <atomic>
#include <memory>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <string_view>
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
            l2_bytes = 192 * 1024 * 1024;
    }

    explicit Options(Mode mode) : policy(mode) {}
};

// Evict between samples, outside CUDA event intervals. Use the device's L2
// size regardless of operand sizes. The driver-only API needs no PyTorch.
struct Eviction {
    CUdeviceptr ptr = 0;
    CUstream stream;
    int bytes = 0;
    glptx_free_fn release;
    Eviction(CUstream stream, const Options& opts) : stream(stream), release(opts.release) {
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
    void clear() const { check(cuMemsetD8Async(ptr, 0, bytes, stream)); }
    ~Eviction() {
        if (release) release(ptr);
        else cuMemFreeAsync(ptr, stream);
    }
};

// Concurrent timing on the same device would distort the samples and
// multiply eviction storage. Different GPUs can warm up independently.
inline std::mutex& device_timing_lock(CUdevice device) {
    static std::mutex mutex;
    static std::map<CUdevice, std::mutex> locks;
    std::lock_guard<std::mutex> lock(mutex);
    return locks[device];
}

struct Tuner {
    const std::shared_ptr<Options> options;
    mutable std::mutex mutex;
    json records = json::object();
    explicit Tuner(std::shared_ptr<Options> options) : options(std::move(options)) {}

    json results() const {
        std::lock_guard<std::mutex> lock(mutex);
        return records;
    }

    // One full operation per replay. This keeps the reduction and packing
    // together while preventing intra-graph reuse of hot inputs.
    template<class Enqueue>
    size_t measure(const std::string& key, const std::vector<std::string>& names,
                   Mode policy, CUstream stream, Enqueue enqueue) {
        const size_t count = names.size();
        if (!count || policy == Mode::Disabled)
            throw std::logic_error("No compatible candidates for PTX autotuning");
        CUstreamCaptureStatus status;
        check(cuStreamIsCapturing(stream, &status));
        if (status != CU_STREAM_CAPTURE_STATUS_NONE)
            throw std::runtime_error("Warm up this PTX shape before CUDA graph capture");
        std::lock_guard<std::mutex> device_lock(device_timing_lock(options->device));
        // Two one-shot loads can be prepared before either has launched.
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto hit = records.find(key);
            if (hit != records.end()) {
                auto winner = std::find(names.begin(), names.end(), hit->at("file"));
                if (winner != names.end()) return size_t(winner - names.begin());
            }
        }
        const unsigned trials = policy == Mode::Max ? 9 : 3;
        const unsigned warmup = policy == Mode::Max ? 5 : 3;
        Stream recorder;
        std::vector<Graph> graphs(count);
        std::vector<Event> start(count*trials), stop(count*trials);
        for (size_t i = 0; i < count; ++i)
            graphs[i].record(recorder.value, [&] { check(enqueue(i, recorder.value)); });
        Eviction cache(stream, *options);
        for (unsigned r = 0; r < warmup; ++r)
            for (auto& g : graphs) {
                cache.clear();
                check(cuGraphLaunch(g.exec, stream));
            }
        for (unsigned round = 0; round < trials; ++round) {
            for (size_t j = 0; j < count; ++j) {
                const auto i = (j + round) % count;
                const auto pos = round * count + i;
                cache.clear();
                check(cuEventRecord(start[pos].value, stream));
                check(cuGraphLaunch(graphs[i].exec, stream));
                check(cuEventRecord(stop[pos].value, stream));
            }
        }
        check(cuStreamSynchronize(stream));
        json times = json::object();
        size_t best = 0;
        float best_us = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < count; ++i) {
            std::vector<float> samples(trials);
            for (unsigned r = 0; r < trials; ++r) {
                auto pos = r * count + i;
                check(cuEventElapsedTime(&samples[r], start[pos].value, stop[pos].value));
            }
            std::sort(samples.begin(), samples.end());
            const float us = samples[trials/2] * 1000.f;
            times[names[i]] = us;
            if (us < best_us) { best_us = us; best = i; }
        }
        std::lock_guard<std::mutex> lock(mutex);
        records[key] = {{"file", names[best]}, {"median_us", times}, {"trials", trials},
                        {"warmup", warmup}, {"layers", 1}, {"l2_bytes", cache.bytes}};
        return best;
    }
};
} // namespace tuning
} // namespace gemlite_ptx
