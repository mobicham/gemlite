// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// Dense integer handles for Torch's boxed dispatcher. A slot is stable even
// when the directory grows. The high word is its generation, the low word
// counts in-flight calls. Clearing the generation rejects new readers. Only
// the last existing reader (or the owner if idle) recycles a closed slot.
namespace gemlite_ptx {
template <class T> class Handles {
    static constexpr uint32_t chunk_size = 256;
    static constexpr uint32_t max_chunks = 65536;
    // One-based free-list links keep the entire empty directory zero-initialized.
    static constexpr uint32_t empty = 0;
    static constexpr uint64_t readers = UINT32_MAX;
    struct Slot {
        std::atomic<uint64_t> state{0};
        std::shared_ptr<T> value;
        uint32_t generation = 0;
        uint32_t next = empty;
    };
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    static_assert(std::atomic<Slot*>::is_always_lock_free);

    std::array<std::atomic<Slot*>, max_chunks> chunks{};
    std::mutex writer;
    std::vector<std::unique_ptr<Slot[]>> storage;
    uint32_t free_head = empty;

    void recycle(uint32_t index, Slot& slot) noexcept {
        // The object can own CUDA modules or tensors. Destroy it outside the
        // writer lock and never allow an old token to alias a new object.
        auto old = std::move(slot.value);
        if (slot.generation == INT32_MAX) return;
        std::lock_guard<std::mutex> guard(writer);
        slot.next = free_head;
        free_head = index + 1;
    }

public:
    class Lease {
        friend class Handles;
        Handles& owner;
        Slot& slot;
        uint32_t index;
        Lease(Handles& owner, Slot& slot, uint32_t index)
            : owner(owner), slot(slot), index(index) {}
    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            if (slot.state.fetch_sub(1, std::memory_order_acq_rel) == 1)
                owner.recycle(index, slot);
        }
        T* operator->() const { return slot.value.get(); }
        // Used only when constructing another long-lived binding.
        std::shared_ptr<T> share() const { return slot.value; }
    };

    int64_t add(std::shared_ptr<T> value) {
        std::lock_guard<std::mutex> guard(writer);
        if (free_head == empty) {
            const auto chunk = storage.size();
            if (chunk == max_chunks) throw std::runtime_error("Too many live PTX bindings");
            storage.push_back(std::make_unique<Slot[]>(chunk_size));
            auto* slots = storage.back().get();
            free_head = chunk * chunk_size + 1;
            for (uint32_t i = 0; i + 1 < chunk_size; ++i)
                slots[i].next = free_head + i + 1;
            chunks[chunk].store(slots, std::memory_order_release);
        }
        const auto index = free_head - 1;
        auto& s = storage[index / chunk_size][index % chunk_size];
        free_head = s.next;
        s.value = std::move(value);
        auto tag = uint64_t(++s.generation) << 32;
        s.state.store(tag, std::memory_order_release);
        return static_cast<int64_t>(tag | index);
    }

    Lease get(int64_t token) {
        auto index = static_cast<uint32_t>(token);
        auto tag = static_cast<uint64_t>(token) & ~readers;
        if (tag && index / chunk_size < max_chunks) {
            auto* chunk = chunks[index / chunk_size].load(std::memory_order_acquire);
            if (chunk) {
                auto& s = chunk[index % chunk_size];
                auto state = s.state.load(std::memory_order_relaxed);
                while ((state & ~readers) == tag && (state & readers) != readers) {
                    if (s.state.compare_exchange_weak(state, state + 1, std::memory_order_acquire,
                                                       std::memory_order_relaxed))
                        return Lease(*this, s, index);
                }
            }
        }
        throw std::runtime_error("Expired PTX binding");
    }

    // Called exactly once by the owning Torch custom class.
    void close(int64_t token) noexcept {
        auto index = static_cast<uint32_t>(token);
        auto& s = chunks[index / chunk_size].load(std::memory_order_acquire)[index % chunk_size];
        if (!(s.state.fetch_and(readers, std::memory_order_acq_rel) & readers))
            recycle(index, s);
    }
};
} // namespace gemlite_ptx
