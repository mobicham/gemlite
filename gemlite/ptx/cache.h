// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared by dense and activation dispatch. Only a miss takes the writer
// lock. A resize publishes a new table and keeps the old readers safe.
template<class Key, class Value>
class ShapeCache {
    struct Slot {
        Key key;
        uint32_t mask;
        std::atomic<Value*> value{nullptr};
    };
    std::unique_ptr<Slot[]> slots;
    std::vector<std::unique_ptr<Slot[]>> retired;
    std::atomic<Slot*> published{nullptr};
    size_t count = 0;

    static void insert(Slot* table, const Key& key, Value* value) {
        const auto mask = table[0].mask;
        auto i = key.hash() & mask;
        while (table[i].value.load(std::memory_order_relaxed)) i = (i+1) & mask;
        table[i].key = key;
        table[i].value.store(value, std::memory_order_release);
    }
public:
    Value* find(const Key& key) const {
        const auto* table = published.load(std::memory_order_acquire);
        if (!table) return nullptr;
        const auto mask = table[0].mask;
        for (auto i = key.hash() & mask; ; i = (i+1) & mask) {
            auto* value = table[i].value.load(std::memory_order_acquire);
            if (!value || table[i].key == key) return value;
        }
    }
    void add(const Key& key, Value* value) {
        if (!slots || 2 * count >= slots[0].mask) {
            const size_t size = slots ? 2 * (size_t(slots[0].mask) + 1) : 32;
            require(size-1 <= UINT32_MAX, "Too many PTX plans");
            auto next = std::make_unique<Slot[]>(size);
            next[0].mask = uint32_t(size-1);
            if (slots) {
                for (size_t i = 0; i < size / 2; ++i)
                    if (auto* v = slots[i].value.load(std::memory_order_relaxed))
                        insert(next.get(), slots[i].key, v);
                retired.emplace_back(std::move(slots));
            }
            slots = std::move(next);
            published.store(slots.get(), std::memory_order_release);
        }
        insert(slots.get(), key, value);
        ++count;
    }
};

// A policy change affects future resolutions only. Existing clients own
// stable handles. Fast may reuse an already measured max result.
template<class Key, class Value>
struct Selections {
    ShapeCache<Key,Value> offline, fast, full;
    Value* find(const Key& key, tune::Mode mode) const {
        if (mode == tune::Mode::Disabled) return offline.find(key);
        auto* best = full.find(key);
        if (mode == tune::Mode::Max || (best && best->resolved())) return best;
        return fast.find(key);
    }
    void add(const Key& key, tune::Mode mode, Value* value) {
        if (mode == tune::Mode::Disabled) offline.add(key, value);
        else if (mode == tune::Mode::Fast) fast.add(key, value);
        else full.add(key, value);
    }
};
