#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

namespace pipeline {

class FramePool;

namespace detail {
constexpr std::size_t next_power_of_two(std::size_t n) noexcept {
    std::size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}
}  // namespace detail

/// Move-only RAII descriptor for a pool slot. The payload stays in place
/// (zero-copy); the handle releases its slot bit back to the pool on
/// destruction. A moved-from handle owns nothing.
class FrameHandle {
public:
    FrameHandle() noexcept = default;
    ~FrameHandle();

    FrameHandle(const FrameHandle&) = delete;
    FrameHandle& operator=(const FrameHandle&) = delete;

    FrameHandle(FrameHandle&& other) noexcept
        : pool_(other.pool_), slot_(other.slot_) {
        other.pool_ = nullptr;
        other.slot_ = 0;
    }

    FrameHandle& operator=(FrameHandle&& other) noexcept {
        if (this != &other) {
            release();
            pool_ = std::exchange(other.pool_, nullptr);
            slot_ = std::exchange(other.slot_, 0);
        }
        return *this;
    }

    /// Slot index inside the owning pool, or 0 when empty.
    std::size_t slot() const noexcept { return slot_; }
    explicit operator bool() const noexcept { return pool_ != nullptr; }

private:
    friend class FramePool;
    FrameHandle(FramePool& pool, std::uint32_t slot) noexcept
        : pool_(&pool), slot_(slot) {}

    void release() noexcept;

    FramePool* pool_ = nullptr;
    std::uint32_t slot_ = 0;
};

/// Pre-allocated pool of cache-line-aligned frame slots. All memory is
/// allocated once in init(); steady-state use performs zero heap
/// allocations. Free slots are tracked in a single 64-bit atomic bitmask:
/// acquire claims a set bit via CAS + std::countr_zero, release is a
/// single fetch_or, safe from any pipeline thread with no ABA hazard.
/// init() must complete before worker threads use the pool, and handles
/// must not outlive the pool.
class FramePool {
public:
    /// slot_size: payload bytes per slot. alignment: at least one cache line.
    /// num_slots: at most 64 (one bitmask bit per slot).
    FramePool(std::size_t slot_size, std::size_t num_slots,
              std::size_t alignment = 64);
    ~FramePool();

    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;

    /// Allocates slot memory and sets the free bitmask. Idempotent.
    bool init() noexcept;

    /// Takes a free slot, empty handle when the pool is exhausted.
    FrameHandle acquire() noexcept;

    std::size_t slot_size() const noexcept { return slot_size_; }
    std::size_t num_slots() const noexcept { return num_slots_; }
    std::size_t alignment() const noexcept { return alignment_; }
    std::size_t in_use() const noexcept {
        if (!initialized_.load(std::memory_order_acquire)) {
            return 0;
        }
        return num_slots_ - static_cast<std::size_t>(
                                std::popcount(free_mask_.load(std::memory_order_acquire)));
    }
    std::size_t available() const noexcept {
        if (!initialized_.load(std::memory_order_acquire)) {
            return 0;
        }
        return static_cast<std::size_t>(
            std::popcount(free_mask_.load(std::memory_order_acquire)));
    }

    /// Payload pointer for a slot owned via a handle, valid until release.
    void* slot_memory(std::size_t slot) noexcept {
        return valid_slot(slot) ? storage_ + slot * stride_ : nullptr;
    }
    const void* slot_memory(std::size_t slot) const noexcept {
        return valid_slot(slot) ? storage_ + slot * stride_ : nullptr;
    }

private:
    friend class FrameHandle;
    static constexpr std::size_t kMaxSlots = 64;

    bool valid_slot(std::size_t slot) const noexcept {
        return initialized_.load(std::memory_order_acquire) && slot < num_slots_;
    }
    void free_slot(std::uint32_t slot) noexcept {
        free_mask_.fetch_or(std::uint64_t{1} << slot, std::memory_order_release);
    }

    std::size_t slot_size_;
    std::size_t num_slots_;
    std::size_t alignment_;

    std::uint8_t* storage_ = nullptr;
    std::size_t stride_ = 0;  // slot_size rounded up to alignment
    alignas(64) std::atomic<std::uint64_t> free_mask_{0};
    std::atomic<bool> initialized_{false};
};

}  // namespace pipeline
