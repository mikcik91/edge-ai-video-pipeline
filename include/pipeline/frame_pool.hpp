#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace pipeline {

/// Descriptor for a pool slot; the payload stays in place (zero-copy).
struct FrameHandle {
    std::uint32_t slot = 0;
    std::uint32_t generation = 0;
};

/// Pre-allocated pool of cache-line-aligned frame slots. All memory is
/// allocated once in init(), so steady-state use does zero heap
/// allocations. Free slots live on a lock-free Treiber stack whose head is
/// version-tagged (index | version << 32); pop keeps the version, push
/// increments it, which keeps the version monotonic and makes ABA
/// impossible. release() checks the handle generation, so stale handles
/// and double releases are no-ops.
class FramePool {
public:
    /// slot_size: payload bytes per slot. alignment: at least one cache line.
    FramePool(std::size_t slot_size, std::size_t num_slots,
              std::size_t alignment = 64);
    ~FramePool();

    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;

    /// Allocates slot memory and fills the free stack. Idempotent.
    bool init() noexcept;

    /// Takes a free slot, std::nullopt when the pool is exhausted.
    std::optional<FrameHandle> acquire() noexcept;

    /// Returns a slot to the pool. Stale/double releases are ignored.
    void release(const FrameHandle& handle) noexcept;

    /// Payload pointer, valid until release().
    void* slot_memory(const FrameHandle& handle) noexcept;
    const void* slot_memory(const FrameHandle& handle) const noexcept;

    std::size_t slot_size() const noexcept { return slot_size_; }
    std::size_t num_slots() const noexcept { return num_slots_; }
    std::size_t alignment() const noexcept { return alignment_; }
    std::size_t in_use() const noexcept {
        return in_use_.load(std::memory_order_relaxed);
    }
    std::size_t available() const noexcept { return num_slots_ - in_use(); }

private:
    static constexpr std::uint32_t kFree = 0xFFFFFFFFu;  // empty-stack sentinel

    static std::uint32_t head_index(std::uint64_t head) noexcept {
        return static_cast<std::uint32_t>(head);
    }
    static std::uint32_t head_version(std::uint64_t head) noexcept {
        return static_cast<std::uint32_t>(head >> 32);
    }
    static std::uint64_t make_head(std::uint32_t index,
                                   std::uint32_t version) noexcept {
        return (static_cast<std::uint64_t>(version) << 32) | index;
    }
    static bool is_empty(std::uint64_t head) noexcept {
        return head_index(head) == kFree;
    }

    std::size_t slot_size_;
    std::size_t num_slots_;
    std::size_t alignment_;

    std::uint8_t* storage_ = nullptr;
    std::size_t stride_ = 0;  // slot_size rounded up to alignment
    std::unique_ptr<std::atomic<std::uint32_t>[]> next_;
    std::unique_ptr<std::atomic<std::uint32_t>[]> generation_;
    alignas(64) std::atomic<std::uint64_t> free_head_{0};
    std::atomic<std::size_t> in_use_{0};
    bool initialized_ = false;
};

}  // namespace pipeline
