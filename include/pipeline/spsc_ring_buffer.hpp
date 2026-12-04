#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <thread>
#include <utility>

namespace pipeline {

enum class OverflowPolicy {
    /// Producer waits for a free slot. No frame is ever lost.
    Block,

    /// When full, the oldest unread frame is discarded and counted in
    /// dropped_count(). Producer waits only while the consumer is mid-pop
    /// of that frame, which is bounded by a single pop.
    DropOldest,
};

/// Lock-free bounded ring buffer for one producer and one consumer thread.
///
/// Slot protocol, positions are 64-bit monotonic counters:
///   seq == pos      slot writable for item pos
///   seq == pos + 1  item pos published, ready to pop
///   after pop       seq = pos + Capacity, slot reusable
///
/// The producer owns head_ (write position), the consumer owns tail_
/// (read position). Under DropOldest the producer may also advance tail_
/// by one via CAS to discard the oldest unread frame. T is constructed
/// with placement new and destroyed on pop, so it needs no default
/// constructor.
template <typename T, std::size_t Capacity>
class SPSCRingBuffer {
    static_assert(Capacity >= 2, "ring buffer capacity must be at least 2");

    struct alignas(64) Cell {
        std::atomic<std::uint64_t> seq{0};
        alignas(alignof(T)) unsigned char storage[sizeof(T)];
    };

public:
    explicit SPSCRingBuffer(OverflowPolicy policy = OverflowPolicy::Block) noexcept
        : policy_(policy) {
        for (std::size_t i = 0; i < Capacity; ++i) {
            cells_[i].seq.store(i, std::memory_order_relaxed);
        }
    }

    SPSCRingBuffer(const SPSCRingBuffer&) = delete;
    SPSCRingBuffer& operator=(const SPSCRingBuffer&) = delete;

    /// Producer only. Returns false if the item itself had to be dropped.
    bool push(const T& item) { return push_impl(item); }
    bool push(T&& item) { return push_impl(std::move(item)); }

    /// Consumer only. Returns false when the buffer is empty.
    bool pop(T& out) {
        std::uint64_t pos = tail_.load(std::memory_order_relaxed);
        for (;;) {
            const std::uint64_t head = head_.load(std::memory_order_acquire);
            if (pos >= head) {
                return false;
            }
            if (tail_.compare_exchange_strong(pos, pos + 1,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                break;
            }
        }

        Cell& c = cell(pos);
        T* slot = ptr(c);
        out = std::move(*slot);
        std::destroy_at(slot);
        c.seq.store(pos + Capacity, std::memory_order_release);
        return true;
    }

    std::size_t size() const noexcept {
        return static_cast<std::size_t>(head_.load(std::memory_order_acquire) -
                                        tail_.load(std::memory_order_acquire));
    }

    bool empty() const noexcept { return size() == 0; }

    static constexpr std::size_t capacity() noexcept { return Capacity; }

    /// Frames discarded under DropOldest.
    std::uint64_t dropped_count() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

private:
    template <typename U>
    bool push_impl(U&& item) {
        const std::uint64_t pos = head_.load(std::memory_order_relaxed);
        Cell& c = cell(pos);

        if (c.seq.load(std::memory_order_acquire) != pos && !make_room(pos, c)) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        ::new (static_cast<void*>(ptr(c))) T(std::forward<U>(item));
        c.seq.store(pos + 1, std::memory_order_release);
        head_.store(pos + 1, std::memory_order_release);
        return true;
    }

    /// Frees cell(pos) when it still holds item pos - Capacity.
    /// Returns false only when the incoming item must be dropped instead.
    bool make_room(std::uint64_t pos, Cell& c) {
        const std::uint64_t oldest = pos - Capacity;

        if (policy_ == OverflowPolicy::DropOldest) {
            std::uint64_t t = oldest;
            if (tail_.compare_exchange_strong(t, t + 1,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                std::destroy_at(ptr(c));
                dropped_.fetch_add(1, std::memory_order_relaxed);
                c.seq.store(pos, std::memory_order_release);
                return true;
            }
            // Oldest frame is mid-pop; waiting is bounded by that pop.
        }

        while (c.seq.load(std::memory_order_acquire) != pos) {
            std::this_thread::yield();
        }
        return true;
    }

    Cell& cell(std::uint64_t pos) noexcept {
        if constexpr ((Capacity & (Capacity - 1)) == 0) {
            return cells_[pos & (Capacity - 1)];
        } else {
            return cells_[pos % Capacity];
        }
    }

    static T* ptr(Cell& c) noexcept {
        return std::launder(reinterpret_cast<T*>(&c.storage[0]));
    }

    OverflowPolicy policy_;

    // Each counter on its own cache line to avoid false sharing.
    alignas(64) std::atomic<std::uint64_t> head_{0};   // producer-owned
    alignas(64) std::atomic<std::uint64_t> tail_{0};   // consumer CAS / producer drop
    alignas(64) std::atomic<std::uint64_t> dropped_{0};

    alignas(64) Cell cells_[Capacity];
};

}  // namespace pipeline
