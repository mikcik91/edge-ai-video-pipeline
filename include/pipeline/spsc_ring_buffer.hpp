#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>

namespace pipeline {

namespace detail {
constexpr bool is_power_of_two(std::size_t n) noexcept { return n >= 2 && (n & (n - 1)) == 0; }
}  // namespace detail

enum class OverflowPolicy {
    /// Producer waits for a free slot. No frame is ever lost.
    Block,

    /// When full, the incoming frame is dropped and counted in
    /// dropped_count(). The producer never touches the consumer index.
    DropNewest,
};

/// Lock-free bounded ring buffer for one producer and one consumer thread.
///
/// Slot protocol, positions are 64-bit monotonic counters:
///   seq == pos      slot writable for item pos
///   seq == pos + 1  item pos published, ready to pop
///   after pop       seq = pos + Capacity, slot reusable
///
/// The producer owns head_ (write position), the consumer owns tail_
/// (read position). No CAS and no locks: the producer only stores head_,
/// the consumer only stores tail_. T is constructed with placement new
/// and destroyed on pop, so it needs no default constructor.
template <typename T, std::size_t Capacity>
class SPSCRingBuffer {
    static_assert(detail::is_power_of_two(Capacity),
                  "capacity must be a power of two, at least 2");
    static_assert(std::is_move_assignable_v<T>,
                  "T must be move assignable");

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

    ~SPSCRingBuffer() {
        // Destroy items the consumer never popped (non-drained shutdown).
        const std::uint64_t head = head_.load(std::memory_order_relaxed);
        for (std::uint64_t pos = tail_.load(std::memory_order_relaxed);
             pos < head; ++pos) {
            std::destroy_at(ptr(cell(pos)));
        }
    }

    /// Producer only. Returns false if the item was dropped (DropNewest).
    bool push(const T& item) { return push_impl(item); }
    bool push(T&& item) { return push_impl(std::move(item)); }

    /// Consumer only. Returns false when the buffer is empty.
    bool pop(T& out) {
        const std::uint64_t pos = tail_.load(std::memory_order_relaxed);
        const std::uint64_t head = head_.load(std::memory_order_acquire);
        if (pos >= head) {
            return false;
        }

        Cell& c = cell(pos);
        T* slot = ptr(c);
        out = std::move(*slot);
        std::destroy_at(slot);
        // tail_ first: size() observers never see head - tail > Capacity.
        tail_.store(pos + 1, std::memory_order_release);
        c.seq.store(pos + Capacity, std::memory_order_release);
        return true;
    }

    std::size_t size() const noexcept {
        return static_cast<std::size_t>(head_.load(std::memory_order_acquire) -
                                        tail_.load(std::memory_order_acquire));
    }

    bool empty() const noexcept { return size() == 0; }

    static constexpr std::size_t capacity() noexcept { return Capacity; }

    /// Frames dropped under DropNewest.
    std::uint64_t dropped_count() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

private:
    template <typename U>
    bool push_impl(U&& item) {
        const std::uint64_t pos = head_.load(std::memory_order_relaxed);
        Cell& c = cell(pos);

        if (c.seq.load(std::memory_order_acquire) != pos) {
            // Full: item pos - Capacity has not been popped yet.
            if (policy_ == OverflowPolicy::DropNewest) {
                dropped_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            while (c.seq.load(std::memory_order_acquire) != pos) {
                std::this_thread::yield();
            }
        }

        ::new (static_cast<void*>(ptr(c))) T(std::forward<U>(item));
        c.seq.store(pos + 1, std::memory_order_release);
        head_.store(pos + 1, std::memory_order_release);
        return true;
    }

    Cell& cell(std::uint64_t pos) noexcept {
        return cells_[pos & (Capacity - 1)];
    }

    static T* ptr(Cell& c) noexcept {
        return std::launder(reinterpret_cast<T*>(&c.storage[0]));
    }

    OverflowPolicy policy_;

    // Each counter on its own cache line to avoid false sharing.
    alignas(64) std::atomic<std::uint64_t> head_{0};   // producer-owned
    alignas(64) std::atomic<std::uint64_t> tail_{0};   // consumer-owned
    alignas(64) std::atomic<std::uint64_t> dropped_{0};

    alignas(64) Cell cells_[Capacity];
};

}  // namespace pipeline
