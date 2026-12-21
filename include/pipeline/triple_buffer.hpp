#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace pipeline {

/// Wait-free-ish triple buffer for one producer and one consumer thread
/// with latest-frame semantics: when the consumer is slower, unread frames
/// are overwritten and counted in dropped_count().
///
/// All state lives in one packed atomic word; producer and consumer
/// coordinate with a single CAS each and never touch each other's slot:
///   bits 0-1   latest    slot with the newest published frame
///   bits 2-3   producer  slot the producer is currently filling
///   bits 4-5   consumer  slot the consumer is currently reading
///   bits 6-8   dirty     per-slot flag: published but not yet read
///
/// Producer fills its private slot, then CAS-swaps it into `latest` and
/// takes the one remaining free slot. Consumer CAS-claims `latest` into
/// its own field, then reads it at leisure. Invariants: producer field is
/// only changed by the producer, consumer field only by the consumer, and
/// producer slot != consumer slot always.
///
/// Slot objects are constructed once and never destroyed: publish and
/// consume move-assign over them, so T's move assignment must fully
/// release the resources of the moved-from object (FrameHandle does).
template <typename T>
class TripleBuffer {
    static_assert(std::is_nothrow_move_assignable_v<T>,
                  "T must be nothrow move assignable");
    static_assert(std::is_default_constructible_v<T>,
                  "T must be default constructible");

    struct Packed {
        std::uint32_t latest;
        std::uint32_t producer;
        std::uint32_t consumer;
        std::uint32_t dirty;  ///< one bit per slot
    };

    static std::uint32_t pack(Packed p) noexcept {
        return p.latest | (p.producer << 2) | (p.consumer << 4) | (p.dirty << 6);
    }
    static Packed unpack(std::uint32_t w) noexcept {
        return {w & 0x3u, (w >> 2) & 0x3u, (w >> 4) & 0x3u, (w >> 6) & 0x7u};
    }
    static std::uint32_t dirty_bit(std::uint32_t slot) noexcept {
        return 1u << slot;
    }
    /// The one slot from {0,1,2} that is neither `a` nor `b` (a != b).
    static std::uint32_t third_slot(std::uint32_t a, std::uint32_t b) noexcept {
        return 3u - a - b;
    }

public:
    TripleBuffer() noexcept
        : shared_(pack({0, 1, 2, 0})) {}

    TripleBuffer(const TripleBuffer&) = delete;
    TripleBuffer& operator=(const TripleBuffer&) = delete;

    /// Producer only. Publishes a frame; never blocks. Returns true if an
    /// unread frame was overwritten (also counted in dropped_count()).
    bool publish(const T& value) { return publish_impl(value); }
    bool publish(T&& value) { return publish_impl(std::move(value)); }

    /// Consumer only. Moves the newest published frame into `out`.
    /// Returns false when no new frame is available; never blocks.
    bool consume(T& out) {
        for (;;) {
            std::uint32_t w = shared_.load(std::memory_order_acquire);
            Packed p = unpack(w);
            if ((p.dirty & dirty_bit(p.latest)) == 0) {
                return false;
            }

            Packed next;
            next.latest = p.latest;
            next.producer = p.producer;
            next.consumer = p.latest;
            next.dirty = p.dirty & ~dirty_bit(p.latest);
            if (shared_.compare_exchange_weak(w, pack(next),
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                out = std::move(slots_[p.latest]);
                return true;
            }
        }
    }

    std::uint64_t dropped_count() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

    /// Releases all stored items (move-assigns empty T into every slot)
    /// and resets the packed state. For shutdown draining only: no
    /// producer/consumer may be active concurrently.
    void release_all() noexcept {
        for (auto& s : slots_) {
            s = T{};
        }
        shared_.store(pack({0, 1, 2, 0}), std::memory_order_relaxed);
    }

private:
    template <typename U>
    bool publish_impl(U&& value) {
        // The producer slot never changes across CAS retries (the consumer
        // does not touch it), so the slot is written exactly once.
        bool written = false;
        for (;;) {
            std::uint32_t w = shared_.load(std::memory_order_acquire);
            Packed p = unpack(w);
            const bool dropped = (p.dirty & dirty_bit(p.latest)) != 0;

            if (!written) {
                slots_[p.producer] = std::forward<U>(value);
                written = true;
            }

            Packed next;
            next.latest = p.producer;
            next.producer = third_slot(p.producer, p.consumer);
            next.consumer = p.consumer;
            next.dirty = p.dirty | dirty_bit(p.producer);
            if (shared_.compare_exchange_weak(w, pack(next),
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                if (dropped) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                }
                return dropped;
            }
        }
    }

    alignas(64) T slots_[3];
    alignas(64) std::atomic<std::uint32_t> shared_;
    alignas(64) std::atomic<std::uint64_t> dropped_{0};
};

}  // namespace pipeline
