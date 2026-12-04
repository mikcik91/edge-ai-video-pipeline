#include "pipeline/frame_pool.hpp"

#include <new>

namespace pipeline {

FramePool::FramePool(std::size_t slot_size, std::size_t num_slots,
                     std::size_t alignment)
    : slot_size_(slot_size),
      num_slots_(num_slots),
      alignment_(alignment < 64 ? 64 : alignment) {}

FramePool::~FramePool() {
    if (storage_ != nullptr) {
        ::operator delete(storage_, std::align_val_t{alignment_});
    }
}

bool FramePool::init() noexcept {
    if (initialized_) {
        return true;
    }
    if (slot_size_ == 0 || num_slots_ == 0) {
        return false;
    }

    stride_ = (slot_size_ + alignment_ - 1) / alignment_ * alignment_;
    void* raw =
        ::operator new(stride_ * num_slots_, std::align_val_t{alignment_}, std::nothrow);
    if (raw == nullptr) {
        return false;
    }
    storage_ = static_cast<std::uint8_t*>(raw);

    next_ = std::make_unique<std::atomic<std::uint32_t>[]>(num_slots_);
    generation_ = std::make_unique<std::atomic<std::uint32_t>[]>(num_slots_);
    if (!next_ || !generation_) {
        ::operator delete(storage_, std::align_val_t{alignment_});
        storage_ = nullptr;
        next_.reset();
        generation_.reset();
        return false;
    }

    // Free stack 0 -> 1 -> ... so the first acquire() hands out slot 0.
    for (std::size_t i = 0; i < num_slots_; ++i) {
        next_[i].store(i + 1 < num_slots_ ? static_cast<std::uint32_t>(i + 1) : kFree,
                       std::memory_order_relaxed);
        generation_[i].store(0, std::memory_order_relaxed);
    }
    free_head_.store(make_head(0, 0), std::memory_order_relaxed);
    initialized_ = true;
    return true;
}

std::optional<FrameHandle> FramePool::acquire() noexcept {
    if (!initialized_) {
        return std::nullopt;
    }
    std::uint64_t head = free_head_.load(std::memory_order_acquire);
    for (;;) {
        if (is_empty(head)) {
            return std::nullopt;
        }
        const std::uint32_t idx = head_index(head);
        const std::uint64_t next = make_head(next_[idx].load(std::memory_order_acquire),
                                             head_version(head));
        if (free_head_.compare_exchange_weak(head, next,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
            in_use_.fetch_add(1, std::memory_order_relaxed);
            return FrameHandle{idx, generation_[idx].load(std::memory_order_acquire)};
        }
    }
}

void FramePool::release(const FrameHandle& handle) noexcept {
    if (!initialized_ || handle.slot >= num_slots_) {
        return;
    }
    const auto idx = static_cast<std::uint32_t>(handle.slot);

    // Reject stale handles and double releases by bumping the generation.
    std::uint32_t gen = handle.generation;
    if (!generation_[idx].compare_exchange_strong(gen, gen + 1,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
        return;
    }

    std::uint64_t head = free_head_.load(std::memory_order_acquire);
    for (;;) {
        next_[idx].store(head_index(head), std::memory_order_release);
        if (free_head_.compare_exchange_weak(head, make_head(idx, head_version(head) + 1),
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
            break;
        }
    }
    in_use_.fetch_sub(1, std::memory_order_relaxed);
}

void* FramePool::slot_memory(const FrameHandle& handle) noexcept {
    if (!initialized_ || handle.slot >= num_slots_) {
        return nullptr;
    }
    return storage_ + handle.slot * stride_;
}

const void* FramePool::slot_memory(const FrameHandle& handle) const noexcept {
    if (!initialized_ || handle.slot >= num_slots_) {
        return nullptr;
    }
    return storage_ + handle.slot * stride_;
}

}  // namespace pipeline
