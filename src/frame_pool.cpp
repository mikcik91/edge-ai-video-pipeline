#include "pipeline/frame_pool.hpp"

#include <utility>

namespace pipeline {

FrameHandle::~FrameHandle() {
    release();
}

void FrameHandle::release() noexcept {
    if (pool_ != nullptr) {
        pool_->free_slot(slot_);
        pool_ = nullptr;
        slot_ = 0;
    }
}

FramePool::FramePool(std::size_t slot_size, std::size_t num_slots,
                     std::size_t alignment)
    : slot_size_(slot_size),
      num_slots_(num_slots),
      // aligned operator new requires a power-of-two alignment.
      alignment_(detail::next_power_of_two(
          alignment < 64 ? 64 : alignment)) {}

FramePool::~FramePool() {
    if (storage_ != nullptr) {
        ::operator delete(storage_, std::align_val_t{alignment_});
    }
}

bool FramePool::init() noexcept {
    if (initialized_.load(std::memory_order_acquire)) {
        return true;
    }
    if (slot_size_ == 0 || num_slots_ == 0 || num_slots_ > kMaxSlots) {
        return false;
    }

    stride_ = (slot_size_ + alignment_ - 1) / alignment_ * alignment_;
    const std::size_t total = stride_ * num_slots_;
    if (stride_ < slot_size_ || total / num_slots_ != stride_) {
        return false;  // size overflow
    }
    void* raw = ::operator new(total, std::align_val_t{alignment_},
                               std::nothrow);
    if (raw == nullptr) {
        return false;
    }
    storage_ = static_cast<std::uint8_t*>(raw);

    const std::uint64_t all_free =
        num_slots_ == kMaxSlots ? ~std::uint64_t{0}
                                : (std::uint64_t{1} << num_slots_) - 1;
    free_mask_.store(all_free, std::memory_order_relaxed);
    initialized_.store(true, std::memory_order_release);
    return true;
}

FrameHandle FramePool::acquire() noexcept {
    if (!initialized_.load(std::memory_order_acquire)) {
        return {};
    }
    std::uint64_t mask = free_mask_.load(std::memory_order_acquire);
    for (;;) {
        if (mask == 0) {
            return {};  // exhausted
        }
        const auto slot = static_cast<std::uint32_t>(
            std::countr_zero(mask));
        const std::uint64_t claimed = mask & ~(std::uint64_t{1} << slot);
        if (free_mask_.compare_exchange_weak(mask, claimed,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
            return FrameHandle{*this, slot};
        }
    }
}

}  // namespace pipeline
