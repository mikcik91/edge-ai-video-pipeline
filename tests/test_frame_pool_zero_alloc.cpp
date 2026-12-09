#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <new>

#include "pipeline/frame_pool.hpp"

// Counts heap allocations per thread. Overriding global operator new
// affects the whole test binary, so only allocation deltas between two
// points in this file are asserted.
thread_local std::uint64_t t_alloc_count = 0;

void* operator new(std::size_t size) {
    ++t_alloc_count;
    if (void* p = std::malloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    ++t_alloc_count;
    if (void* p = std::malloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    return std::malloc(size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    return std::malloc(size);
}

void* operator new(std::size_t size, std::align_val_t al) {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](std::size_t size, std::align_val_t al) {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new(std::size_t size, std::align_val_t al,
                   const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        return nullptr;
    }
    return p;
}

void* operator new[](std::size_t size, std::align_val_t al,
                     const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        return nullptr;
    }
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {

TEST(FramePoolZeroAlloc, SteadyStateAcquireRelease) {
    using pipeline::FramePool;

    constexpr std::size_t kSlots = 8;
    constexpr int kIters = 1000;
    FramePool pool(192, kSlots);
    ASSERT_TRUE(pool.init());

    // Warmup touches all code paths once (gtest, optional, lazily etc.).
    for (int i = 0; i < kIters; ++i) {
        auto h = pool.acquire();
        ASSERT_TRUE(static_cast<bool>(h));
        std::memset(pool.slot_memory(h.slot()), 0x5A, pool.slot_size());
    }

    const auto before = t_alloc_count;
    for (int i = 0; i < kIters; ++i) {
        auto h = pool.acquire();
        ASSERT_TRUE(static_cast<bool>(h));
        auto* mem = static_cast<std::uint8_t*>(pool.slot_memory(h.slot()));
        std::memset(mem, 0xA5, pool.slot_size());
    }
    EXPECT_EQ(t_alloc_count - before, 0u);
}

}  // namespace
