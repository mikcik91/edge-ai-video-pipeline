#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include "zero_alloc_counter.hpp"

#include "pipeline/frame_pool.hpp"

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
