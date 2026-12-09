#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#include "pipeline/frame_pool.hpp"

namespace {

using pipeline::FrameHandle;
using pipeline::FramePool;

TEST(FramePool, InitIsIdempotent) {
    FramePool pool(192, 8);
    ASSERT_TRUE(pool.init());
    EXPECT_EQ(pool.num_slots(), 8u);
    EXPECT_EQ(pool.slot_size(), 192u);
    EXPECT_EQ(pool.available(), 8u);
    EXPECT_TRUE(pool.init());
    EXPECT_EQ(pool.available(), 8u);
}

TEST(FramePool, SlotsAreCacheLineAligned) {
    FramePool pool(64, 4);
    ASSERT_TRUE(pool.init());

    std::vector<FrameHandle> handles;
    for (std::size_t i = 0; i < pool.num_slots(); ++i) {
        auto h = pool.acquire();
        ASSERT_TRUE(static_cast<bool>(h));
        auto* mem = static_cast<const unsigned char*>(pool.slot_memory(h.slot()));
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(mem) % 64, 0u);
        handles.push_back(std::move(h));
    }
}

TEST(FramePool, ExhaustionAndRaiiRelease) {
    FramePool pool(128, 3);
    ASSERT_TRUE(pool.init());

    auto a = pool.acquire();
    auto b = pool.acquire();
    ASSERT_TRUE(static_cast<bool>(a));
    ASSERT_TRUE(static_cast<bool>(b));
    EXPECT_EQ(pool.in_use(), 2u);

    {
        auto c = pool.acquire();
        ASSERT_TRUE(static_cast<bool>(c));
        EXPECT_FALSE(static_cast<bool>(pool.acquire()));
        EXPECT_EQ(pool.in_use(), 3u);
    }  // c released here by RAII
    EXPECT_EQ(pool.available(), 1u);

    std::memset(pool.slot_memory(a.slot()), 0xAA, pool.slot_size());
    std::memset(pool.slot_memory(b.slot()), 0xBB, pool.slot_size());
}

TEST(FramePool, MoveSemanticsReleaseOnce) {
    FramePool pool(64, 1);
    ASSERT_TRUE(pool.init());

    auto a = pool.acquire();
    ASSERT_TRUE(static_cast<bool>(a));
    const auto slot = a.slot();

    auto b = std::move(a);
    EXPECT_FALSE(static_cast<bool>(a));
    EXPECT_TRUE(static_cast<bool>(b));
    EXPECT_EQ(b.slot(), slot);
    EXPECT_EQ(pool.in_use(), 1u);

    b = std::move(b);  // self-move must stay safe
    EXPECT_TRUE(static_cast<bool>(b));
    EXPECT_EQ(b.slot(), slot);
    EXPECT_EQ(pool.available(), 0u);

    b = {};  // move-assign from empty handle releases the slot
    EXPECT_EQ(pool.available(), 1u);
}

TEST(FramePool, ConcurrentAcquireRelease) {
    constexpr std::size_t kSlots = 16;
    constexpr int kWorkers = 8;
    constexpr int kIters = 20000;

    FramePool pool(256, kSlots);
    ASSERT_TRUE(pool.init());

    // Unique tag per acquisition; read back after a yield. If acquire ever
    // handed one slot to two threads, a stale tag would be observed.
    std::atomic<std::uint64_t> tag_source{0};
    std::atomic<int> bad_handle{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&] {
            for (int i = 0; i < kIters; ++i) {
                auto h = pool.acquire();
                if (!h) {
                    std::this_thread::yield();
                    continue;
                }
                if (h.slot() >= kSlots) {
                    bad_handle.store(1);
                    continue;
                }
                auto* mem = static_cast<unsigned char*>(pool.slot_memory(h.slot()));
                const auto tag = tag_source.fetch_add(1, std::memory_order_relaxed) + 1;
                std::memset(mem, 0, pool.slot_size());
                std::memcpy(mem, &tag, sizeof(tag));
                std::this_thread::yield();

                std::uint64_t read_back = 0;
                std::memcpy(&read_back, mem, sizeof(read_back));
                if (read_back != tag) {
                    bad_handle.store(1);
                }
            }
        });
    }
    for (auto& t : workers) {
        t.join();
    }

    EXPECT_FALSE(bad_handle.load());
    EXPECT_EQ(pool.in_use(), 0u);
    EXPECT_EQ(pool.available(), kSlots);
}

TEST(FramePool, UninitializedPoolIsSafe) {
    FramePool pool(64, 4);
    EXPECT_FALSE(static_cast<bool>(pool.acquire()));
    EXPECT_EQ(pool.slot_memory(0), nullptr);
    EXPECT_EQ(pool.in_use(), 0u);
    EXPECT_EQ(pool.available(), 0u);
}

TEST(FramePool, MaxSixtyFourSlots) {
    FramePool pool(64, 64);
    ASSERT_TRUE(pool.init());

    std::vector<FrameHandle> handles;
    handles.reserve(64);
    for (std::size_t i = 0; i < 64; ++i) {
        auto h = pool.acquire();
        ASSERT_TRUE(static_cast<bool>(h));
        handles.push_back(std::move(h));
    }
    EXPECT_EQ(pool.in_use(), 64u);
    EXPECT_FALSE(static_cast<bool>(pool.acquire()));
}

}  // namespace
