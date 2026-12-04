#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <thread>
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
        ASSERT_TRUE(h.has_value());
        auto* mem = static_cast<const unsigned char*>(pool.slot_memory(*h));
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(mem) % 64, 0u);
        handles.push_back(*h);
    }
    for (const auto& h : handles) {
        pool.release(h);
    }
}

TEST(FramePool, AcquireExhaustionAndReuse) {
    FramePool pool(128, 3);
    ASSERT_TRUE(pool.init());

    auto a = pool.acquire();
    auto b = pool.acquire();
    auto c = pool.acquire();
    ASSERT_TRUE(a.has_value());
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(c.has_value());
    EXPECT_FALSE(pool.acquire().has_value());
    EXPECT_EQ(pool.in_use(), 3u);

    std::memset(pool.slot_memory(*a), 0xAA, pool.slot_size());
    std::memset(pool.slot_memory(*b), 0xBB, pool.slot_size());
    std::memset(pool.slot_memory(*c), 0xCC, pool.slot_size());
    pool.release(*b);
    EXPECT_EQ(pool.in_use(), 2u);

    auto d = pool.acquire();
    ASSERT_TRUE(d.has_value());
    auto* mem = static_cast<unsigned char*>(pool.slot_memory(*d));
    mem[0] = 0x11;
    EXPECT_FALSE(pool.acquire().has_value());
}

TEST(FramePool, DoubleReleaseIsIgnored) {
    FramePool pool(64, 1);
    ASSERT_TRUE(pool.init());

    auto a = pool.acquire();
    ASSERT_TRUE(a.has_value());
    pool.release(*a);
    pool.release(*a);

    EXPECT_EQ(pool.available(), 1u);
    auto x = pool.acquire();
    auto y = pool.acquire();
    EXPECT_TRUE(x.has_value());
    EXPECT_FALSE(y.has_value());
}

TEST(FramePool, StaleHandleIsIgnored) {
    FramePool pool(64, 1);
    ASSERT_TRUE(pool.init());

    auto a = pool.acquire();
    ASSERT_TRUE(a.has_value());
    pool.release(*a);

    auto b = pool.acquire();
    ASSERT_TRUE(b.has_value());
    pool.release(*a);  // stale: same slot, old generation
    EXPECT_FALSE(pool.acquire().has_value());
}

TEST(FramePool, ConcurrentAcquireRelease) {
    constexpr std::size_t kSlots = 16;
    constexpr int kWorkers = 8;
    constexpr int kIters = 20000;

    FramePool pool(256, kSlots);
    ASSERT_TRUE(pool.init());

    std::atomic<int> bad_handle{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
        workers.emplace_back([&, w] {
            auto pattern = static_cast<unsigned char>(0x10 + w);
            for (int i = 0; i < kIters; ++i) {
                auto h = pool.acquire();
                if (!h.has_value()) {
                    std::this_thread::yield();
                    continue;
                }
                if (h->slot >= kSlots) {
                    bad_handle.store(1);
                    continue;
                }
                auto* mem = static_cast<unsigned char*>(pool.slot_memory(*h));
                std::memset(mem, pattern, 16);
                pool.release(*h);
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
    EXPECT_FALSE(pool.acquire().has_value());
    pool.release(FrameHandle{0, 0});
    EXPECT_EQ(pool.slot_memory(FrameHandle{0, 0}), nullptr);
}

}  // namespace
