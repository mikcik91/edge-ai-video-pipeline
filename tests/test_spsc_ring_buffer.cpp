#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

#include "pipeline/spsc_ring_buffer.hpp"

namespace {

using pipeline::OverflowPolicy;
using pipeline::SPSCRingBuffer;

TEST(SpscRingBuffer, FifoOrder) {
    SPSCRingBuffer<int, 8> ring(OverflowPolicy::Block);

    for (int i = 0; i < 8; ++i) {
        EXPECT_TRUE(ring.push(i));
    }
    EXPECT_EQ(ring.size(), 8u);

    for (int i = 0; i < 8; ++i) {
        int out = -1;
        EXPECT_TRUE(ring.pop(out));
        EXPECT_EQ(out, i);
    }
    EXPECT_TRUE(ring.empty());
    int dummy = 0;
    EXPECT_FALSE(ring.pop(dummy));
}

TEST(SpscRingBuffer, WrapAround) {
    constexpr int kCapacity = 4;
    SPSCRingBuffer<int, kCapacity> ring(OverflowPolicy::Block);

    for (int base = 0; base < 10000; base += kCapacity) {
        for (int i = 0; i < kCapacity; ++i) {
            ASSERT_TRUE(ring.push(base + i));
        }
        for (int i = 0; i < kCapacity; ++i) {
            int out = -1;
            ASSERT_TRUE(ring.pop(out));
            ASSERT_EQ(out, base + i);
        }
    }
    EXPECT_TRUE(ring.empty());
}

TEST(SpscRingBuffer, MoveOnlyElementType) {
    SPSCRingBuffer<std::unique_ptr<int>, 4> ring(OverflowPolicy::Block);

    for (int i = 0; i < 4; ++i) {
        EXPECT_TRUE(ring.push(std::make_unique<int>(i)));
    }
    for (int i = 0; i < 4; ++i) {
        std::unique_ptr<int> out;
        EXPECT_TRUE(ring.pop(out));
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(*out, i);
    }
}

TEST(SpscRingBuffer, DropNewestWithoutConsumer) {
    constexpr std::size_t kCapacity = 16;
    SPSCRingBuffer<std::uint64_t, kCapacity> ring(OverflowPolicy::DropNewest);

    for (std::uint64_t i = 0; i < kCapacity + 5; ++i) {
        if (i < kCapacity) {
            EXPECT_TRUE(ring.push(i));
        } else {
            EXPECT_FALSE(ring.push(i));  // incoming frames dropped
        }
    }
    EXPECT_EQ(ring.dropped_count(), 5u);
    EXPECT_EQ(ring.size(), kCapacity);

    for (std::uint64_t i = 0; i < kCapacity; ++i) {
        std::uint64_t out = 0;
        EXPECT_TRUE(ring.pop(out));
        EXPECT_EQ(out, i);
    }
    EXPECT_TRUE(ring.empty());
}

TEST(SpscRingBuffer, StressBlockPreservesFifo) {
    constexpr std::uint64_t kItems = 200000;
    SPSCRingBuffer<std::uint64_t, 1024> ring(OverflowPolicy::Block);

    std::thread producer([&ring] {
        for (std::uint64_t i = 0; i < kItems; ++i) {
            ring.push(i);
        }
    });

    std::atomic<bool> order_ok{true};
    std::thread consumer([&ring, &order_ok] {
        std::uint64_t expected = 0;
        std::uint64_t out = 0;
        while (expected < kItems) {
            if (ring.pop(out)) {
                if (out != expected) {
                    order_ok.store(false);
                    return;
                }
                ++expected;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();
    EXPECT_TRUE(order_ok.load());
    EXPECT_EQ(ring.dropped_count(), 0u);
    EXPECT_TRUE(ring.empty());
}

TEST(SpscRingBuffer, StressDropNewestAccountsEveryItem) {
    constexpr std::uint64_t kItems = 100000;
    SPSCRingBuffer<std::uint64_t, 256> ring(OverflowPolicy::DropNewest);

    std::thread producer([&ring] {
        for (std::uint64_t i = 0; i < kItems; ++i) {
            ring.push(i);  // drops are counted inside the ring
        }
    });

    std::atomic<bool> producer_done{false};
    std::atomic<std::uint64_t> popped{0};
    std::atomic<bool> order_ok{true};
    std::thread consumer([&ring, &popped, &order_ok, &producer_done] {
        std::uint64_t last = 0;
        bool first = true;
        std::uint64_t out = 0;
        for (;;) {
            if (ring.pop(out)) {
                if (!first && out <= last) {
                    order_ok.store(false);
                }
                last = out;
                first = false;
                popped.fetch_add(1);
            } else if (producer_done.load() && ring.empty()) {
                return;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    producer_done.store(true);
    consumer.join();

    EXPECT_TRUE(order_ok.load());
    EXPECT_EQ(popped.load() + ring.dropped_count(), kItems);
}

}  // namespace
