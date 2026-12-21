#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "pipeline/triple_buffer.hpp"

namespace {

using pipeline::TripleBuffer;

TEST(TripleBuffer, DeliversLatestFrame) {
    TripleBuffer<std::uint64_t> buf;
    std::uint64_t out = 0;

    EXPECT_FALSE(buf.consume(out));
    for (std::uint64_t i = 1; i <= 5; ++i) {
        buf.publish(i);
    }
    EXPECT_TRUE(buf.consume(out));
    EXPECT_EQ(out, 5u);
    EXPECT_FALSE(buf.consume(out));  // nothing new since
}

TEST(TripleBuffer, CountsOverwrittenUnreadFrames) {
    TripleBuffer<std::uint64_t> buf;

    buf.publish(1);
    buf.publish(2);  // overwrites unread frame 1
    buf.publish(3);  // overwrites unread frame 2
    EXPECT_EQ(buf.dropped_count(), 2u);

    std::uint64_t out = 0;
    EXPECT_TRUE(buf.consume(out));
    EXPECT_EQ(out, 3u);
    EXPECT_EQ(buf.dropped_count(), 2u);  // consume clears the flag only

    buf.publish(4);
    EXPECT_EQ(buf.dropped_count(), 2u);  // frame 3 was consumed, not dropped
}

TEST(TripleBuffer, StressProducerFasterThanConsumer) {
    constexpr std::uint64_t kItems = 100000;
    TripleBuffer<std::uint64_t> buf;

    std::thread producer([&buf] {
        for (std::uint64_t i = 1; i <= kItems; ++i) {
            buf.publish(i);
        }
    });

    std::atomic<std::uint64_t> consumed{0};
    std::atomic<bool> order_ok{true};
    std::atomic<bool> producer_done{false};
    std::thread consumer([&buf, &consumed, &order_ok, &producer_done] {
        std::uint64_t last = 0;
        std::uint64_t out = 0;
        for (;;) {
            if (buf.consume(out)) {
                if (out <= last) {
                    order_ok.store(false);
                }
                last = out;
                consumed.fetch_add(1);
            } else if (producer_done.load()) {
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
    EXPECT_EQ(consumed.load() + buf.dropped_count(), kItems);
}

TEST(TripleBuffer, ReleaseAllClearsStoredFrames) {
    TripleBuffer<std::uint64_t> buf;
    buf.publish(1);
    buf.publish(2);
    buf.release_all();

    std::uint64_t out = 0;
    EXPECT_FALSE(buf.consume(out));
    // buffer is reusable after release_all
    buf.publish(7);
    EXPECT_TRUE(buf.consume(out));
    EXPECT_EQ(out, 7u);
}

}  // namespace
