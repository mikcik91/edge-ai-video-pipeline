#include <gtest/gtest.h>

#include <cstdint>

#include "zero_alloc_counter.hpp"

#include "pipeline/latency_histogram.hpp"

namespace {

using pipeline::LatencyHistogram;

TEST(LatencyHistogram, EmptyHistogram) {
    LatencyHistogram h(1000000);
    EXPECT_EQ(h.count(), 0u);
    EXPECT_EQ(h.percentile(0.5), 0u);
}

TEST(LatencyHistogram, CountsAllSamples) {
    LatencyHistogram h(1000000);
    for (std::uint64_t v = 1; v <= 1000; ++v) {
        h.add(v);
    }
    EXPECT_EQ(h.count(), 1000u);
}

TEST(LatencyHistogram, PercentilesOfUniformDistribution) {
    LatencyHistogram h(1000000);
    for (std::uint64_t v = 1; v <= 1000; ++v) {
        h.add(v);
    }
    // logarithmic buckets ~5% wide: p50 must land near 500 us
    const std::uint64_t p50 = h.percentile(0.5);
    EXPECT_GE(p50, 450u);
    EXPECT_LE(p50, 560u);
    const std::uint64_t p99 = h.percentile(0.99);
    EXPECT_GE(p99, 900u);
    EXPECT_LE(p99, 1000u);
    EXPECT_EQ(h.percentile(1.0), h.percentile(0.999));
}

TEST(LatencyHistogram, SingleValueIsExactBucket) {
    LatencyHistogram h(1000000);
    h.add(100);
    EXPECT_EQ(h.percentile(0.5), h.percentile(0.99));
    EXPECT_GE(h.percentile(0.5), 100u);
    EXPECT_LE(h.percentile(0.5), 110u);
}

TEST(LatencyHistogram, ValuesAboveMaxAreClamped) {
    LatencyHistogram h(1000);
    h.add(5000);
    EXPECT_EQ(h.count(), 1u);
    EXPECT_EQ(h.percentile(0.5), 1000u);
}

TEST(LatencyHistogram, ResetClearsCounts) {
    LatencyHistogram h(1000000);
    h.add(100);
    h.add(200);
    h.reset();
    EXPECT_EQ(h.count(), 0u);
    EXPECT_EQ(h.percentile(0.5), 0u);
}

TEST(LatencyHistogram, AddDoesNotAllocate) {
    LatencyHistogram h(10000000);
    t_alloc_count = 0;  // warmup
    h.add(123);
    t_alloc_count = 0;
    for (int i = 0; i < 10000; ++i) {
        h.add(100 + i);
    }
    EXPECT_EQ(t_alloc_count, 0u);
}

}  // namespace
