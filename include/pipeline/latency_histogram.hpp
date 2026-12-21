#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pipeline {

/// Fixed-bucket latency histogram in microseconds. Bucket edges are
/// logarithmic (x1.05) from 1 us up to max_value_us, so percentiles stay
/// meaningful across several orders of magnitude. add() performs no
/// allocation; edges and counts are allocated once at construction.
class LatencyHistogram {
public:
    explicit LatencyHistogram(std::uint64_t max_value_us = 10000000);

    void add(std::uint64_t value_us) noexcept;

    std::uint64_t count() const noexcept { return total_count_; }

    /// p in [0, 1] (0.5 = p50, 0.999 = p99.9). Returns the upper edge of
    /// the bucket containing the percentile, 0 when empty.
    std::uint64_t percentile(double p) const noexcept;

    void reset() noexcept;

private:
    std::vector<std::uint64_t> edges_;
    std::vector<std::uint32_t> counts_;
    std::uint64_t total_count_ = 0;
};

}  // namespace pipeline
