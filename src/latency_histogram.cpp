#include "pipeline/latency_histogram.hpp"

#include <algorithm>
#include <cmath>

namespace pipeline {

LatencyHistogram::LatencyHistogram(std::uint64_t max_value_us) {
    std::uint64_t edge = 1;
    while (edge < max_value_us) {
        edges_.push_back(edge);
        const std::uint64_t next = edge + edge / 20 + 1;  // ~x1.05
        edge = next > edge ? next : edge + 1;
    }
    edges_.push_back(max_value_us);
    counts_.assign(edges_.size(), 0);
}

void LatencyHistogram::add(std::uint64_t value_us) noexcept {
    const auto it = std::lower_bound(edges_.begin(), edges_.end(), value_us);
    std::size_t idx = static_cast<std::size_t>(it - edges_.begin());
    if (idx >= counts_.size()) {
        idx = counts_.size() - 1;  // clamp samples above the maximum
    }
    ++counts_[idx];
    ++total_count_;
}

std::uint64_t LatencyHistogram::percentile(double p) const noexcept {
    if (total_count_ == 0) {
        return 0;
    }
    p = std::min(1.0, std::max(0.0, p));
    // nearest-rank: p=1 selects the largest nonempty bucket
    const std::uint64_t target = std::max<std::uint64_t>(
        1, static_cast<std::uint64_t>(std::ceil(p * total_count_)));
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < counts_.size(); ++i) {
        cumulative += counts_[i];
        if (cumulative >= target) {
            return edges_[i];
        }
    }
    return edges_.back();
}

void LatencyHistogram::reset() noexcept {
    std::fill(counts_.begin(), counts_.end(), 0);
    total_count_ = 0;
}

}  // namespace pipeline
