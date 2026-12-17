#include "pipeline/quality_motion_gate.hpp"

#include <cmath>

namespace pipeline {
namespace {

// Integer BT.601 luma: (299*R + 587*G + 114*B + 500) / 1000.
inline std::uint8_t gray_of(const std::uint8_t* bgr) noexcept {
    const std::uint32_t sum = 299u * bgr[2] + 587u * bgr[1] + 114u * bgr[0] + 500u;
    return static_cast<std::uint8_t>(sum / 1000u);
}

// Motion is sampled on a 4-pixel grid: enough to detect scene movement,
// 16x cheaper than a full-frame diff.
constexpr std::size_t kMotionStep = 4;

}  // namespace

QualityMotionGate::QualityMotionGate(std::uint8_t* gray,
                                     std::uint8_t* prev_gray,
                                     std::size_t width, std::size_t height,
                                     std::size_t bgr_stride,
                                     int static_skip_frames,
                                     float static_threshold) noexcept
    : gray_(gray),
      prev_gray_(prev_gray),
      width_(width),
      height_(height),
      bgr_stride_(bgr_stride),
      static_skip_frames_(static_skip_frames),
      static_threshold_(static_threshold) {}

float QualityMotionGate::laplacian_variance(const std::uint8_t* gray,
                                            std::size_t width,
                                            std::size_t height,
                                            std::size_t stride) noexcept {
    if (width < 3 || height < 3) {
        return 0.0f;
    }
    std::int64_t sum = 0;
    std::int64_t sum_sq = 0;
    std::size_t n = 0;
    for (std::size_t y = 1; y + 1 < height; ++y) {
        const std::uint8_t* up = gray + (y - 1) * stride;
        const std::uint8_t* mid = gray + y * stride;
        const std::uint8_t* down = gray + (y + 1) * stride;
        for (std::size_t x = 1; x + 1 < width; ++x) {
            const std::int32_t lap = 4 * mid[x] - up[x] - down[x] -
                                     mid[x - 1] - mid[x + 1];
            sum += lap;
            sum_sq += static_cast<std::int64_t>(lap) * lap;
            ++n;
        }
    }
    if (n == 0) {
        return 0.0f;
    }
    const double mean = static_cast<double>(sum) / n;
    const double var = static_cast<double>(sum_sq) / n - mean * mean;
    return static_cast<float>(var);
}

QualityMotionGate::Result QualityMotionGate::evaluate(
    const std::uint8_t* bgr) noexcept {
    Result res;
    res.has_prev = has_prev_;

    // 1. BGR -> gray into the scratch buffer
    for (std::size_t y = 0; y < height_; ++y) {
        const std::uint8_t* row = bgr + y * bgr_stride_;
        std::uint8_t* g = gray_ + y * width_;
        for (std::size_t x = 0; x < width_; ++x) {
            g[x] = gray_of(row + 3 * x);
        }
    }

    // 2. blur score
    res.blur_score = laplacian_variance(gray_, width_, height_, width_);

    // 3. motion energy vs previous frame (downsampled grid)
    if (has_prev_) {
        std::int64_t sad = 0;
        std::size_t n = 0;
        for (std::size_t y = 0; y < height_; y += kMotionStep) {
            const std::uint8_t* cur = gray_ + y * width_;
            const std::uint8_t* prev = prev_gray_ + y * width_;
            for (std::size_t x = 0; x < width_; x += kMotionStep) {
                sad += cur[x] > prev[x] ? cur[x] - prev[x] : prev[x] - cur[x];
                ++n;
            }
        }
        res.motion_energy = n != 0
                                ? static_cast<float>(sad) /
                                      (static_cast<float>(n) * 255.0f)
                                : 0.0f;
    } else {
        // first frame: report motion so the pipeline never skips inference
        res.motion_energy = 1.0f;
    }

    // 4. static-streak bookkeeping
    if (has_prev_ && res.motion_energy < static_threshold_) {
        ++consecutive_static_;
    } else {
        consecutive_static_ = 0;
    }
    res.motion_skipped =
        consecutive_static_ >= static_skip_frames_ && static_skip_frames_ > 0;

    // 5. prev <- cur for the next call
    for (std::size_t i = 0; i < width_ * height_; ++i) {
        prev_gray_[i] = gray_[i];
    }
    has_prev_ = true;
    return res;
}

}  // namespace pipeline
