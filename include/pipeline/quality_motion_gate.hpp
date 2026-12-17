#pragma once

#include <cstddef>
#include <cstdint>

namespace pipeline {

/// Allocation-free frame quality gate: blur score (Laplacian variance) and
/// motion energy (downsampled SAD frame difference against the previous
/// frame). Operates on caller-provided scratch buffers — no heap use.
///
/// Buffer contract: `gray` and `prev_gray` are width*height byte buffers;
/// `bgr_stride` is the stride of the input BGR frame. The gate treats a
/// frame as static when motion energy drops below `static_threshold` for
/// `static_skip_frames` consecutive frames; `static_skip_frames <= 0`
/// disables skipping entirely.
class QualityMotionGate {
public:
    struct Result {
        float blur_score = 0.0f;     ///< Laplacian variance over gray
        float motion_energy = 0.0f;  ///< mean abs diff, normalized to [0,1]
        bool motion_skipped = false; ///< static for k consecutive frames
        bool has_prev = false;       ///< false on the very first frame
    };

    QualityMotionGate(std::uint8_t* gray, std::uint8_t* prev_gray,
                      std::size_t width, std::size_t height,
                      std::size_t bgr_stride, int static_skip_frames,
                      float static_threshold = 2.0f / 255.0f) noexcept;

    /// bgr must hold `height` rows of `bgr_stride` bytes (>= 3 * width).
    Result evaluate(const std::uint8_t* bgr) noexcept;

    /// Deterministic 4-neighbor Laplacian variance over an 8-bit gray
    /// image (interior pixels only). Pure function, no state.
    static float laplacian_variance(const std::uint8_t* gray,
                                    std::size_t width, std::size_t height,
                                    std::size_t stride) noexcept;

private:
    std::uint8_t* gray_;
    std::uint8_t* prev_gray_;
    std::size_t width_;
    std::size_t height_;
    std::size_t bgr_stride_;
    int static_skip_frames_;
    float static_threshold_;
    int consecutive_static_ = 0;
    bool has_prev_ = false;
};

}  // namespace pipeline
