#pragma once

#include <cstddef>
#include <cstdint>

#include "pipeline/nms_tracker.hpp"

namespace pipeline {

/// Per-frame stage timestamps and gate results, stored inside the pool
/// slot alongside the frame data. All times are steady_clock microseconds.
struct StageTimestamps {
    std::uint64_t gst_pts_ns = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::int64_t t_capture_us = 0;
    std::int64_t t_preprocess_start_us = 0;
    std::int64_t t_preprocess_end_us = 0;
    std::int64_t t_inference_start_us = 0;
    std::int64_t t_inference_end_us = 0;
    std::int64_t t_postprocess_end_us = 0;
    float blur_score = 0.0f;
    float motion_energy = 0.0f;
    bool motion_skipped = false;
    std::size_t detection_count = 0;
};

constexpr std::size_t align_up(std::size_t n, std::size_t alignment) noexcept {
    return (n + alignment - 1) / alignment * alignment;
}

/// Byte layout of one pool slot: raw BGR frame, grayscale scratch buffers,
/// letterbox target, NCHW tensor, detection array and timestamps. All
/// offsets are computed once from the pipeline configuration.
struct SlotLayout {
    std::size_t letterbox_size = 640;
    std::size_t max_frame_width = 1920;
    std::size_t max_frame_height = 1080;

    std::size_t raw_bgr_size() const noexcept {
        return max_frame_width * max_frame_height * 3;
    }
    std::size_t gray_size() const noexcept {
        return max_frame_width * max_frame_height;
    }
    std::size_t letterbox_size_bytes() const noexcept {
        return letterbox_size * letterbox_size * 3;
    }
    std::size_t tensor_size() const noexcept {
        return 3 * letterbox_size * letterbox_size * sizeof(float);
    }

    std::size_t raw_bgr_offset() const noexcept { return 0; }
    std::size_t gray_offset() const noexcept {
        return align_up(raw_bgr_offset() + raw_bgr_size(), alignof(std::uint64_t));
    }
    std::size_t prev_gray_offset() const noexcept {
        return align_up(gray_offset() + gray_size(), alignof(std::uint64_t));
    }
    std::size_t letterbox_offset() const noexcept {
        return align_up(prev_gray_offset() + gray_size(), alignof(std::uint64_t));
    }
    std::size_t tensor_offset() const noexcept {
        return align_up(letterbox_offset() + letterbox_size_bytes(),
                        alignof(float));
    }
    std::size_t detections_offset() const noexcept {
        return align_up(tensor_offset() + tensor_size(), alignof(Detection));
    }
    std::size_t timestamps_offset() const noexcept {
        return align_up(detections_offset() + kMaxDetections * sizeof(Detection),
                        alignof(StageTimestamps));
    }
    std::size_t total_size() const noexcept {
        return timestamps_offset() + sizeof(StageTimestamps);
    }
};

}  // namespace pipeline
