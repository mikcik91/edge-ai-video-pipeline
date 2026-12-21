#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace pipeline {

/// One detected object. Box coordinates are in letterbox (model input)
/// pixel space: top-left corner + size. track_id is assigned by the
/// tracker; 0 means untracked.
struct Detection {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float confidence = 0.0f;
    std::uint16_t class_id = 0;
    std::uint32_t track_id = 0;
};

constexpr std::size_t kMaxDetections = 128;
constexpr std::size_t kMaxCandidates = 256;
constexpr std::size_t kMaxTracks = 64;

/// Intersection-over-Union of two xywh boxes.
float box_iou(const Detection& a, const Detection& b) noexcept;

/// Class-aware NMS: keeps the highest-confidence box of each overlapping
/// group per class. Reads up to kMaxCandidates detections, writes up to
/// kMaxDetections into the caller-provided array. Input and output may
/// overlap arbitrarily. Returns the kept count.
std::size_t fast_nms(const Detection* dets, std::size_t count,
                     Detection* out, float iou_threshold = 0.7f) noexcept;

/// Decodes a raw YOLOv8 output tensor [1, 4 + num_classes, anchors]
/// (channel-major layout: class scores at rows 4.., boxes at rows 0..3)
/// into a confidence-filtered, confidence-sorted candidate array capped at
/// kMaxCandidates. No allocation; output must have capacity kMaxCandidates.
std::size_t decode_yolov8_output(const float* output, std::size_t channels,
                                 std::size_t anchors, float conf_threshold,
                                 Detection* out) noexcept;

struct Track {
    std::uint32_t id = 0;
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float confidence = 0.0f;
    std::uint16_t class_id = 0;
    int age = 0;    ///< frames since last match
    int hits = 0;   ///< total successful matches
};

/// Greedy highest-IoU multi-object tracker with track age and TTL
/// expiration. Fixed-capacity, no allocation.
class IoUTracker {
public:
    /// ttl: frames a track survives without a match before expiration.
    /// iou_threshold: minimum IoU for a detection/track match.
    explicit IoUTracker(int ttl = 30, float iou_threshold = 0.3f) noexcept;

    /// Assigns track ids to detections in place (Detection::track_id).
    /// Unmatched detections start new tracks; unmatched tracks age.
    void update(Detection* dets, std::size_t count) noexcept;

    std::size_t track_count() const noexcept { return track_count_; }
    const Track* tracks() const noexcept { return tracks_.data(); }

private:
    std::array<Track, kMaxTracks> tracks_{};
    std::size_t track_count_ = 0;
    std::uint32_t next_id_ = 1;
    int ttl_;
    float iou_threshold_;
};

}  // namespace pipeline
