#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "pipeline/nms_tracker.hpp"

namespace pipeline {

/// ONNX Runtime YOLOv8 inference over pre-allocated, pre-bound tensors.
/// Single inference worker: run()/propagate() are not thread-safe.
/// All steady-state buffers (candidates, output tensor) are pre-allocated
/// during init(); the decode/NMS/tracker path allocates no heap memory
/// (ORT itself may use its internal arena during Run).
class OnnxInferenceEngine {
public:
    struct Config {
        std::string model_path;
        int intra_op_threads = 1;
        float conf_threshold = 0.25f;
        float nms_iou_threshold = 0.7f;
        int tracker_ttl = 30;
    };

    explicit OnnxInferenceEngine(Config cfg) noexcept
        : cfg_(std::move(cfg)), tracker_(cfg_.tracker_ttl) {}

    OnnxInferenceEngine(const OnnxInferenceEngine&) = delete;
    OnnxInferenceEngine& operator=(const OnnxInferenceEngine&) = delete;

    /// Loads the model and queries I/O shapes. On failure returns false
    /// and last_error() describes why.
    bool init();
    const std::string& last_error() const noexcept { return error_; }

    /// Number of floats one input tensor holds (from the model's shape).
    std::size_t input_elements() const noexcept { return input_elements_; }
    std::size_t output_channels() const noexcept { return channels_; }
    std::size_t output_anchors() const noexcept { return anchors_; }

    /// Binds a slot's pre-allocated NCHW float buffer as an ONNX input
    /// tensor over the buffer (no copy; ORT reads it in place during Run).
    /// buffer_elements must be >= input_elements(); slot indices are 0-based.
    bool bind_input(std::size_t slot, float* buffer,
                    std::size_t buffer_elements);

    /// Runs inference for a bound slot: decode -> confidence filter ->
    /// Fast NMS -> greedy IoU tracking. Writes up to kMaxDetections
    /// detections (with track ids) into out; returns the count.
    std::size_t run(std::size_t slot, Detection* out);

    /// Motion-skip path: emits the tracker's active tracks as detections
    /// so downstream stages keep track continuity without running ORT.
    std::size_t propagate(Detection* out) const noexcept;

    IoUTracker& tracker() noexcept { return tracker_; }

private:
    Config cfg_;
    std::string error_;
    Ort::Env env_{nullptr};
    Ort::Session session_{nullptr};
    Ort::MemoryInfo mem_info_{nullptr};
    std::string input_name_;
    std::string output_name_;
    // Ort::Value has no default constructor; the vector is filled with
    // nullptr values during init() (one-time allocation).
    std::vector<Ort::Value> inputs_;
    std::array<bool, 64> bound_{};
    std::size_t input_elements_ = 0;
    std::vector<float> output_buffer_;
    Ort::Value output_tensor_{nullptr};
    std::size_t channels_ = 0;
    std::size_t anchors_ = 0;
    std::array<Detection, kMaxCandidates> candidates_{};
    IoUTracker tracker_;
};

}  // namespace pipeline
