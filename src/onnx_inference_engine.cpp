#include "pipeline/onnx_inference_engine.hpp"

#include <algorithm>

namespace pipeline {
namespace {

std::size_t shape_elements(const std::vector<int64_t>& shape) noexcept {
    std::size_t n = 1;
    for (const auto d : shape) {
        if (d <= 0) {
            return 0;
        }
        n *= static_cast<std::size_t>(d);
    }
    return n;
}

}  // namespace

bool OnnxInferenceEngine::init() {
    try {
        env_ = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "edge_vision");
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(cfg_.intra_op_threads);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = Ort::Session(env_, cfg_.model_path.c_str(), so);
        mem_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_.GetInputNameAllocated(0, allocator).get();
        output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

        const auto in_shape =
            session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        input_elements_ = shape_elements(in_shape);
        if (in_shape.size() != 4 || input_elements_ == 0) {
            error_ = "unexpected input tensor rank (expected NCHW)";
            return false;
        }

        const auto out_shape =
            session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (out_shape.size() != 3 || out_shape[0] != 1 || out_shape[1] <= 0 ||
            out_shape[2] <= 0) {
            error_ = "unexpected output tensor shape (expected [1, C, A])";
            return false;
        }
        channels_ = static_cast<std::size_t>(out_shape[1]);
        anchors_ = static_cast<std::size_t>(out_shape[2]);
        if (channels_ < 5 || anchors_ == 0) {
            error_ = "degenerate output tensor shape";
            return false;
        }
        output_buffer_.resize(channels_ * anchors_);
        output_tensor_ = Ort::Value::CreateTensor(
            mem_info_, output_buffer_.data(), output_buffer_.size(),
            out_shape.data(), out_shape.size());
        inputs_.reserve(64);
        for (int i = 0; i < 64; ++i) {
            inputs_.emplace_back(nullptr);
        }
        error_.clear();
        return true;
    } catch (const std::exception& e) {
        error_ = e.what();
        return false;
    }
}

bool OnnxInferenceEngine::bind_input(std::size_t slot, float* buffer,
                                     std::size_t buffer_elements) {
    if (slot >= inputs_.size() || buffer == nullptr || input_elements_ == 0) {
        error_ = "invalid slot or buffer";
        return false;
    }
    if (buffer_elements < input_elements_) {
        error_ = "input buffer smaller than the model expects";
        return false;
    }
    try {
        const auto shape = session_.GetInputTypeInfo(0)
                               .GetTensorTypeAndShapeInfo()
                               .GetShape();
        inputs_[slot] = Ort::Value::CreateTensor(
            mem_info_, buffer, input_elements_, shape.data(), shape.size());
        bound_[slot] = true;
        error_.clear();
        return true;
    } catch (const std::exception& e) {
        error_ = e.what();
        return false;
    }
}

std::size_t OnnxInferenceEngine::run(std::size_t slot, Detection* out) {
    if (slot >= inputs_.size() || !bound_[slot]) {
        error_ = "slot not bound";
        return 0;
    }
    try {
        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_name_.c_str()};
        Ort::Value* output_ptr = &output_tensor_;
        session_.Run(Ort::RunOptions{nullptr}, input_names,
                     inputs_.data() + slot, 1, output_names, output_ptr, 1);
    } catch (const std::exception& e) {
        error_ = e.what();
        return 0;
    }

    const std::size_t ncand = decode_yolov8_output(
        output_buffer_.data(), channels_, anchors_, cfg_.conf_threshold,
        candidates_.data());
    const std::size_t kept =
        fast_nms(candidates_.data(), ncand, out, cfg_.nms_iou_threshold);
    tracker_.update(out, kept);
    error_.clear();
    return kept;
}

std::size_t OnnxInferenceEngine::propagate(Detection* out) const noexcept {
    std::size_t n = 0;
    for (std::size_t t = 0; t < tracker_.track_count() && n < kMaxDetections;
         ++t) {
        const Track& tr = tracker_.tracks()[t];
        Detection& d = out[n++];
        d.x = tr.x;
        d.y = tr.y;
        d.w = tr.w;
        d.h = tr.h;
        d.confidence = tr.confidence;
        d.class_id = tr.class_id;
        d.track_id = tr.id;
    }
    return n;
}

}  // namespace pipeline
