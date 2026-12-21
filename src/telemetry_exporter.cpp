#include "pipeline/telemetry_exporter.hpp"

#include <nlohmann/json.hpp>

namespace pipeline {

TelemetryExporter::~TelemetryExporter() {
    flush();
    if (out_.is_open()) {
        out_.close();
    }
}

bool TelemetryExporter::open() {
    out_.open(path_, std::ios::out | std::ios::trunc);
    if (!out_.is_open()) {
        error_ = "cannot open telemetry file: " + path_;
        return false;
    }
    error_.clear();
    return true;
}

void TelemetryExporter::append(const std::string& line) {
    batch_ += line;
    batch_ += '\n';
    if (batch_.size() >= kBatchBytes) {
        flush();
    }
}

void TelemetryExporter::write_detection_event(const StageTimestamps& ts,
                                              const Detection* dets) {
    nlohmann::json j;
    j["type"] = ts.motion_skipped ? "motion_skip" : "detections";
    j["pts_ns"] = ts.gst_pts_ns;
    j["e2e_us"] = ts.t_postprocess_end_us - ts.t_capture_us;
    j["preprocess_us"] =
        ts.t_preprocess_end_us - ts.t_preprocess_start_us;
    j["inference_us"] = ts.t_inference_end_us - ts.t_inference_start_us;
    j["blur_score"] = ts.blur_score;
    j["motion_energy"] = ts.motion_energy;
    if (!ts.motion_skipped) {
        nlohmann::json arr = nlohmann::json::array();
        for (std::size_t i = 0; i < ts.detection_count; ++i) {
            const Detection& d = dets[i];
            arr.push_back({{"class_id", d.class_id},
                           {"confidence", d.confidence},
                           {"track_id", d.track_id},
                           {"box", {d.x, d.y, d.w, d.h}}});
        }
        j["detections"] = std::move(arr);
    }
    append(j.dump());
}

void TelemetryExporter::write_health_snapshot(
    std::uint64_t frames, std::uint64_t dropped, std::uint64_t motion_skipped,
    double fps, std::uint64_t e2e_p50_us, std::uint64_t e2e_p99_us) {
    nlohmann::json j;
    j["type"] = "health";
    j["frames"] = frames;
    j["dropped"] = dropped;
    j["motion_skipped"] = motion_skipped;
    j["fps"] = fps;
    j["e2e_p50_us"] = e2e_p50_us;
    j["e2e_p99_us"] = e2e_p99_us;
    append(j.dump());
}

void TelemetryExporter::flush() {
    if (batch_.empty()) {
        return;
    }
    if (out_.is_open()) {
        out_ << batch_;
        out_.flush();
        if (!out_) {
            error_ = "telemetry write failed: " + path_;
        }
    }
    batch_.clear();
}

}  // namespace pipeline
