#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>

#include "pipeline/frame_slot.hpp"

namespace pipeline {

/// Batched JSON Lines writer for the telemetry thread. Worker threads
/// never touch disk: records are appended to an in-memory batch and
/// flushed in chunks (or on flush()/destruction).
class TelemetryExporter {
public:
    explicit TelemetryExporter(std::string path) : path_(std::move(path)) {}
    ~TelemetryExporter();

    TelemetryExporter(const TelemetryExporter&) = delete;
    TelemetryExporter& operator=(const TelemetryExporter&) = delete;

    bool open();
    const std::string& last_error() const noexcept { return error_; }

    /// One record per frame with detections (or motion-skip events).
    void write_detection_event(const StageTimestamps& ts,
                               const Detection* dets);
    /// Periodic pipeline health snapshot with latency percentiles.
    void write_health_snapshot(std::uint64_t frames, std::uint64_t dropped,
                               std::uint64_t motion_skipped, double fps,
                               std::uint64_t e2e_p50_us, std::uint64_t e2e_p99_us);

    void flush();

private:
    void append(const std::string& line);

    std::string path_;
    std::ofstream out_;
    std::string error_;
    std::string batch_;

    static constexpr std::size_t kBatchBytes = 64 * 1024;
};

}  // namespace pipeline
