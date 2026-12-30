#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>

#include "pipeline/frame_pool.hpp"
#include "pipeline/frame_slot.hpp"
#include "pipeline/gst_ingestor.hpp"
#include "pipeline/latency_histogram.hpp"
#include "pipeline/onnx_inference_engine.hpp"
#include "pipeline/quality_motion_gate.hpp"
#include "pipeline/simd_preprocess.hpp"
#include "pipeline/spsc_ring_buffer.hpp"
#include "pipeline/telemetry_exporter.hpp"
#include "pipeline/triple_buffer.hpp"

namespace pipeline {

struct PipelineConfig {
    std::string gst_pipeline = "videotestsrc pattern=ball";
    std::string model_path = "models/yolov8n.onnx";
    std::string telemetry_path = "telemetry.jsonl";
    std::size_t max_frame_width = 1920;
    std::size_t max_frame_height = 1080;
    std::size_t num_slots = 8;
    std::size_t letterbox_size = 640;
    int motion_skip_frames = 5;
    float conf_threshold = 0.25f;
};

/// Loads config fields from a JSON object file; missing keys keep their
/// defaults, unknown keys are ignored. Values are type- and range-checked
/// (e.g. num_slots in [1, 64], conf_threshold in [0, 1]). On failure
/// returns false, error describes why and cfg is left unchanged.
bool load_pipeline_config_json(const std::string& path, PipelineConfig& cfg,
                               std::string& error);

/// Wires the four pipeline stages on dedicated threads:
///   GstStreamIngestor -> TripleBuffer -> preprocess -> SPSC#2 ->
///   inference -> SPSC#3 -> telemetry
/// Frame ownership moves via move-only FrameHandle; every dropped or
/// finished frame returns its slot to the pool automatically.
///
/// Toolchain note: std::jthread/std::stop_token require GCC 10+; this
/// build uses std::thread with an atomic stop flag instead. The thread
/// lifecycle is isolated here, so switching to jthread is local.
class PipelineOrchestrator {
public:
    struct Stats {
        std::uint64_t frames_ingested = 0;
        std::uint64_t frames_processed = 0;
        std::uint64_t dropped_triple = 0;
        std::uint64_t dropped_spsc2 = 0;
        std::uint64_t dropped_spsc3 = 0;
        std::uint64_t motion_skipped = 0;
        std::uint64_t pool_in_use = 0;
        std::uint64_t e2e_p50_us = 0;
        std::uint64_t e2e_p95_us = 0;
        std::uint64_t e2e_p99_us = 0;
        std::uint64_t e2e_p999_us = 0;
        double fps = 0.0;
    };

    explicit PipelineOrchestrator(PipelineConfig cfg);
    ~PipelineOrchestrator();

    PipelineOrchestrator(const PipelineOrchestrator&) = delete;
    PipelineOrchestrator& operator=(const PipelineOrchestrator&) = delete;

    /// Allocates the pool, loads the model, binds one input tensor per
    /// slot and spawns the worker threads. On failure returns false and
    /// last_error() describes why.
    bool start();
    /// Requests stop, unblocks the ingestor and joins all workers.
    /// Safe to call repeatedly and from the destructor.
    void stop();
    bool running() const noexcept;
    /// True once the telemetry thread has drained all stages (EOS or error).
    bool finished() const noexcept {
        return telemetry_done_.load(std::memory_order_acquire);
    }

    /// Telemetry snapshot; percentiles are meaningful after stop() (the
    /// telemetry thread is the only writer).
    Stats stats() const;
    /// Lock-free counter for polling while the pipeline runs. Use this
    /// instead of stats() mid-run: stats() reads the histograms, which
    /// the telemetry thread may be updating.
    std::uint64_t processed_count() const noexcept {
        return frames_processed_.load(std::memory_order_acquire);
    }
    const std::string& last_error() const noexcept { return error_; }

private:
    void ingest_loop();
    void preprocess_loop();
    void inference_loop();
    void telemetry_loop();

    std::uint8_t* slot_base(std::size_t slot) noexcept;
    StageTimestamps& timestamps_of(const FrameHandle& h) noexcept;
    Detection* detections_of(const FrameHandle& h) noexcept;
    float* tensor_of(std::size_t slot) noexcept;

    static std::int64_t now_us() noexcept;

    PipelineConfig cfg_;
    SlotLayout layout_;
    std::string error_;

    FramePool pool_;
    GstStreamIngestor ingestor_;
    OnnxInferenceEngine engine_;
    TripleBuffer<FrameHandle> triple_;
    SPSCRingBuffer<FrameHandle, 8> spsc2_;
    SPSCRingBuffer<FrameHandle, 8> spsc3_;
    TelemetryExporter exporter_;
    std::optional<QualityMotionGate> gate_;
    Letterbox letterbox_;
    LatencyHistogram e2e_hist_;
    LatencyHistogram preprocess_hist_;
    LatencyHistogram inference_hist_;

    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> ingest_done_{false};
    std::atomic<bool> preprocess_done_{false};
    std::atomic<bool> inference_done_{false};
    std::atomic<bool> telemetry_done_{false};
    std::atomic<std::uint64_t> frames_ingested_{0};
    std::atomic<std::uint64_t> frames_processed_{0};
    std::atomic<std::uint64_t> motion_skipped_{0};

    std::thread ingest_thread_;
    std::thread preprocess_thread_;
    std::thread inference_thread_;
    std::thread telemetry_thread_;
    std::chrono::steady_clock::time_point start_time_;
};

}  // namespace pipeline
