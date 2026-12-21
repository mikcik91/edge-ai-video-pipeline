#include "pipeline/pipeline_orchestrator.hpp"

namespace pipeline {
namespace {

OnnxInferenceEngine::Config make_engine_config(const PipelineConfig& cfg) {
    OnnxInferenceEngine::Config ec;
    ec.model_path = cfg.model_path;
    ec.conf_threshold = cfg.conf_threshold;
    return ec;
}

}  // namespace

PipelineOrchestrator::PipelineOrchestrator(PipelineConfig cfg)
    : cfg_(std::move(cfg)),
      layout_{cfg_.letterbox_size, cfg_.max_frame_width, cfg_.max_frame_height},
      pool_(layout_.total_size(), cfg_.num_slots),
      ingestor_(pool_),
      engine_(make_engine_config(cfg_)),
      spsc2_(OverflowPolicy::DropNewest),
      spsc3_(OverflowPolicy::DropNewest),
      exporter_(cfg_.telemetry_path),
      letterbox_(cfg_.letterbox_size, cfg_.letterbox_size) {
    start_time_ = std::chrono::steady_clock::now();
}

PipelineOrchestrator::~PipelineOrchestrator() {
    stop();
}

bool PipelineOrchestrator::start() {
    if (running()) {
        error_ = "orchestrator already running";
        return false;
    }
    if (!pool_.init()) {
        error_ = "frame pool init failed";
        return false;
    }
    if (!exporter_.open()) {
        error_ = exporter_.last_error();
        return false;
    }
    if (!engine_.init()) {
        error_ = engine_.last_error();
        return false;
    }
    if (engine_.input_elements() !=
        3 * cfg_.letterbox_size * cfg_.letterbox_size) {
        error_ = "model input size does not match the letterbox size";
        return false;
    }
    // Reject frames larger than the raw BGR region of the slot layout:
    // the ingestor's whole-slot check alone would let an oversized copy
    // spill into the gray/letterbox regions and corrupt other stages.
    ingestor_.set_max_frame_size(layout_.raw_bgr_size());
    for (std::size_t i = 0; i < cfg_.num_slots; ++i) {
        if (!engine_.bind_input(i, tensor_of(i), layout_.tensor_size() /
                                                  sizeof(float))) {
            error_ = engine_.last_error();
            return false;
        }
    }
    if (!ingestor_.start(cfg_.gst_pipeline)) {
        error_ = ingestor_.last_error();
        return false;
    }

    stop_requested_.store(false, std::memory_order_release);
    ingest_done_.store(false, std::memory_order_release);
    preprocess_done_.store(false, std::memory_order_release);
    inference_done_.store(false, std::memory_order_release);
    telemetry_done_.store(false, std::memory_order_release);
    start_time_ = std::chrono::steady_clock::now();

    ingest_thread_ = std::thread([this] { ingest_loop(); });
    preprocess_thread_ = std::thread([this] { preprocess_loop(); });
    inference_thread_ = std::thread([this] { inference_loop(); });
    telemetry_thread_ = std::thread([this] { telemetry_loop(); });
    error_.clear();
    return true;
}

void PipelineOrchestrator::stop() {
    stop_requested_.store(true, std::memory_order_release);
    ingestor_.stop();
    if (ingest_thread_.joinable()) {
        ingest_thread_.join();
    }
    if (preprocess_thread_.joinable()) {
        preprocess_thread_.join();
    }
    if (inference_thread_.joinable()) {
        inference_thread_.join();
    }
    if (telemetry_thread_.joinable()) {
        telemetry_thread_.join();
    }
    // Return slots still held by the transport buffers: ring items are
    // popped into a throwing-away handle, the triple buffer releases its
    // slots directly. Buffer drop counters stay intact for stats().
    triple_.release_all();
    FrameHandle drain;
    while (spsc2_.pop(drain)) {
    }
    while (spsc3_.pop(drain)) {
    }
}

bool PipelineOrchestrator::running() const noexcept {
    return ingest_thread_.joinable();
}

PipelineOrchestrator::Stats PipelineOrchestrator::stats() const {
    Stats s;
    s.frames_ingested = frames_ingested_.load(std::memory_order_relaxed);
    s.frames_processed = frames_processed_.load(std::memory_order_relaxed);
    s.dropped_triple = triple_.dropped_count();
    s.dropped_spsc2 = spsc2_.dropped_count();
    s.dropped_spsc3 = spsc3_.dropped_count();
    s.motion_skipped = motion_skipped_.load(std::memory_order_relaxed);
    s.pool_in_use = pool_.in_use();
    s.e2e_p50_us = e2e_hist_.percentile(0.5);
    s.e2e_p95_us = e2e_hist_.percentile(0.95);
    s.e2e_p99_us = e2e_hist_.percentile(0.99);
    s.e2e_p999_us = e2e_hist_.percentile(0.999);
    const double elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
    s.fps = elapsed > 0.0 ? s.frames_processed / elapsed : 0.0;
    return s;
}

std::int64_t PipelineOrchestrator::now_us() noexcept {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::uint8_t* PipelineOrchestrator::slot_base(std::size_t slot) noexcept {
    return static_cast<std::uint8_t*>(pool_.slot_memory(slot));
}

StageTimestamps& PipelineOrchestrator::timestamps_of(
    const FrameHandle& h) noexcept {
    return *reinterpret_cast<StageTimestamps*>(
        slot_base(h.slot()) + layout_.timestamps_offset());
}

Detection* PipelineOrchestrator::detections_of(const FrameHandle& h) noexcept {
    return reinterpret_cast<Detection*>(
        slot_base(h.slot()) + layout_.detections_offset());
}

float* PipelineOrchestrator::tensor_of(std::size_t slot) noexcept {
    return reinterpret_cast<float*>(
        slot_base(slot) + layout_.tensor_offset());
}

void PipelineOrchestrator::ingest_loop() {
    std::size_t consecutive_errors = 0;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        FrameHandle h;
        GstStreamIngestor::FrameInfo info;
        if (!ingestor_.next_frame(h, info)) {
            if (ingestor_.eos() || ingestor_.failed() ||
                stop_requested_.load(std::memory_order_acquire)) {
                break;
            }
            // Transient failures (pool exhausted, oversized frame) are
            // retried; a persistent failure would spin forever, so give
            // up after a burst and report it.
            if (++consecutive_errors > 100) {
                error_ = "ingest repeatedly failing: " +
                         ingestor_.last_error();
                break;
            }
            std::this_thread::yield();
            continue;
        }
        consecutive_errors = 0;
        StageTimestamps& ts = timestamps_of(h);
        ts = StageTimestamps{};
        ts.gst_pts_ns = info.pts_ns;
        ts.width = info.width;
        ts.height = info.height;
        ts.t_capture_us = now_us();
        frames_ingested_.fetch_add(1, std::memory_order_relaxed);
        triple_.publish(std::move(h));
    }
    ingest_done_.store(true, std::memory_order_release);
}

void PipelineOrchestrator::preprocess_loop() {
    // Gate scratch lives in slot 0's gray regions: the preprocess thread
    // is the only user, and prev_gray must persist across frames.
    std::uint8_t* gray = slot_base(0) + layout_.gray_offset();
    std::uint8_t* prev_gray = slot_base(0) + layout_.prev_gray_offset();
    std::uint32_t gate_w = 0, gate_h = 0;

    for (;;) {
        FrameHandle h;
        if (!triple_.consume(h)) {
            if (ingest_done_.load(std::memory_order_acquire) ||
                stop_requested_.load(std::memory_order_acquire)) {
                break;
            }
            std::this_thread::yield();
            continue;
        }
        StageTimestamps& ts = timestamps_of(h);
        ts.t_preprocess_start_us = now_us();

        if (gate_w != ts.width || gate_h != ts.height) {
            gate_.emplace(gray, prev_gray, ts.width, ts.height, ts.width * 3u,
                          cfg_.motion_skip_frames);
            gate_w = ts.width;
            gate_h = ts.height;
        }
        const auto* raw = slot_base(h.slot()) + layout_.raw_bgr_offset();
        const auto res = gate_->evaluate(raw);
        ts.blur_score = res.blur_score;
        ts.motion_energy = res.motion_energy;

        if (res.motion_skipped) {
            ts.motion_skipped = true;
            motion_skipped_.fetch_add(1, std::memory_order_relaxed);
        } else {
            auto* lb = slot_base(h.slot()) + layout_.letterbox_offset();
            letterbox_.apply(raw, ts.width, ts.height, ts.width * 3u, lb);
            bgr_to_nchw(lb, cfg_.letterbox_size, cfg_.letterbox_size,
                        cfg_.letterbox_size * 3u, tensor_of(h.slot()));
        }
        ts.t_preprocess_end_us = now_us();
        // DropNewest: on failure h still owns its slot and releases it
        spsc2_.push(std::move(h));
    }
    preprocess_done_.store(true, std::memory_order_release);
}

void PipelineOrchestrator::inference_loop() {
    for (;;) {
        FrameHandle h;
        if (!spsc2_.pop(h)) {
            if (preprocess_done_.load(std::memory_order_acquire) ||
                stop_requested_.load(std::memory_order_acquire)) {
                break;
            }
            std::this_thread::yield();
            continue;
        }
        StageTimestamps& ts = timestamps_of(h);
        ts.t_inference_start_us = now_us();
        Detection* dets = detections_of(h);
        if (ts.motion_skipped) {
            ts.detection_count = engine_.propagate(dets);
        } else {
            ts.detection_count = engine_.run(h.slot(), dets);
        }
        ts.t_inference_end_us = now_us();
        spsc3_.push(std::move(h));
    }
    inference_done_.store(true, std::memory_order_release);
}

void PipelineOrchestrator::telemetry_loop() {
    for (;;) {
        FrameHandle h;
        if (!spsc3_.pop(h)) {
            if (inference_done_.load(std::memory_order_acquire) ||
                stop_requested_.load(std::memory_order_acquire)) {
                break;
            }
            std::this_thread::yield();
            continue;
        }
        StageTimestamps& ts = timestamps_of(h);
        ts.t_postprocess_end_us = now_us();
        e2e_hist_.add(ts.t_postprocess_end_us - ts.t_capture_us);
        preprocess_hist_.add(ts.t_preprocess_end_us - ts.t_preprocess_start_us);
        inference_hist_.add(ts.t_inference_end_us - ts.t_inference_start_us);
        frames_processed_.fetch_add(1, std::memory_order_relaxed);
        exporter_.write_detection_event(ts, detections_of(h));

        if (frames_processed_.load(std::memory_order_relaxed) % 30 == 0) {
            const Stats s = stats();
            exporter_.write_health_snapshot(
                s.frames_processed, s.dropped_triple + s.dropped_spsc2 +
                                        s.dropped_spsc3,
                s.motion_skipped, s.fps, s.e2e_p50_us, s.e2e_p99_us);
        }
    }
    const Stats s = stats();
    exporter_.write_health_snapshot(
        s.frames_processed, s.dropped_triple + s.dropped_spsc2 + s.dropped_spsc3,
        s.motion_skipped, s.fps, s.e2e_p50_us, s.e2e_p99_us);
    exporter_.flush();
    telemetry_done_.store(true, std::memory_order_release);
}

}  // namespace pipeline
