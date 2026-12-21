#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "pipeline/pipeline_orchestrator.hpp"

namespace {

using pipeline::PipelineConfig;
using pipeline::PipelineOrchestrator;

bool file_exists(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

PipelineConfig base_config(const std::string& telemetry_path) {
    PipelineConfig cfg;
    cfg.model_path = YOLO_MODEL_PATH;
    cfg.telemetry_path = telemetry_path;
    cfg.num_slots = 8;
    cfg.motion_skip_frames = 2;
    return cfg;
}

// Waits for EOS-driven completion with a timeout; stops on timeout.
void wait_finished(PipelineOrchestrator& pipe, int timeout_ms) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!pipe.finished() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    pipe.stop();
}

TEST(PipelineOrchestrator, EndToEndVideotestsrcProducesTelemetry) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    const std::string telemetry =
        std::string(::testing::TempDir()) + "/orchestrator_e2e.jsonl";
    PipelineConfig cfg = base_config(telemetry);
    cfg.gst_pipeline = "videotestsrc pattern=ball num-buffers=60";

    PipelineOrchestrator pipe(cfg);
    ASSERT_TRUE(pipe.start()) << pipe.last_error();
    wait_finished(pipe, 60000);

    const auto s = pipe.stats();
    EXPECT_GT(s.frames_ingested, 0u);
    EXPECT_GT(s.frames_processed, 0u);
    EXPECT_LE(s.frames_processed, s.frames_ingested);
    EXPECT_EQ(s.pool_in_use, 0u) << "all slots must be returned";
    EXPECT_GT(s.e2e_p50_us, 0u);

    std::ifstream in(telemetry);
    ASSERT_TRUE(in.is_open());
    std::string line;
    ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
    const auto j = nlohmann::json::parse(line);  // must be valid JSON
    EXPECT_TRUE(j.contains("type"));
}

TEST(PipelineOrchestrator, CleanStopOnInfiniteStream) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    const std::string telemetry =
        std::string(::testing::TempDir()) + "/orchestrator_stop.jsonl";
    PipelineConfig cfg = base_config(telemetry);
    cfg.gst_pipeline = "videotestsrc pattern=ball";  // never ends

    PipelineOrchestrator pipe(cfg);
    ASSERT_TRUE(pipe.start()) << pipe.last_error();
    // wait for the first processed frame (inference can take seconds
    // under sanitizers), then stop
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (pipe.processed_count() == 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    pipe.stop();

    const auto s = pipe.stats();
    EXPECT_GT(s.frames_processed, 0u);
    EXPECT_EQ(s.pool_in_use, 0u) << "stop must not leak slots";
}

TEST(PipelineOrchestrator, StaticSceneTriggersMotionSkip) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    const std::string telemetry =
        std::string(::testing::TempDir()) + "/orchestrator_skip.jsonl";
    PipelineConfig cfg = base_config(telemetry);
    cfg.gst_pipeline =
        "videotestsrc is-live=true pattern=black num-buffers=120 "
        "! video/x-raw,framerate=60/1";

    PipelineOrchestrator pipe(cfg);
    ASSERT_TRUE(pipe.start()) << pipe.last_error();
    wait_finished(pipe, 60000);

    const auto s = pipe.stats();
    EXPECT_GT(s.frames_processed, 0u);
    EXPECT_GT(s.motion_skipped, 0u)
        << "a static scene must bypass inference after K frames";
    EXPECT_EQ(s.pool_in_use, 0u);
}

TEST(PipelineOrchestrator, OversizedFramesAreRejectedWithoutCorruption) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    const std::string telemetry =
        std::string(::testing::TempDir()) + "/orchestrator_oversize.jsonl";
    PipelineConfig cfg = base_config(telemetry);
    // raw BGR region fits 640x480, source delivers 1280x720
    cfg.max_frame_width = 640;
    cfg.max_frame_height = 480;
    cfg.gst_pipeline =
        "videotestsrc pattern=ball num-buffers=10 "
        "! video/x-raw,width=1280,height=720,framerate=30/1";

    PipelineOrchestrator pipe(cfg);
    ASSERT_TRUE(pipe.start()) << pipe.last_error();
    wait_finished(pipe, 60000);

    const auto s = pipe.stats();
    EXPECT_EQ(s.frames_ingested, 0u) << "oversized frames must be rejected";
    EXPECT_EQ(s.frames_processed, 0u);
    EXPECT_EQ(s.pool_in_use, 0u);
}

}  // namespace
