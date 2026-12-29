#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "pipeline/frame_pool.hpp"
#include "pipeline/gst_ingestor.hpp"
#include "pipeline/onnx_inference_engine.hpp"
#include "pipeline/simd_preprocess.hpp"

namespace {

using pipeline::Detection;
using pipeline::FrameHandle;
using pipeline::FramePool;
using pipeline::GstStreamIngestor;
using pipeline::Letterbox;
using pipeline::OnnxInferenceEngine;

bool file_exists(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

bool assets_available() {
    return file_exists(YOLO_MODEL_PATH) && file_exists(BUS_IMAGE_PATH);
}

TEST(OnnxInference, InitLoadsYolov8nShapes) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    OnnxInferenceEngine::Config cfg;
    cfg.model_path = YOLO_MODEL_PATH;
    OnnxInferenceEngine engine(cfg);
    ASSERT_TRUE(engine.init()) << engine.last_error();
    EXPECT_EQ(engine.input_elements(), 3u * 640u * 640u);
    EXPECT_EQ(engine.output_channels(), 84u);  // 4 box + 80 COCO classes
    EXPECT_EQ(engine.output_anchors(), 8400u);
}

TEST(OnnxInference, BindInputRejectsUndersizedBuffer) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    OnnxInferenceEngine::Config cfg;
    cfg.model_path = YOLO_MODEL_PATH;
    OnnxInferenceEngine engine(cfg);
    ASSERT_TRUE(engine.init()) << engine.last_error();

    std::vector<float> tiny(1000, 0.0f);
    EXPECT_FALSE(engine.bind_input(0, tiny.data(), tiny.size()));
    EXPECT_NE(engine.last_error(), "");
}

TEST(OnnxInference, ZeroTensorRunIsSafe) {
    if (!file_exists(YOLO_MODEL_PATH)) {
        GTEST_SKIP() << "model not downloaded";
    }
    OnnxInferenceEngine::Config cfg;
    cfg.model_path = YOLO_MODEL_PATH;
    OnnxInferenceEngine engine(cfg);
    ASSERT_TRUE(engine.init()) << engine.last_error();

    std::vector<float> zeros(engine.input_elements(), 0.0f);
    ASSERT_TRUE(engine.bind_input(0, zeros.data(), zeros.size())) << engine.last_error();

    Detection dets[pipeline::kMaxDetections];
    const std::size_t n = engine.run(0, dets);
    EXPECT_LE(n, pipeline::kMaxDetections);
    // track ids are unique among detections
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_NE(dets[i].track_id, 0u);
        for (std::size_t j = i + 1; j < n; ++j) {
            EXPECT_NE(dets[i].track_id, dets[j].track_id);
        }
    }
}

TEST(OnnxInference, EndToEndBusImageDetectsObjects) {
    if (!assets_available()) {
        GTEST_SKIP() << "model or test image not downloaded";
    }

    // One pool serves the raw frame, the letterbox target and the NCHW
    // tensor; the tensor slot is the largest (3*640*640 floats).
    FramePool pool(3u * 640u * 640u * sizeof(float), 4);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    // jpegdec on Ubuntu 22.04 (GStreamer 1.20 + libjpeg-turbo) fails with
    // "Improper call to JPEG library in state 205" even for valid images;
    // the FFmpeg mjpeg decoder works there and on focal.
    const std::string desc =
        std::string("filesrc location=") + BUS_IMAGE_PATH +
        " ! jpegparse ! avdec_mjpeg";
    ASSERT_TRUE(ingestor.start(desc)) << ingestor.last_error();

    FrameHandle raw;
    GstStreamIngestor::FrameInfo info;
    ASSERT_TRUE(ingestor.next_frame(raw, info)) << ingestor.last_error();

    FrameHandle letterboxed = pool.acquire();
    ASSERT_TRUE(static_cast<bool>(letterboxed));
    const Letterbox box(640, 640);
    box.apply(static_cast<const std::uint8_t*>(pool.slot_memory(raw.slot())),
              info.width, info.height, info.width * 3u,
              static_cast<std::uint8_t*>(pool.slot_memory(letterboxed.slot())));

    FrameHandle tensor_slot = pool.acquire();
    ASSERT_TRUE(static_cast<bool>(tensor_slot));
    auto* tensor = static_cast<float*>(pool.slot_memory(tensor_slot.slot()));
    pipeline::bgr_to_nchw(
        static_cast<const std::uint8_t*>(
            pool.slot_memory(letterboxed.slot())),
        640, 640, 640 * 3, tensor);

    OnnxInferenceEngine::Config cfg;
    cfg.model_path = YOLO_MODEL_PATH;
    OnnxInferenceEngine engine(cfg);
    ASSERT_TRUE(engine.init()) << engine.last_error();
    ASSERT_TRUE(engine.bind_input(0, tensor, 3u * 640u * 640u)) << engine.last_error();

    Detection dets[pipeline::kMaxDetections];
    const std::size_t n = engine.run(0, dets);
    for (std::size_t i = 0; i < n; ++i) {
        std::printf("det %zu: class=%u conf=%.3f track=%u box=(%.0f,%.0f,%.0fx%.0f)\n",
                    i, dets[i].class_id, dets[i].confidence, dets[i].track_id,
                    dets[i].x, dets[i].y, dets[i].w, dets[i].h);
    }
    ASSERT_GE(n, 1u) << "no detections on bus.jpg";

    bool has_bus = false;  // COCO class 5
    for (std::size_t i = 0; i < n; ++i) {
        has_bus = has_bus || dets[i].class_id == 5;
    }
    EXPECT_TRUE(has_bus) << "expected the bus to be detected";

    // motion-skip path mirrors the active tracks
    Detection propagated[pipeline::kMaxDetections];
    EXPECT_EQ(engine.propagate(propagated), engine.tracker().track_count());
}

}  // namespace
