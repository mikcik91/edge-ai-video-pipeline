#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "zero_alloc_counter.hpp"

#include "pipeline/nms_tracker.hpp"

namespace {

using pipeline::Detection;
using pipeline::IoUTracker;
using pipeline::box_iou;
using pipeline::decode_yolov8_output;
using pipeline::fast_nms;

Detection det(float x, float y, float w, float h, float conf,
              std::uint16_t cls = 0) {
    Detection d;
    d.x = x;
    d.y = y;
    d.w = w;
    d.h = h;
    d.confidence = conf;
    d.class_id = cls;
    return d;
}

TEST(NmsTracker, BoxIou) {
    const auto a = det(0, 0, 10, 10, 0.9f);
    const auto same = det(0, 0, 10, 10, 0.5f);
    const auto half = det(5, 0, 10, 10, 0.5f);  // overlap 50 / union 150
    const auto disjoint = det(20, 20, 5, 5, 0.5f);
    EXPECT_FLOAT_EQ(box_iou(a, same), 1.0f);
    EXPECT_FLOAT_EQ(box_iou(a, half), 50.0f / 150.0f);
    EXPECT_FLOAT_EQ(box_iou(a, disjoint), 0.0f);
}

TEST(NmsTracker, FastNmsSuppressesOverlappingSameClass) {
    Detection dets[3] = {det(0, 0, 10, 10, 0.9f), det(0.5f, 0.5f, 10, 10, 0.8f),
                         det(100, 100, 10, 10, 0.7f)};
    Detection out[pipeline::kMaxDetections];
    const std::size_t kept = fast_nms(dets, 3, out);
    ASSERT_EQ(kept, 2u);
    EXPECT_FLOAT_EQ(out[0].confidence, 0.9f);
    EXPECT_FLOAT_EQ(out[1].confidence, 0.7f);
}

TEST(NmsTracker, FastNmsKeepsDifferentClasses) {
    Detection dets[2] = {det(0, 0, 10, 10, 0.9f, 0), det(1, 1, 10, 10, 0.8f, 1)};
    Detection out[pipeline::kMaxDetections];
    EXPECT_EQ(fast_nms(dets, 2, out), 2u);
}

TEST(NmsTracker, FastNmsKeepsHighestConfidence) {
    // input order differs from confidence order
    Detection dets[2] = {det(0, 0, 10, 10, 0.5f), det(0.5f, 0.5f, 10, 10, 0.95f)};
    Detection out[pipeline::kMaxDetections];
    ASSERT_EQ(fast_nms(dets, 2, out), 1u);
    EXPECT_FLOAT_EQ(out[0].confidence, 0.95f);
}

TEST(NmsTracker, DecodeReadsTransposedLayoutAndFilters) {
    // [1, 6, 3]: 4 box rows + 2 class rows, 3 anchors
    const std::size_t channels = 6, anchors = 3;
    std::vector<float> out(channels * anchors, 0.0f);
    // anchor 0: box (cx=10, cy=20, w=4, h=6), class scores 0.1 / 0.9
    out[0 * anchors + 0] = 10.0f;
    out[1 * anchors + 0] = 20.0f;
    out[2 * anchors + 0] = 4.0f;
    out[3 * anchors + 0] = 6.0f;
    out[4 * anchors + 0] = 0.1f;
    out[5 * anchors + 0] = 0.9f;
    // anchor 1: score below threshold
    out[0 * anchors + 1] = 50.0f;
    out[1 * anchors + 1] = 50.0f;
    out[2 * anchors + 1] = 8.0f;
    out[3 * anchors + 1] = 8.0f;
    out[4 * anchors + 1] = 0.2f;
    out[5 * anchors + 1] = 0.1f;
    // anchor 2: class 0 wins
    out[0 * anchors + 2] = 30.0f;
    out[1 * anchors + 2] = 40.0f;
    out[2 * anchors + 2] = 10.0f;
    out[3 * anchors + 2] = 10.0f;
    out[4 * anchors + 2] = 0.8f;
    out[5 * anchors + 2] = 0.3f;

    Detection cands[pipeline::kMaxCandidates];
    const std::size_t n = decode_yolov8_output(out.data(), channels, anchors,
                                               0.5f, cands);
    ASSERT_EQ(n, 2u);
    // sorted by confidence descending
    EXPECT_FLOAT_EQ(cands[0].confidence, 0.9f);
    EXPECT_EQ(cands[0].class_id, 1u);
    EXPECT_FLOAT_EQ(cands[0].x, 8.0f);  // 10 - 4/2
    EXPECT_FLOAT_EQ(cands[0].y, 17.0f);  // 20 - 6/2
    EXPECT_FLOAT_EQ(cands[0].w, 4.0f);
    EXPECT_FLOAT_EQ(cands[0].h, 6.0f);
    EXPECT_FLOAT_EQ(cands[1].confidence, 0.8f);
    EXPECT_EQ(cands[1].class_id, 0u);
}

TEST(NmsTracker, FastNmsDoesNotDropCandidatesBeyondOutputCapacity) {
    // 128 mutually overlapping high-confidence boxes (collapse to 1)
    // plus 100 disjoint lower-confidence boxes: all 101 must survive,
    // even though only 128 fit the output array
    std::vector<Detection> dets;
    for (int i = 0; i < 128; ++i) {
        dets.push_back(det(0, 0, 10, 10, 0.9f - i * 0.001f));
    }
    for (int i = 0; i < 100; ++i) {
        dets.push_back(det(100.0f + 20.0f * i, 100.0f, 10, 10, 0.5f));
    }
    Detection out[pipeline::kMaxDetections];
    EXPECT_EQ(fast_nms(dets.data(), dets.size(), out), 101u);
}

TEST(NmsTracker, FastNmsAllowsOverlappingInputOutput) {
    Detection dets[3] = {det(0, 0, 10, 10, 0.9f), det(0.5f, 0.5f, 10, 10, 0.8f),
                         det(100, 100, 10, 10, 0.7f)};
    // partial overlap: out starts 1 element into dets
    Detection storage[4] = {det(0, 0, 0, 0, 0.0f), dets[0], dets[1], dets[2]};
    const std::size_t kept = fast_nms(storage + 1, 3, storage + 1);
    ASSERT_EQ(kept, 2u);
    EXPECT_FLOAT_EQ(storage[1].confidence, 0.9f);
    EXPECT_FLOAT_EQ(storage[2].confidence, 0.7f);
}

TEST(NmsTracker, DecodeAndNmsDoNotAllocate) {
    const std::size_t channels = 6, anchors = 64;
    std::vector<float> raw(channels * anchors);
    for (std::size_t a = 0; a < anchors; ++a) {
        raw[0 * anchors + a] = 10.0f + a;
        raw[1 * anchors + a] = 20.0f;
        raw[2 * anchors + a] = 4.0f;
        raw[3 * anchors + a] = 4.0f;
        raw[4 * anchors + a] = 0.5f + 0.004f * a;
        raw[5 * anchors + a] = 0.1f;
    }
    Detection cands[pipeline::kMaxCandidates];
    Detection out[pipeline::kMaxDetections];

    t_alloc_count = 0;  // warmup
    const std::size_t ncand =
        decode_yolov8_output(raw.data(), channels, anchors, 0.5f, cands);
    fast_nms(cands, ncand, out);

    t_alloc_count = 0;
    for (int i = 0; i < 100; ++i) {
        const std::size_t n =
            decode_yolov8_output(raw.data(), channels, anchors, 0.5f, cands);
        fast_nms(cands, n, out);
    }
    EXPECT_EQ(t_alloc_count, 0u);
}

TEST(NmsTracker, TrackerKeepsIdAcrossFrames) {
    IoUTracker tracker(5, 0.3f);
    Detection d = det(10, 10, 20, 20, 0.9f);
    tracker.update(&d, 1);
    const std::uint32_t first_id = d.track_id;
    ASSERT_NE(first_id, 0u);

    // same object shifted slightly: id persists
    Detection moved = det(12, 11, 20, 20, 0.85f);
    tracker.update(&moved, 1);
    EXPECT_EQ(moved.track_id, first_id);
    EXPECT_EQ(tracker.track_count(), 1u);
}

TEST(NmsTracker, TrackerCreatesNewIdForNewObject) {
    IoUTracker tracker(5, 0.3f);
    Detection a = det(10, 10, 20, 20, 0.9f);
    Detection b = det(200, 200, 20, 20, 0.8f);
    Detection dets[2] = {a, b};
    tracker.update(dets, 2);
    EXPECT_NE(dets[0].track_id, dets[1].track_id);
    EXPECT_EQ(tracker.track_count(), 2u);
}

TEST(NmsTracker, TrackerMatchesOnlySameClass) {
    IoUTracker tracker(5, 0.3f);
    Detection d0 = det(10, 10, 20, 20, 0.9f, 0);
    tracker.update(&d0, 1);
    // same box but different class: must start a new track
    Detection d1 = det(10, 10, 20, 20, 0.9f, 1);
    tracker.update(&d1, 1);
    EXPECT_NE(d0.track_id, d1.track_id);
    EXPECT_EQ(tracker.track_count(), 2u);
}

TEST(NmsTracker, TrackerExpiresAfterTtl) {
    IoUTracker tracker(2, 0.3f);
    Detection d = det(10, 10, 20, 20, 0.9f);
    tracker.update(&d, 1);
    ASSERT_EQ(tracker.track_count(), 1u);

    // no detections for 3 frames: track ages 1, 2, then expires (> ttl 2)
    tracker.update(nullptr, 0);
    EXPECT_EQ(tracker.track_count(), 1u);
    tracker.update(nullptr, 0);
    EXPECT_EQ(tracker.track_count(), 1u);
    tracker.update(nullptr, 0);
    EXPECT_EQ(tracker.track_count(), 0u);
}

TEST(NmsTracker, TrackerExpiryKeepsMatchedTrackAfterSwap) {
    IoUTracker tracker(0, 0.3f);
    Detection a = det(10, 10, 20, 20, 0.9f);
    Detection b = det(200, 200, 20, 20, 0.8f);
    Detection dets[2] = {a, b};
    tracker.update(dets, 2);
    ASSERT_EQ(tracker.track_count(), 2u);

    // only b is seen again; a expires (ttl=0) and b moves into a's slot
    // during swap-with-last expiration — b must survive
    Detection b2 = det(201, 200, 20, 20, 0.85f);
    tracker.update(&b2, 1);
    EXPECT_EQ(b2.track_id, dets[1].track_id);
    EXPECT_EQ(tracker.track_count(), 1u);
}

TEST(NmsTracker, TrackerDoesNotAllocate) {
    IoUTracker tracker(5, 0.3f);
    Detection d = det(10, 10, 20, 20, 0.9f);
    Detection dets[4] = {d, det(100, 100, 20, 20, 0.8f),
                         det(300, 300, 20, 20, 0.7f), det(400, 400, 20, 20, 0.6f)};

    t_alloc_count = 0;  // warmup
    tracker.update(dets, 4);
    t_alloc_count = 0;
    for (int i = 0; i < 100; ++i) {
        tracker.update(dets, 4);
    }
    EXPECT_EQ(t_alloc_count, 0u);
}

}  // namespace
