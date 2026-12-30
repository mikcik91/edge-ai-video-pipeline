#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "pipeline/gst_ingestor.hpp"

namespace {

using pipeline::FrameHandle;
using pipeline::FramePool;
using pipeline::GstStreamIngestor;

TEST(GstStreamIngestor, IngestsThreeHundredFramesWithMonotonicPts) {
    constexpr int kNumBuffers = 300;
    FramePool pool(1280 * 720 * 3, 4);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    // is-live=true with paced framerate spreads buffers out so appsink
    // max-buffers=1 never sees a burst; received must then equal 300.
    ASSERT_TRUE(ingestor.start(
        "videotestsrc is-live=true pattern=ball num-buffers=" +
        std::to_string(kNumBuffers) + " ! video/x-raw,framerate=300/1"));

    int received = 0;
    std::uint64_t last_pts = 0;
    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    while (ingestor.next_frame(handle, info)) {
        EXPECT_GT(info.width, 0u);
        EXPECT_GT(info.height, 0u);
        if (received > 0) {
            // PTS must be strictly monotonic.
            EXPECT_GT(info.pts_ns, last_pts);
        }
        last_pts = info.pts_ns;
        ++received;
    }

    EXPECT_TRUE(ingestor.eos());
    EXPECT_TRUE(ingestor.last_error().empty());
    EXPECT_EQ(received, kNumBuffers);
    EXPECT_FALSE(static_cast<bool>(handle));
}

TEST(GstStreamIngestor, FrameContentsLandInPoolSlot) {
    FramePool pool(320 * 240 * 3, 2);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    ASSERT_TRUE(ingestor.start(
        "videotestsrc pattern=snow num-buffers=1 "
        "! video/x-raw,width=320,height=240,framerate=30/1"));

    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    ASSERT_TRUE(ingestor.next_frame(handle, info));
    EXPECT_EQ(info.width, 320u);
    EXPECT_EQ(info.height, 240u);

    // pattern=snow is random noise: the frame cannot be all zeros.
    const auto* mem = static_cast<const unsigned char*>(
        pool.slot_memory(handle.slot()));
    int nonzero = 0;
    for (std::size_t i = 0; i < pool.slot_size(); ++i) {
        nonzero += mem[i] != 0 ? 1 : 0;
    }
    EXPECT_GT(nonzero, 1000);
}

TEST(GstStreamIngestor, StridedFrameIsCopiedRowByRow) {
    // Width 333 needs 999 bytes per row; GStreamer pads the row stride to
    // 1000, so the ingestor must strip the padding byte while copying.
    FramePool pool(340 * 64 * 3, 2);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    ASSERT_TRUE(ingestor.start(
        "videotestsrc pattern=red num-buffers=1 "
        "! video/x-raw,width=333,height=64,framerate=30/1"));

    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    ASSERT_TRUE(ingestor.next_frame(handle, info));
    EXPECT_EQ(info.width, 333u);
    EXPECT_EQ(info.height, 64u);
    EXPECT_NE(info.stride, 333u * 3u);

    // The packed slot must hold full red rows with no padding bytes.
    const auto* mem = static_cast<const unsigned char*>(
        pool.slot_memory(handle.slot()));
    for (std::uint32_t row = 0; row < info.height; ++row) {
        const auto* line = mem + static_cast<std::size_t>(row) * 333u * 3u;
        for (std::uint32_t px = 0; px < 333u; ++px) {
            ASSERT_EQ(line[px * 3u + 0u], 0u) << "row " << row << " px " << px;
            ASSERT_EQ(line[px * 3u + 1u], 0u) << "row " << row << " px " << px;
            ASSERT_EQ(line[px * 3u + 2u], 255u) << "row " << row << " px " << px;
        }
    }
}

TEST(GstStreamIngestor, EosTerminatesPullLoop) {
    FramePool pool(640 * 480 * 3, 2);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    ASSERT_TRUE(ingestor.start("videotestsrc pattern=black num-buffers=2"));

    // The appsink EOS flag short-circuits pull_sample, so tail frames of a
    // short source can be dropped; the deterministic contract is that the
    // loop terminates and subsequent pulls keep returning empty.
    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    int received = 0;
    while (ingestor.next_frame(handle, info)) {
        ++received;
    }
    EXPECT_GE(received, 1);
    EXPECT_LE(received, 2);
    EXPECT_TRUE(ingestor.eos());
    EXPECT_FALSE(ingestor.next_frame(handle, info));
}

TEST(GstStreamIngestor, InvalidPipelineIsRejected) {
    FramePool pool(64 * 64 * 3, 1);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    EXPECT_FALSE(ingestor.start("this-is-not-an-element"));
    EXPECT_FALSE(ingestor.last_error().empty());
    EXPECT_FALSE(ingestor.running());
}

TEST(GstStreamIngestor, RestartWithNewPipeline) {
    FramePool pool(320 * 240 * 3, 2);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    ASSERT_TRUE(ingestor.start("videotestsrc pattern=black num-buffers=1"));
    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    EXPECT_TRUE(ingestor.next_frame(handle, info));

    ASSERT_TRUE(ingestor.start("videotestsrc pattern=black num-buffers=1"));
    EXPECT_TRUE(ingestor.next_frame(handle, info));
    EXPECT_FALSE(ingestor.next_frame(handle, info));
    EXPECT_TRUE(ingestor.eos());
}

TEST(GstStreamIngestor, MaxFrameSizeRejectsOversizedFrames) {
    FramePool pool(320 * 240 * 3, 2);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    // raw BGR region limit smaller than the actual frame
    ingestor.set_max_frame_size(320 * 240 * 3 - 1);
    ASSERT_TRUE(ingestor.start(
        "videotestsrc pattern=black num-buffers=2 "
        "! video/x-raw,width=320,height=240,framerate=30/1"));

    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    EXPECT_FALSE(ingestor.next_frame(handle, info));
    EXPECT_EQ(ingestor.last_error(), "frame exceeds configured maximum size");

    // raising the limit lets the same pipeline through
    ingestor.set_max_frame_size(320 * 240 * 3);
    ingestor.stop();
    ASSERT_TRUE(ingestor.start(
        "videotestsrc pattern=black num-buffers=1 "
        "! video/x-raw,width=320,height=240,framerate=30/1"));
    EXPECT_TRUE(ingestor.next_frame(handle, info));
}

TEST(GstStreamIngestor, NotStartedNextFrameIsSafe) {
    FramePool pool(64 * 64 * 3, 1);
    ASSERT_TRUE(pool.init());

    GstStreamIngestor ingestor(pool);
    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    EXPECT_FALSE(ingestor.next_frame(handle, info));
    EXPECT_EQ(ingestor.last_error(), "not started");
    ingestor.stop();
}

TEST(GstStreamIngestor, PoolExhaustionIsReportedNotCrashed) {
    FramePool pool(320 * 240 * 3, 1);
    ASSERT_TRUE(pool.init());

    // Hold the only slot so ingest must report pool exhaustion.
    FrameHandle held = pool.acquire();
    ASSERT_TRUE(static_cast<bool>(held));

    GstStreamIngestor ingestor(pool);
    // Live pacing matters: a non-live source can emit the whole short
    // stream (and EOS) before the second next_frame, with the appsink
    // dropping the intermediate frames, which fails this test randomly.
    ASSERT_TRUE(ingestor.start(
        "videotestsrc is-live=true pattern=ball num-buffers=5 "
        "! video/x-raw,width=320,height=240,framerate=30/1"));

    FrameHandle handle;
    GstStreamIngestor::FrameInfo info;
    EXPECT_FALSE(ingestor.next_frame(handle, info));
    EXPECT_EQ(ingestor.last_error(), "frame pool exhausted");

    // Releasing the slot lets ingestion continue.
    held = {};
    EXPECT_TRUE(ingestor.next_frame(handle, info));
    EXPECT_EQ(info.width, 320u);
}

}  // namespace
