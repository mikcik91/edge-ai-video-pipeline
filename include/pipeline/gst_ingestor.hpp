#pragma once

#include <atomic>
#include <string>

#include "pipeline/frame_pool.hpp"
#include "pipeline/gst_raii.hpp"

struct _GstElement;
struct _GstBus;
struct _GstPipeline;

namespace pipeline {

/// Pull-based GStreamer ingest: runs a gst-launch style source pipeline
/// ending in an internally appended appsink (max-buffers=1, drop=true,
/// sync=false, BGR caps). next_frame() pulls the newest sample, maps it
/// stride-safely and copies it once into a FramePool slot. No steady-state
/// heap allocations on the frame path; the ingest thread is the sole
/// producer, so frames can be published into a TripleBuffer by the caller.
///
/// Threading: next_frame() is intended for one dedicated ingest thread.
/// stop() may be called from another thread (it flips an atomic and sets
/// GST_STATE_NULL, which unblocks the pull loop), but must not race the
/// destruction of the pipeline with an in-flight next_frame(); the
/// std::stop_token integration and joined shutdown land with the
/// orchestrator.
class GstStreamIngestor {
public:
    struct FrameInfo {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::uint32_t stride = 0;  ///< source row stride in bytes
        std::uint64_t pts_ns = 0;
    };

    /// pool: slot provider; pool lifetime must cover the ingestor's.
    explicit GstStreamIngestor(FramePool& pool) noexcept;
    ~GstStreamIngestor();

    GstStreamIngestor(const GstStreamIngestor&) = delete;
    GstStreamIngestor& operator=(const GstStreamIngestor&) = delete;

    /// source_pipeline: any gst-launch fragment without a sink, e.g.
    /// "videotestsrc pattern=ball num-buffers=300" or
    /// "filesrc location=v.mp4 ! decodebin". Returns false on parse or
    /// state-change failure; last_error() has the reason.
    bool start(const std::string& source_pipeline);
    /// Transitions to GST_STATE_NULL. Safe to call repeatedly.
    void stop();

    /// Blocks (in kPullTimeoutNs ticks) until the next BGR frame is
    /// available. Returns false on EOS, pipeline error, stop() or when not
    /// started; the empty handle means "no frame". info is filled on
    /// success.
    bool next_frame(FrameHandle& out, FrameInfo& info);

    bool running() const noexcept { return appsink_ != nullptr; }
    bool eos() const noexcept { return eos_.load(std::memory_order_acquire); }
    bool failed() const noexcept { return failed_.load(std::memory_order_acquire); }

    /// Optional upper bound on the copied frame size in bytes. Frames
    /// larger than this are rejected with an error instead of being
    /// copied. Default: no bound beyond the pool slot size. Must be set
    /// before start(); the orchestrator uses it to protect the raw BGR
    /// region of the slot layout.
    void set_max_frame_size(std::size_t bytes) noexcept {
        max_frame_bytes_ = bytes;
    }
    /// Diagnostic of the most recent failure or drop; cleared after each
    /// successfully copied frame. Fatal conditions are tracked separately
    /// (eos()/next_frame() result), so a stale message never aborts pulls.
    const std::string& last_error() const noexcept { return error_; }

private:
    /// Pops EOS/error messages; wait=true blocks up to 100 ms for one.
    /// Sets eos_/failed_ accordingly; on error also transitions the
    /// pipeline to NULL so a broken stream does not keep running.
    bool drain_bus(bool wait);
    bool copy_into_slot(const gst::MappedVideoFrame& mapped,
                        FrameHandle& out, FrameInfo& info);

    FramePool& pool_;
    gst::PipelinePtr pipeline_;
    gst::ElementPtr appsink_;
    gst::BusPtr bus_;
    // error_ is written by the pull thread (and by start/stop on the
    // owning thread); no other thread reads it concurrently.
    std::string error_;
    std::size_t max_frame_bytes_ = static_cast<std::size_t>(-1);
    std::atomic<bool> eos_{false};
    std::atomic<bool> failed_{false};
    std::atomic<bool> stopping_{false};
};

}  // namespace pipeline
