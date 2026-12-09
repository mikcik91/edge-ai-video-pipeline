#pragma once

#include <cstddef>
#include <cstdint>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <memory>

namespace pipeline {
namespace gst {

// Stateless deleters for raw GLib/GStreamer pointers.
struct ObjectDeleter {
    template <typename T>
    void operator()(T* p) const noexcept {
        if (p != nullptr) {
            gst_object_unref(GST_OBJECT(p));
        }
    }
};
struct SampleDeleter {
    void operator()(GstSample* p) const noexcept {
        if (p != nullptr) {
            gst_sample_unref(p);
        }
    }
};
struct CapsDeleter {
    void operator()(GstCaps* p) const noexcept {
        if (p != nullptr) {
            gst_caps_unref(p);
        }
    }
};
struct MessageDeleter {
    void operator()(GstMessage* p) const noexcept {
        if (p != nullptr) {
            gst_message_unref(p);
        }
    }
};

using ElementPtr = std::unique_ptr<GstElement, ObjectDeleter>;
using PipelinePtr = std::unique_ptr<GstPipeline, ObjectDeleter>;
using BusPtr = std::unique_ptr<GstBus, ObjectDeleter>;
using SamplePtr = std::unique_ptr<GstSample, SampleDeleter>;
// Borrowed, not owned: gst_sample_get_caps returns a sample-owned caps
// pointer that must not be unref'd, so it is used as a raw pointer only.
using CapsPtr = std::unique_ptr<GstCaps, CapsDeleter>;
using MessagePtr = std::unique_ptr<GstMessage, MessageDeleter>;

/// RAII guard for gst_video_frame_map. Exposes the mapped frame geometry
/// and raw plane bytes; the caller copies row-by-row when
/// stride != width * 3 (GStreamer rows may be padded).
class MappedVideoFrame {
public:
    MappedVideoFrame() = default;

    /// Maps the sample's buffer for reading; invalid on failure.
    explicit MappedVideoFrame(GstSample* sample) noexcept {
        if (sample == nullptr) {
            return;
        }
        GstBuffer* buffer = gst_sample_get_buffer(sample);
        GstCaps* caps = gst_sample_get_caps(sample);
        if (buffer == nullptr || caps == nullptr) {
            return;
        }
        if (!gst_video_info_from_caps(&info_, caps)) {
            return;
        }
        if (!gst_video_frame_map(&frame_, &info_, buffer, GST_MAP_READ)) {
            return;
        }
        mapped_ = true;
        pts_ns_ = GST_BUFFER_PTS(buffer);
    }

    MappedVideoFrame(const MappedVideoFrame&) = delete;
    MappedVideoFrame& operator=(const MappedVideoFrame&) = delete;

    ~MappedVideoFrame() {
        if (mapped_) {
            gst_video_frame_unmap(&frame_);
        }
    }

    bool valid() const noexcept { return mapped_; }
    std::uint32_t width() const noexcept { return info_.width; }
    std::uint32_t height() const noexcept { return info_.height; }
    /// Row stride in bytes (may exceed width * 3).
    std::uint32_t stride() const noexcept { return info_.stride[0]; }
    std::uint64_t pts_ns() const noexcept { return pts_ns_; }

    /// First plane bytes; valid() must be true.
    const std::uint8_t* plane_data() const noexcept {
        return static_cast<const std::uint8_t*>(frame_.data[0]);
    }
    std::size_t plane_size() const noexcept {
        return static_cast<std::size_t>(stride()) * info_.height;
    }

private:
    GstVideoInfo info_{};
    GstVideoFrame frame_{};
    bool mapped_ = false;
    std::uint64_t pts_ns_ = 0;
};

}  // namespace gst
}  // namespace pipeline
