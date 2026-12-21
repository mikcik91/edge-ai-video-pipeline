#include "pipeline/gst_ingestor.hpp"

#include <cstring>

#include <gst/app/gstappsink.h>

namespace pipeline {
namespace {

constexpr char kSinkName[] = "ingest_sink";
constexpr GstClockTime kPullTimeoutNs = 100 * GST_MSECOND;

}  // namespace

GstStreamIngestor::GstStreamIngestor(FramePool& pool) noexcept : pool_(pool) {}

GstStreamIngestor::~GstStreamIngestor() {
    stop();
}

bool GstStreamIngestor::start(const std::string& source_pipeline) {
    stop();

    // gst_init is refcounted and idempotent; safe for multiple ingestors.
    GError* init_err = nullptr;
    if (!gst_init_check(nullptr, nullptr, &init_err)) {
        error_ = init_err != nullptr && init_err->message != nullptr
                     ? init_err->message
                     : "gst_init_check failed";
        g_error_free(init_err);
        return false;
    }

    const std::string description =
        source_pipeline + " ! videoconvert ! video/x-raw,format=BGR ! "
        "appsink name=" + kSinkName +
        " max-buffers=1 drop=true sync=false";

    GError* err = nullptr;
    GstElement* raw = gst_parse_launch(description.c_str(), &err);
    if (err != nullptr) {
        error_ = err->message != nullptr ? err->message : "gst_parse_launch failed";
        g_error_free(err);
        return false;
    }
    if (!GST_IS_PIPELINE(raw)) {
        error_ = "pipeline description did not produce a pipeline";
        gst_object_unref(raw);
        return false;
    }
    pipeline_.reset(GST_PIPELINE(raw));
    appsink_.reset(gst_bin_get_by_name(GST_BIN(pipeline_.get()), kSinkName));
    bus_.reset(gst_element_get_bus(GST_ELEMENT(pipeline_.get())));

    if (appsink_ == nullptr) {
        error_ = "appsink missing after parse (unexpected)";
        stop();
        return false;
    }

    if (gst_element_set_state(GST_ELEMENT(pipeline_.get()), GST_STATE_PLAYING) ==
        GST_STATE_CHANGE_FAILURE) {
        error_ = "failed to set pipeline to PLAYING";
        stop();
        return false;
    }
    stopping_.store(false, std::memory_order_release);
    error_.clear();
    return true;
}

void GstStreamIngestor::stop() {
    stopping_.store(true, std::memory_order_release);
    if (pipeline_ != nullptr) {
        // NULL state unblocks a concurrent try_pull_sample on the pull
        // thread; its loop observes stopping_ and returns empty.
        gst_element_set_state(GST_ELEMENT(pipeline_.get()), GST_STATE_NULL);
    }
    appsink_.reset();
    bus_.reset();
    pipeline_.reset();
    eos_.store(false, std::memory_order_relaxed);
    failed_.store(false, std::memory_order_relaxed);
}

bool GstStreamIngestor::drain_bus(bool wait) {
    if (bus_ == nullptr) {
        return false;
    }
    const GstClockTime timeout = wait ? GST_SECOND / 10 : 0;
    for (;;) {
        GstMessage* msg = gst_bus_timed_pop_filtered(
            bus_.get(), timeout,
            static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
        if (msg == nullptr) {
            return false;
        }
        gst::MessagePtr owned(msg);
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS) {
            eos_.store(true, std::memory_order_release);
            return true;
        }
        GError* err = nullptr;
        gchar* debug = nullptr;
        gst_message_parse_error(msg, &err, &debug);
        error_ = err != nullptr && err->message != nullptr
                     ? err->message
                     : "pipeline error";
        g_error_free(err);
        g_free(debug);
        failed_.store(true, std::memory_order_release);
        // Do not leave the failed pipeline streaming in the background.
        if (pipeline_ != nullptr) {
            gst_element_set_state(GST_ELEMENT(pipeline_.get()), GST_STATE_NULL);
        }
        return true;
    }
}

bool GstStreamIngestor::copy_into_slot(const gst::MappedVideoFrame& mapped,
                                       FrameHandle& out, FrameInfo& info) {
    const std::size_t row_bytes = static_cast<std::size_t>(mapped.width()) * 3u;
    const std::size_t needed = row_bytes * mapped.height();
    if (needed > max_frame_bytes_) {
        error_ = "frame exceeds configured maximum size";
        return false;
    }
    if (needed > pool_.slot_size()) {
        error_ = "frame does not fit pool slot";
        return false;
    }

    out = pool_.acquire();
    if (!out) {
        error_ = "frame pool exhausted";
        return false;
    }

    const std::uint32_t height = mapped.height();
    const std::uint32_t stride = mapped.stride();
    auto* dst = static_cast<std::uint8_t*>(pool_.slot_memory(out.slot()));
    const auto* src = mapped.plane_data();

    if (stride == row_bytes) {
        std::memcpy(dst, src, row_bytes * height);
    } else {
        for (std::uint32_t row = 0; row < height; ++row) {
            std::memcpy(dst + row * row_bytes, src + row * stride, row_bytes);
        }
    }

    info.width = mapped.width();
    info.height = mapped.height();
    info.stride = mapped.stride();
    info.pts_ns = mapped.pts_ns();
    error_.clear();
    return true;
}

bool GstStreamIngestor::next_frame(FrameHandle& out, FrameInfo& info) {
    out = {};  // drop any previously held frame back into the pool
    if (appsink_ == nullptr) {
        error_ = "not started";
        return false;
    }
    if (eos_.load(std::memory_order_acquire) ||
        failed_.load(std::memory_order_acquire)) {
        return false;
    }

    // try_pull_sample blocks only for one timeout tick, so stop() from
    // another thread (or EOS) is observed promptly; the bus decides between
    // EOS, error and a merely empty queue.
    gst::SamplePtr sample;
    for (;;) {
        if (stopping_.load(std::memory_order_acquire)) {
            error_ = "ingestor stopped";
            return false;
        }
        sample.reset(
            gst_app_sink_try_pull_sample(GST_APP_SINK(appsink_.get()),
                                         kPullTimeoutNs));
        if (sample != nullptr) {
            break;
        }
        drain_bus(false);
        if (eos_.load(std::memory_order_acquire) ||
            failed_.load(std::memory_order_acquire)) {
            return false;
        }
    }

    const gst::MappedVideoFrame mapped(sample.get());
    if (!mapped.valid()) {
        error_ = "failed to map sample to a video frame";
        return false;
    }
    return copy_into_slot(mapped, out, info);
}

}  // namespace pipeline
