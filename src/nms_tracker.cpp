#include "pipeline/nms_tracker.hpp"

#include <algorithm>

namespace pipeline {

float box_iou(const Detection& a, const Detection& b) noexcept {
    const float ax2 = a.x + a.w;
    const float ay2 = a.y + a.h;
    const float bx2 = b.x + b.w;
    const float by2 = b.y + b.h;
    const float ix = std::max(0.0f, std::min(ax2, bx2) - std::max(a.x, b.x));
    const float iy = std::max(0.0f, std::min(ay2, by2) - std::max(a.y, b.y));
    const float inter = ix * iy;
    const float uni = a.w * a.h + b.w * b.h - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

std::size_t fast_nms(const Detection* dets, std::size_t count,
                     Detection* out, float iou_threshold) noexcept {
    if (count > kMaxCandidates) {
        count = kMaxCandidates;
    }
    // sort into a local scratch so the input is never modified and any
    // input/output overlap is safe
    Detection sorted[kMaxCandidates];
    for (std::size_t i = 0; i < count; ++i) {
        sorted[i] = dets[i];
    }
    // insertion sort by confidence descending (small fixed arrays)
    for (std::size_t i = 1; i < count; ++i) {
        const Detection key = sorted[i];
        std::size_t j = i;
        while (j > 0 && sorted[j - 1].confidence < key.confidence) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = key;
    }

    std::size_t kept = 0;
    for (std::size_t i = 0; i < count && kept < kMaxDetections; ++i) {
        bool suppressed = false;
        for (std::size_t j = 0; j < kept; ++j) {
            if (out[j].class_id == sorted[i].class_id &&
                box_iou(out[j], sorted[i]) >= iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            out[kept++] = sorted[i];
        }
    }
    return kept;
}

std::size_t decode_yolov8_output(const float* output, std::size_t channels,
                                 std::size_t anchors, float conf_threshold,
                                 Detection* out) noexcept {
    if (channels < 5) {
        return 0;
    }
    const std::size_t num_classes = channels - 4;
    std::size_t n = 0;
    for (std::size_t a = 0; a < anchors; ++a) {
        std::size_t best_class = 0;
        float best_score = output[4 * anchors + a];
        for (std::size_t c = 1; c < num_classes; ++c) {
            const float s = output[(4 + c) * anchors + a];
            if (s > best_score) {
                best_score = s;
                best_class = c;
            }
        }
        if (best_score < conf_threshold) {
            continue;
        }
        const float cx = output[0 * anchors + a];
        const float cy = output[1 * anchors + a];
        const float w = output[2 * anchors + a];
        const float h = output[3 * anchors + a];
        Detection d;
        d.x = cx - w / 2.0f;
        d.y = cy - h / 2.0f;
        d.w = w;
        d.h = h;
        d.confidence = best_score;
        d.class_id = static_cast<std::uint16_t>(best_class);
        // insert into the confidence-sorted top-k array, evicting the
        // worst candidate when full
        std::size_t pos = 0;
        while (pos < n && out[pos].confidence >= d.confidence) {
            ++pos;
        }
        if (n < kMaxCandidates) {
            for (std::size_t j = n; j > pos; --j) {
                out[j] = out[j - 1];
            }
            out[pos] = d;
            ++n;
        } else if (pos < kMaxCandidates) {
            for (std::size_t j = kMaxCandidates - 1; j > pos; --j) {
                out[j] = out[j - 1];
            }
            out[pos] = d;
        }
    }
    return n;
}

IoUTracker::IoUTracker(int ttl, float iou_threshold) noexcept
    : ttl_(ttl), iou_threshold_(iou_threshold) {}

void IoUTracker::update(Detection* dets, std::size_t count) noexcept {
    std::array<bool, kMaxTracks> matched{};
    for (std::size_t i = 0; i < count; ++i) {
        Detection& d = dets[i];
        std::size_t best = kMaxTracks;
        float best_iou = iou_threshold_;
        for (std::size_t t = 0; t < track_count_; ++t) {
            if (matched[t] || tracks_[t].class_id != d.class_id) {
                continue;
            }
            Detection box;
            box.x = tracks_[t].x;
            box.y = tracks_[t].y;
            box.w = tracks_[t].w;
            box.h = tracks_[t].h;
            const float iou = box_iou(box, d);
            if (iou >= best_iou) {
                best_iou = iou;
                best = t;
            }
        }
        if (best < kMaxTracks) {
            matched[best] = true;
            Track& t = tracks_[best];
            t.x = d.x;
            t.y = d.y;
            t.w = d.w;
            t.h = d.h;
            t.confidence = d.confidence;
            t.age = 0;
            ++t.hits;
            d.track_id = t.id;
        } else if (track_count_ < kMaxTracks) {
            Track& t = tracks_[track_count_];
            t.id = next_id_++;
            t.x = d.x;
            t.y = d.y;
            t.w = d.w;
            t.h = d.h;
            t.confidence = d.confidence;
            t.class_id = d.class_id;
            t.age = 0;
            t.hits = 1;
            d.track_id = t.id;
            matched[track_count_] = true;
            ++track_count_;
        } else {
            d.track_id = 0;
        }
    }
    // age unmatched tracks; expire the ones past TTL
    std::size_t t = 0;
    while (t < track_count_) {
        if (!matched[t]) {
            ++tracks_[t].age;
            if (tracks_[t].age > ttl_) {
                tracks_[t] = tracks_[track_count_ - 1];
                matched[t] = matched[track_count_ - 1];
                --track_count_;
                continue;
            }
        }
        ++t;
    }
}

}  // namespace pipeline
