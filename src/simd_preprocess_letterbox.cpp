#include "pipeline/simd_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pipeline {
namespace {

// Bilinear sample of a BGR image at a fractional source coordinate,
// half-pixel-center aligned, clamped at the borders.
inline void sample_bilinear(const std::uint8_t* src, std::size_t w,
                            std::size_t h, std::size_t stride, double sx,
                            double sy, std::uint8_t* out) noexcept {
    if (sx < 0) {
        sx = 0;
    }
    if (sy < 0) {
        sy = 0;
    }
    const double max_x = static_cast<double>(w - 1);
    const double max_y = static_cast<double>(h - 1);
    if (sx > max_x) {
        sx = max_x;
    }
    if (sy > max_y) {
        sy = max_y;
    }
    const std::size_t x0 = static_cast<std::size_t>(sx);
    const std::size_t y0 = static_cast<std::size_t>(sy);
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const double fx = sx - static_cast<double>(x0);
    const double fy = sy - static_cast<double>(y0);

    const std::uint8_t* p00 = src + y0 * stride + x0 * 3;
    const std::uint8_t* p10 = src + y0 * stride + x1 * 3;
    const std::uint8_t* p01 = src + y1 * stride + x0 * 3;
    const std::uint8_t* p11 = src + y1 * stride + x1 * 3;
    for (std::size_t c = 0; c < 3; ++c) {
        const double top = p00[c] * (1.0 - fx) + p10[c] * fx;
        const double bottom = p01[c] * (1.0 - fx) + p11[c] * fx;
        out[c] = static_cast<std::uint8_t>(top * (1.0 - fy) + bottom * fy + 0.5);
    }
}

}  // namespace

Letterbox::Letterbox(std::size_t dst_w, std::size_t dst_h,
                     std::uint8_t pad_value)
    : dst_w_(dst_w), dst_h_(dst_h), pad_value_(pad_value) {}

LetterboxGeometry Letterbox::geometry(std::size_t src_w,
                                      std::size_t src_h) const noexcept {
    LetterboxGeometry g;
    if (src_w == 0 || src_h == 0) {
        return g;
    }
    const double scale = std::min(static_cast<double>(dst_w_) / src_w,
                                  static_cast<double>(dst_h_) / src_h);
    g.scale = static_cast<float>(scale);
    // rounded like the YOLO letterbox standard, clamped to the target
    g.scaled_w = std::min<std::size_t>(
        static_cast<std::size_t>(std::llround(src_w * scale)), dst_w_);
    g.scaled_h = std::min<std::size_t>(
        static_cast<std::size_t>(std::llround(src_h * scale)), dst_h_);
    g.pad_left = (dst_w_ - g.scaled_w) / 2;
    g.pad_top = (dst_h_ - g.scaled_h) / 2;
    return g;
}

void Letterbox::apply(const std::uint8_t* src, std::size_t src_w,
                      std::size_t src_h, std::size_t src_stride,
                      std::uint8_t* dst) const {
    // constant gray padding everywhere, then bilinear-resize into the
    // centered content rectangle
    std::memset(dst, pad_value_, dst_w_ * dst_h_ * 3);

    const LetterboxGeometry g = geometry(src_w, src_h);
    if (g.scaled_w == 0 || g.scaled_h == 0) {
        return;
    }
    // map with the same double scale the geometry was computed from
    const double scale = std::min(static_cast<double>(dst_w_) / src_w,
                                  static_cast<double>(dst_h_) / src_h);

    for (std::size_t dy = 0; dy < g.scaled_h; ++dy) {
        // half-pixel-center mapping from dst to src coordinates
        const double sy =
            (static_cast<double>(dy) + 0.5) / scale - 0.5;
        std::uint8_t* dst_row =
            dst + (dy + g.pad_top) * dst_w_ * 3 + g.pad_left * 3;
        for (std::size_t dx = 0; dx < g.scaled_w; ++dx) {
            const double sx =
                (static_cast<double>(dx) + 0.5) / scale - 0.5;
            sample_bilinear(src, src_w, src_h, src_stride, sx, sy, dst_row);
            dst_row += 3;
        }
    }
}

}  // namespace pipeline
