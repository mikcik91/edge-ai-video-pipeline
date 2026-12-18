#pragma once

#include <cstddef>
#include <cstdint>

namespace pipeline {

/// Converts interleaved uint8 BGR pixels into planar float32 RGB scaled to
/// [0, 1] — the NCHW input layout of YOLOv8: three contiguous width*height
/// planes (R, G, B) starting at `dst`.
///
/// src_stride is the source row stride in bytes (>= 3 * width, padding is
/// ignored). dst must hold 3 * width * height floats. No allocation.
void bgr_to_nchw_scalar(const std::uint8_t* src, std::size_t width,
                        std::size_t height, std::size_t src_stride, float* dst);

#if defined(PIPELINE_HAS_AVX2)
/// AVX2 kernel producing the same values as the scalar version.
/// Only safe to call on CPUs with AVX2; see bgr_to_nchw() for dispatch.
void bgr_to_nchw_avx2(const std::uint8_t* src, std::size_t width,
                      std::size_t height, std::size_t src_stride, float* dst);
#endif

/// Runtime dispatch to the fastest kernel this CPU supports.
void bgr_to_nchw(const std::uint8_t* src, std::size_t width, std::size_t height,
                 std::size_t src_stride, float* dst);

/// Placement of the scaled source inside the letterbox target.
struct LetterboxGeometry {
    float scale = 1.0f;
    std::size_t pad_left = 0;
    std::size_t pad_top = 0;
    std::size_t scaled_w = 0;
    std::size_t scaled_h = 0;
};

/// Aspect-ratio-preserving resize into a fixed-size BGR buffer (the YOLOv8
/// 640x640 slot scratch). Padding uses a constant gray (YOLO standard 114).
/// Hand-rolled bilinear sampling — no external dependencies, no heap use.
class Letterbox {
public:
    Letterbox(std::size_t dst_w, std::size_t dst_h, std::uint8_t pad_value = 114);

    LetterboxGeometry geometry(std::size_t src_w, std::size_t src_h) const noexcept;

    /// src must have src_stride >= 3 * src_w (padding rows are ignored).
    /// dst must hold dst_w * dst_h * 3 bytes (stride = dst_w * 3).
    void apply(const std::uint8_t* src, std::size_t src_w, std::size_t src_h,
               std::size_t src_stride, std::uint8_t* dst) const;

private:
    std::size_t dst_w_;
    std::size_t dst_h_;
    std::uint8_t pad_value_;
};

}  // namespace pipeline
