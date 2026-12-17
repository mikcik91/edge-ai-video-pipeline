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

}  // namespace pipeline
