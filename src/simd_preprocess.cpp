#include "pipeline/simd_preprocess.hpp"

namespace pipeline {
namespace {

constexpr float kInv255 = 1.0f / 255.0f;

}  // namespace

void bgr_to_nchw_scalar(const std::uint8_t* src, std::size_t width,
                        std::size_t height, std::size_t src_stride, float* dst) {
    const std::size_t plane = width * height;
    for (std::size_t y = 0; y < height; ++y) {
        const std::uint8_t* row = src + y * src_stride;
        float* r = dst + y * width;
        float* g = r + plane;
        float* b = g + plane;
        for (std::size_t x = 0; x < width; ++x) {
            b[x] = static_cast<float>(row[3 * x + 0]) * kInv255;
            g[x] = static_cast<float>(row[3 * x + 1]) * kInv255;
            r[x] = static_cast<float>(row[3 * x + 2]) * kInv255;
        }
    }
}

void bgr_to_nchw(const std::uint8_t* src, std::size_t width, std::size_t height,
                 std::size_t src_stride, float* dst) {
#if defined(__x86_64__) || defined(__i386__)
#if defined(PIPELINE_HAS_AVX2)
    if (__builtin_cpu_supports("avx2")) {
        bgr_to_nchw_avx2(src, width, height, src_stride, dst);
        return;
    }
#endif
#endif
    bgr_to_nchw_scalar(src, width, height, src_stride, dst);
}

}  // namespace pipeline
