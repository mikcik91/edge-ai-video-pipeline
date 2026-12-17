#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "zero_alloc_counter.hpp"

#include "pipeline/simd_preprocess.hpp"

namespace {

using pipeline::bgr_to_nchw;
using pipeline::bgr_to_nchw_avx2;
using pipeline::bgr_to_nchw_scalar;

// Deterministic pseudo-random BGR image with a padded row stride.
std::vector<std::uint8_t> make_image(std::size_t width, std::size_t height,
                                     std::size_t stride) {
    std::vector<std::uint8_t> img(stride * height, 0xAB);  // padding marker
    std::uint32_t seed = 12345;
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                seed = seed * 1664525u + 1013904223u;
                img[y * stride + 3 * x + c] =
                    static_cast<std::uint8_t>(seed >> 24);
            }
        }
    }
    return img;
}

void expect_equal(const float* a, const float* b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_NEAR(a[i], b[i], 1e-5f) << "index " << i;
    }
}

TEST(BgrToNchw, ScalarMatchesHandComputedLayout) {
    // 2x1 image: pixel 0 = BGR(0, 128, 255), pixel 1 = BGR(10, 20, 30)
    const std::uint8_t img[6] = {0, 128, 255, 10, 20, 30};
    float dst[6] = {};
    bgr_to_nchw_scalar(img, 2, 1, 6, dst);

    EXPECT_FLOAT_EQ(dst[0], 255.0f / 255.0f);  // R plane
    EXPECT_FLOAT_EQ(dst[1], 30.0f / 255.0f);
    EXPECT_FLOAT_EQ(dst[2], 128.0f / 255.0f);  // G plane
    EXPECT_FLOAT_EQ(dst[3], 20.0f / 255.0f);
    EXPECT_FLOAT_EQ(dst[4], 0.0f / 255.0f);  // B plane
    EXPECT_FLOAT_EQ(dst[5], 10.0f / 255.0f);
}

TEST(BgrToNchw, ScalarSkipsStridePadding) {
    // rows of 3 pixels padded to 16 bytes; padding is 0xAA and must not
    // leak into the output
    const std::uint8_t img[32] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA};
    float dst[18] = {};
    bgr_to_nchw_scalar(img, 3, 2, 16, dst);

    EXPECT_FLOAT_EQ(dst[0], 3.0f / 255.0f);  // row 0 R
    EXPECT_FLOAT_EQ(dst[2], 9.0f / 255.0f);
    EXPECT_FLOAT_EQ(dst[3], 13.0f / 255.0f);  // row 1 R
    EXPECT_FLOAT_EQ(dst[12], 1.0f / 255.0f);  // row 0 B
    EXPECT_FLOAT_EQ(dst[14], 7.0f / 255.0f);
}

TEST(BgrToNchw, Avx2MatchesScalarOnAwkwardWidths) {
#if defined(PIPELINE_HAS_AVX2)
    if (!__builtin_cpu_supports("avx2")) {
        GTEST_SKIP() << "CPU without AVX2";
    }
    // widths around every kernel boundary: 1..5, 7, 8, 16, 17, 31..33,
    // a large one, and heights that force the staged-tail path (3*w not
    // a multiple of 16 near the last row)
    const std::size_t widths[] = {1, 2, 3, 4, 5, 7, 8, 16, 17, 31, 32, 33, 640};
    const std::size_t heights[] = {1, 2, 3, 5, 17};
    for (std::size_t w : widths) {
        for (std::size_t h : heights) {
            const std::size_t stride = 3 * w + (w % 7);  // padded, varying
            const auto img = make_image(w, h, stride);
            std::vector<float> scalar(3 * w * h), avx(3 * w * h);
            bgr_to_nchw_scalar(img.data(), w, h, stride, scalar.data());
            bgr_to_nchw_avx2(img.data(), w, h, stride, avx.data());
            expect_equal(scalar.data(), avx.data(), scalar.size());
        }
    }
#else
    GTEST_SKIP() << "built without AVX2 kernel";
#endif
}

TEST(BgrToNchw, DispatchMatchesScalar) {
    const std::size_t w = 37, h = 23;
    const std::size_t stride = 3 * w + 5;
    const auto img = make_image(w, h, stride);
    std::vector<float> scalar(3 * w * h), dispatched(3 * w * h);
    bgr_to_nchw_scalar(img.data(), w, h, stride, scalar.data());
    bgr_to_nchw(img.data(), w, h, stride, dispatched.data());
    expect_equal(scalar.data(), dispatched.data(), scalar.size());
}

TEST(BgrToNchw, KernelDoesNotAllocate) {
    const std::size_t w = 640, h = 480;
    const auto img = make_image(w, h, 3 * w);
    std::vector<float> dst(3 * w * h);

    t_alloc_count = 0;  // warmup (may grow dst's buffer)
    bgr_to_nchw(img.data(), w, h, 3 * w, dst.data());
    bgr_to_nchw_scalar(img.data(), w, h, 3 * w, dst.data());
#if defined(PIPELINE_HAS_AVX2)
    if (__builtin_cpu_supports("avx2")) {
        bgr_to_nchw_avx2(img.data(), w, h, 3 * w, dst.data());
    }
#endif

    t_alloc_count = 0;  // steady state
    for (int i = 0; i < 10; ++i) {
        bgr_to_nchw(img.data(), w, h, 3 * w, dst.data());
    }
    EXPECT_EQ(t_alloc_count, 0u);
}

}  // namespace
