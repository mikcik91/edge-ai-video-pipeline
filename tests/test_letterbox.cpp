#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "zero_alloc_counter.hpp"

#include "pipeline/simd_preprocess.hpp"

namespace {

using pipeline::Letterbox;
using pipeline::LetterboxGeometry;

TEST(LetterboxGeometry, SquareSourceHasNoPadding) {
    const Letterbox box(640, 640);
    const auto g = box.geometry(640, 640);
    EXPECT_FLOAT_EQ(g.scale, 1.0f);
    EXPECT_EQ(g.pad_left, 0u);
    EXPECT_EQ(g.pad_top, 0u);
    EXPECT_EQ(g.scaled_w, 640u);
    EXPECT_EQ(g.scaled_h, 640u);
}

TEST(LetterboxGeometry, WideSourcePadsVertically) {
    const Letterbox box(640, 640);
    const auto g = box.geometry(1280, 640);
    EXPECT_FLOAT_EQ(g.scale, 0.5f);
    EXPECT_EQ(g.scaled_w, 640u);
    EXPECT_EQ(g.scaled_h, 320u);
    EXPECT_EQ(g.pad_top, 160u);
    EXPECT_EQ(g.pad_left, 0u);
}

TEST(LetterboxGeometry, TallSourcePadsHorizontally) {
    const Letterbox box(640, 640);
    const auto g = box.geometry(320, 640);
    EXPECT_FLOAT_EQ(g.scale, 1.0f);
    EXPECT_EQ(g.scaled_w, 320u);
    EXPECT_EQ(g.pad_left, 160u);
}

TEST(Letterbox, SameSizeApplyCopiesExactly) {
    // 4x2 source, 4x2 target: pure copy, no padding, no scaling artifacts
    const std::uint8_t src[4 * 2 * 3] = {
        10, 20, 30,  40, 50, 60,  70, 80, 90,  100, 110, 120,
        130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240};
    std::vector<std::uint8_t> dst(4 * 2 * 3, 0);
    const Letterbox box(4, 2);
    box.apply(src, 4, 2, 12, dst.data());
    for (std::size_t i = 0; i < dst.size(); ++i) {
        ASSERT_EQ(dst[i], src[i]) << "byte " << i;
    }
}

TEST(Letterbox, PaddingIsConstantGray114) {
    // 2x2 source into 4x2 target: scale 1, centered 2x2 content with one
    // padding column on each side, rest 114
    const std::uint8_t src[2 * 2 * 3] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<std::uint8_t> dst(4 * 2 * 3, 0);
    const Letterbox box(4, 2);
    box.apply(src, 2, 2, 6, dst.data());

    const auto pixel = [&](std::size_t x, std::size_t y) {
        return dst.data() + (y * 4 + x) * 3;
    };
    for (std::size_t y = 0; y < 2; ++y) {
        const auto* p = pixel(0, y);
        EXPECT_EQ(p[0], 114u) << "left pad, row " << y;
        EXPECT_EQ(p[1], 114u);
        EXPECT_EQ(p[2], 114u);
        const auto* q = pixel(3, y);
        EXPECT_EQ(q[0], 114u) << "right pad, row " << y;
        EXPECT_EQ(q[1], 114u);
        EXPECT_EQ(q[2], 114u);
    }
    // exact source content lands in the center
    EXPECT_EQ(pixel(1, 0)[0], 1u);
    EXPECT_EQ(pixel(1, 0)[1], 2u);
    EXPECT_EQ(pixel(1, 0)[2], 3u);
    EXPECT_EQ(pixel(2, 1)[0], 10u);
    EXPECT_EQ(pixel(2, 1)[1], 11u);
    EXPECT_EQ(pixel(2, 1)[2], 12u);
}

TEST(Letterbox, StridePaddingIsIgnored) {
    // 3-wide rows padded to 16 bytes; output must equal the tight copy
    const std::size_t w = 3, h = 2;
    std::vector<std::uint8_t> src(16 * h, 0xAA);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w * 3; ++x) {
            src[y * 16 + x] = static_cast<std::uint8_t>(y * 9 + x + 1);
        }
    }
    std::vector<std::uint8_t> dst(w * h * 3, 0);
    const Letterbox box(w, h);
    box.apply(src.data(), w, h, 16, dst.data());
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w * 3; ++x) {
            ASSERT_EQ(dst[y * w * 3 + x], src[y * 16 + x]);
        }
    }
}

TEST(Letterbox, DownscaleKeepsAspectRatioAndGeometryConsistent) {
    // 640x360 into 640x640: scale 1.0 vertically fits, horizontal padded
    const Letterbox box(640, 640);
    const auto g = box.geometry(640, 360);
    EXPECT_FLOAT_EQ(g.scale, 1.0f);
    EXPECT_EQ(g.scaled_h, 360u);
    EXPECT_EQ(g.pad_top, 140u);

    std::vector<std::uint8_t> src(640 * 360 * 3, 7);
    std::vector<std::uint8_t> dst(640 * 640 * 3, 0);
    box.apply(src.data(), 640, 360, 640 * 3, dst.data());
    // top pad row is gray, first content row is source color
    EXPECT_EQ(dst[0], 114u);
    EXPECT_EQ(dst[140u * 640u * 3u], 7u);
    EXPECT_EQ(dst[(140u + 359u) * 640u * 3u], 7u);
    EXPECT_EQ(dst[(140u + 360u) * 640u * 3u], 114u);
}

TEST(Letterbox, UpscaleMapsCenterCorrectly) {
    // 100x100 into 200x200: scale 2, no padding; a solid marker block in
    // the source center must survive bilinear blending at the target center
    const std::size_t sw = 100, dw = 200;
    std::vector<std::uint8_t> src(sw * sw * 3, 0);
    const std::uint8_t marker = 200;
    for (std::size_t y = 48; y <= 52; ++y) {
        for (std::size_t x = 48; x <= 52; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                src[(y * sw + x) * 3 + c] = marker;
            }
        }
    }
    std::vector<std::uint8_t> dst(dw * dw * 3, 0);
    const Letterbox box(dw, dw);
    box.apply(src.data(), sw, sw, sw * 3, dst.data());

    const auto* center = dst.data() + (100 * dw + 100) * 3;
    EXPECT_EQ(center[0], marker);
    EXPECT_EQ(center[1], marker);
    EXPECT_EQ(center[2], marker);
    // corner is a clamped bilinear sample of source corner (0,0,0)
    EXPECT_EQ(dst[0], 0u);
}

TEST(Letterbox, DownscaleWithPaddedStride) {
    // 40x20 source (stride padded to 256) into 20x20: scale 0.5, no
    // padding; output must not depend on the stride padding bytes
    const std::size_t sw = 40, sh = 20, stride = 256;
    std::vector<std::uint8_t> src(stride * sh, 0xEE);
    for (std::size_t y = 0; y < sh; ++y) {
        for (std::size_t x = 0; x < sw * 3; ++x) {
            src[y * stride + x] = static_cast<std::uint8_t>((y * 7 + x) % 251);
        }
    }
    std::vector<std::uint8_t> dst(20 * 20 * 3, 0);
    const Letterbox box(20, 20);
    box.apply(src.data(), sw, sh, stride, dst.data());

    // solid-color corner check: source pixel (2,2) maps into the content
    // band at dst (1,6) (content rows are 5..14, scale 0.5); the dst value
    // is a bilinear blend of the gradient around it, so allow slop
    const auto* srcpx = src.data() + 2 * stride + 2 * 3;
    const auto* dstpx = dst.data() + (6 * 20 + 1) * 3;
    for (std::size_t c = 0; c < 3; ++c) {
        ASSERT_NEAR(dstpx[c], srcpx[c], 8) << "channel " << c;
    }
    // no padding bytes leaked (0xEE would show up as 238)
    for (std::size_t i = 0; i < dst.size(); ++i) {
        ASSERT_NE(dst[i], 0xEEu);
    }
}

TEST(Letterbox, ApplyDoesNotAllocate) {
    const std::size_t sw = 1280, sh = 720;
    std::vector<std::uint8_t> src(sw * sh * 3, 9);
    std::vector<std::uint8_t> dst(640 * 640 * 3);
    const Letterbox box(640, 640);

    t_alloc_count = 0;  // warmup
    box.apply(src.data(), sw, sh, sw * 3, dst.data());

    t_alloc_count = 0;  // steady state
    for (int i = 0; i < 10; ++i) {
        box.apply(src.data(), sw, sh, sw * 3, dst.data());
    }
    EXPECT_EQ(t_alloc_count, 0u);
}

}  // namespace
