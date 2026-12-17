#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "zero_alloc_counter.hpp"

#include "pipeline/quality_motion_gate.hpp"

namespace {

using pipeline::QualityMotionGate;

struct GateFixture {
    std::size_t w = 64, h = 48;
    std::vector<std::uint8_t> gray, prev_gray;

    GateFixture() : gray(w * h), prev_gray(w * h) {}

    QualityMotionGate make(int k_skip) {
        return QualityMotionGate(gray.data(), prev_gray.data(), w, h, w * 3,
                                 k_skip);
    }

    // solid BGR color frame
    std::vector<std::uint8_t> solid(std::uint8_t b, std::uint8_t g,
                                    std::uint8_t r) const {
        std::vector<std::uint8_t> f(w * h * 3);
        for (std::size_t i = 0; i < w * h; ++i) {
            f[3 * i] = b;
            f[3 * i + 1] = g;
            f[3 * i + 2] = r;
        }
        return f;
    }
};

TEST(QualityMotionGate, FlatFrameHasZeroBlurScore) {
    GateFixture fx;
    auto gate = fx.make(3);
    const auto frame = fx.solid(50, 100, 150);
    const auto res = gate.evaluate(frame.data());
    EXPECT_FLOAT_EQ(res.blur_score, 0.0f);
}

TEST(QualityMotionGate, CheckerFrameHasHighBlurScore) {
    GateFixture fx;
    auto gate = fx.make(3);
    // black/white checkerboard: maximal 4-neighbor Laplacian response
    std::vector<std::uint8_t> frame(fx.w * fx.h * 3);
    for (std::size_t y = 0; y < fx.h; ++y) {
        for (std::size_t x = 0; x < fx.w; ++x) {
            const std::uint8_t v = ((x + y) % 2) != 0 ? 255 : 0;
            frame[3 * (y * fx.w + x)] = v;
            frame[3 * (y * fx.w + x) + 1] = v;
            frame[3 * (y * fx.w + x) + 2] = v;
        }
    }
    const auto res = gate.evaluate(frame.data());
    EXPECT_GT(res.blur_score, 100.0f);
}

TEST(QualityMotionGate, FirstFrameReportsMotionAndNoSkip) {
    GateFixture fx;
    auto gate = fx.make(1);  // skip after 1 static frame
    const auto frame = fx.solid(10, 20, 30);
    const auto res = gate.evaluate(frame.data());
    EXPECT_FALSE(res.has_prev);
    EXPECT_FLOAT_EQ(res.motion_energy, 1.0f);
    EXPECT_FALSE(res.motion_skipped);
}

TEST(QualityMotionGate, IdenticalFramesAreStatic) {
    GateFixture fx;
    auto gate = fx.make(2);
    const auto frame = fx.solid(10, 20, 30);
    gate.evaluate(frame.data());
    const auto r2 = gate.evaluate(frame.data());
    const auto r3 = gate.evaluate(frame.data());
    EXPECT_TRUE(r2.has_prev);
    EXPECT_FLOAT_EQ(r2.motion_energy, 0.0f);
    EXPECT_FALSE(r2.motion_skipped);  // streak = 1 < 2
    EXPECT_TRUE(r3.motion_skipped);   // streak = 2 >= 2
}

TEST(QualityMotionGate, MotionResetsStaticStreak) {
    GateFixture fx;
    auto gate = fx.make(2);
    const auto a = fx.solid(10, 20, 30);
    const auto b = fx.solid(200, 100, 50);
    gate.evaluate(a.data());
    EXPECT_FALSE(gate.evaluate(a.data()).motion_skipped);  // streak 1
    EXPECT_TRUE(gate.evaluate(a.data()).motion_skipped);   // streak 2
    // big jump resets the streak
    EXPECT_FALSE(gate.evaluate(b.data()).motion_skipped);  // streak 0
    EXPECT_FALSE(gate.evaluate(b.data()).motion_skipped);  // streak 1
    EXPECT_TRUE(gate.evaluate(b.data()).motion_skipped);   // streak 2
}

TEST(QualityMotionGate, ShiftedPatternYieldsMotionEnergy) {
    GateFixture fx;
    auto gate = fx.make(3);
    std::vector<std::uint8_t> frame(fx.w * fx.h * 3, 0);
    std::vector<std::uint8_t> shifted(fx.w * fx.h * 3, 0);
    // bright block on dark background, moved by 4 pixels between frames
    for (std::size_t y = 10; y < 20; ++y) {
        for (std::size_t x = 10; x < 20; ++x) {
            frame[3 * (y * fx.w + x) + 1] = 255;
        }
        for (std::size_t x = 14; x < 24; ++x) {
            shifted[3 * (y * fx.w + x) + 1] = 255;
        }
    }
    gate.evaluate(frame.data());
    const auto res = gate.evaluate(shifted.data());
    EXPECT_GT(res.motion_energy, 0.01f);
    EXPECT_FALSE(res.motion_skipped);
}

TEST(QualityMotionGate, LaplacianVarianceOfGradientIsFinite) {
    // smooth diagonal gradient: low but well-defined variance, interior only
    std::vector<std::uint8_t> gray(16 * 16);
    for (std::size_t y = 0; y < 16; ++y) {
        for (std::size_t x = 0; x < 16; ++x) {
            gray[y * 16 + x] = static_cast<std::uint8_t>(x * 16 + y);
        }
    }
    const float v = QualityMotionGate::laplacian_variance(gray.data(), 16, 16, 16);
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GE(v, 0.0f);
}

TEST(QualityMotionGate, TinyImageDoesNotCrash) {
    const std::uint8_t gray[4] = {1, 2, 3, 4};
    EXPECT_FLOAT_EQ(
        QualityMotionGate::laplacian_variance(gray, 2, 2, 2), 0.0f);
}

TEST(QualityMotionGate, EvaluateDoesNotAllocate) {
    GateFixture fx;
    auto gate = fx.make(3);
    auto frame = fx.solid(1, 2, 3);

    t_alloc_count = 0;  // warmup
    gate.evaluate(frame.data());
    gate.evaluate(frame.data());

    t_alloc_count = 0;  // steady state
    for (int i = 0; i < 10; ++i) {
        gate.evaluate(frame.data());
    }
    EXPECT_EQ(t_alloc_count, 0u);
}

}  // namespace
