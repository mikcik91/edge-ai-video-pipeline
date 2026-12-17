#include "pipeline/simd_preprocess.hpp"

#include <immintrin.h>

namespace pipeline {
namespace {

constexpr float kInv255 = 1.0f / 255.0f;

// Byte positions of one channel inside 4 packed BGR pixels (12 bytes):
// B at 0,3,6,9 / G at 1,4,7,10 / R at 2,5,8,11; -1 zeroes the rest.
const __m128i kShuffleB = _mm_setr_epi8(0, 3, 6, 9, -1, -1, -1, -1, -1, -1, -1,
                                        -1, -1, -1, -1, -1);
const __m128i kShuffleG = _mm_setr_epi8(1, 4, 7, 10, -1, -1, -1, -1, -1, -1, -1,
                                        -1, -1, -1, -1, -1);
const __m128i kShuffleR = _mm_setr_epi8(2, 5, 8, 11, -1, -1, -1, -1, -1, -1, -1,
                                        -1, -1, -1, -1, -1);

inline __m128 four_u8_to_ps(__m128i bytes12) {
    // widen 4 zero-based channel bytes to dwords, then floats * 1/255
    const __m256i wide = _mm256_cvtepu8_epi32(bytes12);
    return _mm256_castps256_ps128(
        _mm256_mul_ps(_mm256_cvtepi32_ps(wide), _mm256_set1_ps(kInv255)));
}

}  // namespace

void bgr_to_nchw_avx2(const std::uint8_t* src, std::size_t width,
                      std::size_t height, std::size_t src_stride, float* dst) {
    const std::size_t plane = width * height;
    const std::size_t kGroup = 4;

    for (std::size_t y = 0; y < height; ++y) {
        const std::uint8_t* row = src + y * src_stride;
        // bytes from `row` to the very end of the image (for safe 16B loads)
        const std::size_t row_tail = (height - y - 1) * src_stride + width * 3;
        float* r = dst + y * width;
        float* g = r + plane;
        float* b = g + plane;

        std::size_t x = 0;
        for (; x + kGroup <= width; x += kGroup) {
            __m128i v;
            if (3 * x + 16 <= row_tail) {
                // full load; the bytes past the 12 used ones are masked out
                v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 3 * x));
            } else {
                // last group of the image: stage the 12 remaining bytes so
                // the vector load never reads past the buffer
                alignas(16) std::uint8_t staged[16] = {0};
                for (std::size_t i = 0; i < 12; ++i) {
                    staged[i] = row[3 * x + i];
                }
                v = _mm_load_si128(reinterpret_cast<const __m128i*>(staged));
            }
            _mm_storeu_ps(r + x, four_u8_to_ps(_mm_shuffle_epi8(v, kShuffleR)));
            _mm_storeu_ps(g + x, four_u8_to_ps(_mm_shuffle_epi8(v, kShuffleG)));
            _mm_storeu_ps(b + x, four_u8_to_ps(_mm_shuffle_epi8(v, kShuffleB)));
        }
        for (; x < width; ++x) {
            b[x] = static_cast<float>(row[3 * x + 0]) * kInv255;
            g[x] = static_cast<float>(row[3 * x + 1]) * kInv255;
            r[x] = static_cast<float>(row[3 * x + 2]) * kInv255;
        }
    }
}

}  // namespace pipeline
