// Experimental AVX2 dots for PCC's 32-element GPU activation groups.
// K weights retain their GGUF layout. FP32 reduction order differs from CUDA.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace {
struct alignas(32) Group {
    int8_t q[32];
    float scale;
    int sum;
};

inline float half_at(const uint8_t *ptr) {
    uint16_t v;
    std::memcpy(&v, ptr, sizeof v);
    return _cvtsh_ss(v);
}

inline __m256i read32(const void *p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }

inline __m256i dot4(__m256i w, __m256i x) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x);
#else
    // The unsigned weights are at most 63, so the int16 pair sums cannot saturate.
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
#endif
}

inline int total4(__m128i x) {
    x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 0xb1)));
}

template <int type> float row_dot(const uint8_t *w, const Group *x, int blocks) {
    constexpr int bytes = type == 12 ? 144 : type == 13 ? 176 : 210;
    float result = 0;
    for (int i = 0; i < blocks; ++i, w += bytes, x += 8) {
        float acc = 0, min_acc = 0;
        const auto *sc = w + 4;
        const auto lo4 = _mm256_set1_epi8(15);
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            const auto in = read32(x[j].q);
            if constexpr (type == 14) {
                const int part = j % 4;
                auto low = read32(w + 64 * (j / 4) + 32 * (part % 2));
                auto high = read32(w + 128 + 32 * (j / 4));
                if (part >= 2)
                    low = _mm256_srli_epi16(low, 4);
                high = _mm256_slli_epi16(_mm256_srli_epi16(high, 2 * part), 4);
                const auto bits = _mm256_or_si256(_mm256_and_si256(low, lo4),
                                                  _mm256_and_si256(high, _mm256_set1_epi8(48)));
                auto signed_w = _mm256_sub_epi8(bits, _mm256_set1_epi8(32));
                auto dots = dot4(_mm256_abs_epi8(signed_w), _mm256_sign_epi8(in, signed_w));
                const auto *scale = reinterpret_cast<const int8_t *>(w + 192 + 2 * j);
                int dot = scale[0] * total4(_mm256_castsi256_si128(dots)) +
                          scale[1] * total4(_mm256_extracti128_si256(dots, 1));
                acc += x[j].scale * dot;
            } else {
                auto low = read32(w + (type == 12 ? 16 : 48) + 32 * (j / 2));
                if (j % 2)
                    low = _mm256_srli_epi16(low, 4);
                auto bits = _mm256_and_si256(low, lo4);
                if constexpr (type == 13) {
                    auto hi = _mm256_slli_epi16(_mm256_srli_epi16(read32(w + 16), j), 4);
                    bits = _mm256_or_si256(bits, _mm256_and_si256(hi, _mm256_set1_epi8(16)));
                }
                const auto dots = dot4(bits, in);
                int dot = total4(
                    _mm_add_epi32(_mm256_castsi256_si128(dots), _mm256_extracti128_si256(dots, 1)));
                int mul = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                int sub = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                acc += x[j].scale * (dot * mul);
                min_acc += x[j].scale * (x[j].sum * sub);
            }
        }
        if constexpr (type == 14)
            result += half_at(w + 208) * acc;
        else
            result += half_at(w) * acc - half_at(w + 2) * min_acc;
    }
    return result;
}
} // namespace

extern "C" int q81_many(int type, int cols, int rows, const uint8_t *w, const float *x, float *y,
                        const int32_t *indices, int inputs) {
    const int experts = indices ? 8 : 1;
    if (inputs != 1 && inputs != experts)
        return -1;
    for (int i = 0; indices && i < experts; ++i)
        if (indices[i] < 0 || indices[i] >= 256)
            return -1;
    if (type < 12 || type > 14 || cols <= 0 || cols % 256 || rows <= 0)
        return -1;
    thread_local std::vector<Group> groups;
    groups.resize(inputs * (cols / 32));
    for (int j = 0; j < inputs * (cols / 32); ++j, x += 32) {
        auto &g = groups[j];
        float peak = 0;
        for (int i = 0; i < 32; ++i)
            peak = std::max(peak, std::fabs(x[i]));
        float d = peak / 127.f;
        g.scale = _cvtsh_ss(_cvtss_sh(d, 0));
        if (!std::isfinite(g.scale))
            return -2;
        g.sum = 0;
        for (int i = 0; i < 32; ++i) {
            if (!std::isfinite(x[i]))
                return -2;
            g.q[i] = d == 0 ? 0 : int(std::round(x[i] / d));
            g.sum += g.q[i];
        }
    }
    int blocks = cols / 256;
    const Group *activations = groups.data();
    size_t stride = size_t(blocks) * (type == 12 ? 144 : type == 13 ? 176 : 210);
#pragma omp parallel for schedule(static) if (rows >= 128)
    for (int i = 0; i < rows * experts; ++i) {
        const int expert = indices ? i / rows : 0;
        const auto *row = w + stride * (indices ? indices[expert] * rows + i % rows : i);
        const auto *a = activations + (inputs == 1 ? 0 : expert * blocks * 8);
        y[i] = type == 12   ? row_dot<12>(row, a, blocks)
               : type == 13 ? row_dot<13>(row, a, blocks)
                            : row_dot<14>(row, a, blocks);
    }
    return 0;
}

extern "C" int q81_product(int type, int cols, int rows, const uint8_t *w, const float *x, float *y) {
    return q81_many(type, cols, rows, w, x, y, nullptr, 1);
}
