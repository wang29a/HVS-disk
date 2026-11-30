#pragma once

#include <cmath>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace hvs_update::repair_distance {
  inline float scalar(const float *a, const float *b, unsigned n) {
    double squared = 0;
    for (unsigned j = 0; j < n; ++j) {
      const double v = double(a[j]) - double(b[j]);
      squared += v * v;
    }
    return float(std::sqrt(squared));
  }

#ifdef __AVX512F__
  inline float avx512(const float *a, const float *b, unsigned n) {
    __m512d sums[2] = {_mm512_setzero_pd(), _mm512_setzero_pd()};
    unsigned j = 0;
    for (; n - j >= 16; j += 16) {
      for (unsigned lane = 0; lane < 2; ++lane) {
        const auto x = _mm512_cvtps_pd(_mm256_loadu_ps(a + j + 8 * lane));
        const auto y = _mm512_cvtps_pd(_mm256_loadu_ps(b + j + 8 * lane));
        const auto d = _mm512_sub_pd(x, y);
        sums[lane] = _mm512_add_pd(sums[lane], _mm512_mul_pd(d, d));
      }
    }
    double squared = _mm512_reduce_add_pd(_mm512_add_pd(sums[0], sums[1]));
    for (; j < n; ++j) {
      const double d = double(a[j]) - double(b[j]);
      squared += d * d;
    }
    return float(std::sqrt(squared));
  }
#endif
}  // namespace hvs_update::repair_distance
