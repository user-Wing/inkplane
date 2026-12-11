#include "activity.hpp"
#include <immintrin.h>

void quantizeDct512(const int* sums, const int* steps, int* levels, int count) {
  for (int i = 0; i < count; i += 16) {
    auto a = _mm512_loadu_si512(sums + i), q = _mm512_loadu_si512(steps + i);
    auto n = _mm512_add_epi32(_mm512_srli_epi32(_mm512_abs_epi32(a), 13), q);
    auto ratio = _mm512_div_ps(_mm512_cvtepi32_ps(n), _mm512_cvtepi32_ps(_mm512_add_epi32(q,q)));
    auto m = _mm512_cvttps_epi32(ratio);
    _mm512_storeu_si512(levels + i, _mm512_mask_sub_epi32(m, _mm512_cmplt_epi32_mask(a, _mm512_setzero_si512()),
                                                           _mm512_setzero_si512(), m));
  }
}

#include "speed_kernels.hpp"
#include "speed_kernels512.inc"
