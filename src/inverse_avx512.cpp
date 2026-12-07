#include "inverse_avx512.hpp"
#include <immintrin.h>

static __m512i roundInverse(__m512i value) {
  const auto bias = _mm512_add_epi32(_mm512_set1_epi32(64), _mm512_srai_epi32(value, 31));
  return _mm512_srai_epi32(_mm512_add_epi32(value, bias), 7);
}

void inverseDctAvx512(int bw, int bh, const int* co, int* out,
                     const int* vertical, const int* horizontal,
                     const int* rows, int rowCount, const int* columns, int columnCount) {
  for (int j = 0; j < bh; ++j) {
    int temp[32];
    for (int u = 0; u < bw; u += 16) {
      auto sum = _mm512_setzero_si512();
      for (int k = 0; k < rowCount; ++k) {
        const int v = rows[k];
        const auto values = _mm512_loadu_si512(co + v * bw + u);
        sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(values, _mm512_set1_epi32(vertical[j * bh + v])));
      }
      _mm512_storeu_si512(temp + u, roundInverse(sum));
    }
    for (int i = 0; i < bw; i += 16) {
      auto sum = _mm512_setzero_si512();
      for (int k = 0; k < columnCount; ++k) {
        const int u = columns[k];
        const auto weights = _mm512_loadu_si512(horizontal + u * bw + i);
        sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(weights, _mm512_set1_epi32(temp[u])));
      }
      _mm512_storeu_si512(out + j * bw + i, roundInverse(sum));
    }
  }
}

int residualSseAvx512(int bw, int bh, int stride, int maxValue,
                      const int* source, const int* prediction, const int* residual) {
  auto squares = _mm512_setzero_si512();
  const auto zero = _mm512_setzero_si512(), limit = _mm512_set1_epi32(maxValue);
  for (int j = 0; j < bh; ++j) for (int i = 0; i < bw; i += 16) {
    const int k = j * bw + i;
    auto value = _mm512_add_epi32(_mm512_loadu_si512(prediction + k), _mm512_loadu_si512(residual + k));
    value = _mm512_min_epi32(limit, _mm512_max_epi32(zero, value));
    const auto d = _mm512_sub_epi32(value, _mm512_loadu_si512(source + j * stride + i));
    squares = _mm512_add_epi32(squares, _mm512_mullo_epi32(d, d));
  }
  return _mm512_reduce_add_epi32(squares);
}
