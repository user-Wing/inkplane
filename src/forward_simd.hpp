#pragma once
#include <immintrin.h>

// The frozen 4-point DCT has rows (64,64,64,64), (84,35,-35,-84),
// (64,-64,-64,64), (35,-84,84,-35). Each lane carries one column.
inline void forward4x4(const int* input, int* out) {
  __m128i row[4];
  for (int i=0; i<4; ++i) row[i]=_mm_loadu_si128(reinterpret_cast<const __m128i*>(input+4*i));
  for (int pass=0; pass<2; ++pass) {
    auto sum0=_mm_add_epi32(row[0],row[3]), sum1=_mm_add_epi32(row[1],row[2]);
    auto diff0=_mm_sub_epi32(row[0],row[3]), diff1=_mm_sub_epi32(row[1],row[2]);
    auto c84=_mm_set1_epi32(84), c35=_mm_set1_epi32(35);
    auto r0=_mm_slli_epi32(_mm_add_epi32(sum0,sum1),6);
    auto r2=_mm_slli_epi32(_mm_sub_epi32(sum0,sum1),6);
    auto r1=_mm_add_epi32(_mm_mullo_epi32(diff0,c84),_mm_mullo_epi32(diff1,c35));
    auto r3=_mm_sub_epi32(_mm_mullo_epi32(diff0,c35),_mm_mullo_epi32(diff1,c84));
    auto a=_mm_unpacklo_epi32(r0,r1), b=_mm_unpackhi_epi32(r0,r1);
    auto c=_mm_unpacklo_epi32(r2,r3), d=_mm_unpackhi_epi32(r2,r3);
    row[0]=_mm_unpacklo_epi64(a,c); row[1]=_mm_unpackhi_epi64(a,c);
    row[2]=_mm_unpacklo_epi64(b,d); row[3]=_mm_unpackhi_epi64(b,d);
  }
  for (int i=0; i<4; ++i) _mm_storeu_si128(reinterpret_cast<__m128i*>(out+4*i),row[i]);
}

inline void verticalDct8(const int* matrix, const int* src, int w, int h, int* out) {
  for (int x=0; x<w; x+=8) {
    __m256i even[16], odd[16];
    for (int j=0; j<h/2; ++j) {
      auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j*w+x));
      auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+(h-1-j)*w+x));
      even[j]=_mm256_add_epi32(a,b); odd[j]=_mm256_sub_epi32(a,b);
    }
    for (int v=0; v<h; ++v) {
      const auto* row=(v&1) ? odd : even;
      auto sum=_mm256_setzero_si256();
      for (int j=0; j<h/2; ++j)
        sum=_mm256_add_epi32(sum,_mm256_mullo_epi32(row[j],_mm256_set1_epi32(matrix[v*h+j])));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+v*w+x),sum);
    }
  }
}
