#pragma once
#include <cstdint>
#include <array>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>

struct SpeedCpu {
  bool avx2, avx512, vnni, gfni, bmi1, bmi2, vbmi;
};

inline SpeedCpu speedCpu() {
  int r[4];
  __cpuid(r,0);
  if (r[0]<7) return {};
  __cpuid(r,1);
  const uint64_t os=(r[2]&(1<<27)) ? _xgetbv(0) : 0;
  __cpuidex(r,7,0);
  const auto b=uint32_t(r[1]),c=uint32_t(r[2]);
  const bool ymm=(os&6)==6, zmm=(os&0xe6)==0xe6 && (b&0xd0030000u)==0xd0030000u;
  return {ymm && bool(b&(1<<5)),zmm,zmm && bool(c&(1<<11)),ymm && bool(c&(1<<8)),
          bool(b&(1<<3)),bool(b&(1<<8)),zmm && bool(c&(1<<1))};
}

int speedDot512(const int16_t*,const int16_t*);
int speedDotVnni(const int16_t*,const int16_t*);
int64_t speedSse512(const int*,const int*,int,int,int);

inline int speedDotScalar(const int16_t* a,const int16_t* b) {
  int sum=0;
  for (int i=0;i<64;++i) sum+=a[i]*b[i];
  return sum;
}

inline int speedDotAvx2(const int16_t* a,const int16_t* b) {
  auto z=_mm256_setzero_si256();
  for (int i=0;i<64;i+=16) {
    const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+i));
    const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i));
    z=_mm256_add_epi32(z,_mm256_madd_epi16(x,y));
  }
  auto s=_mm_add_epi32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
  s=_mm_hadd_epi32(s,s); s=_mm_hadd_epi32(s,s);
  return _mm_cvtsi128_si32(s);
}

inline int64_t speedSseScalar(const int* a,const int* b,int w,int h,int stride) {
  int64_t sum=0;
  for (int j=0;j<h;++j) for (int i=0;i<w;++i) {
    const int d=a[j*stride+i]-b[j*stride+i]; sum+=d*d;
  }
  return sum;
}

inline int64_t speedSseAvx2(const int* a,const int* b,int w,int h,int stride) {
  auto v=_mm256_setzero_si256(); int64_t tail=0;
  for (int j=0;j<h;++j) {
    int i=0;
    for (;i+8<=w;i+=8) {
      const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+j*stride+i));
      const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+j*stride+i));
      const auto d=_mm256_sub_epi32(x,y);
      v=_mm256_add_epi32(v,_mm256_mullo_epi32(d,d));
    }
    for (;i<w;++i) { const int d=a[j*stride+i]-b[j*stride+i]; tail+=d*d; }
  }
  alignas(32) int z[8]; _mm256_store_si256(reinterpret_cast<__m256i*>(z),v);
  for (int s:z) tail+=s;
  return tail;
}

using SpeedDot = int (*)(const int16_t*,const int16_t*);
using SpeedSse = int64_t (*)(const int*,const int*,int,int,int);

inline SpeedDot chooseSpeedDot() {
  const auto cpu=speedCpu(); const char* arg=std::getenv("INKPLANE_SPEED_DOT");
  if (arg && !std::strcmp(arg,"scalar")) return speedDotScalar;
  if (arg && !std::strcmp(arg,"vnni") && cpu.vnni) return speedDotVnni;
  if (arg && !std::strcmp(arg,"avx512") && cpu.avx512) return speedDot512;
  if (!arg && cpu.vnni) return speedDotVnni;
  if (!arg && cpu.avx512) return speedDot512;
  return cpu.avx2 ? speedDotAvx2 : speedDotScalar;
}

inline SpeedSse chooseSpeedSse() {
  const auto cpu=speedCpu(); const char* arg=std::getenv("INKPLANE_SPEED_SSE");
  if (arg && !std::strcmp(arg,"scalar")) return speedSseScalar;
  if (arg && !std::strcmp(arg,"avx512") && cpu.avx512) return speedSse512;
  if (!arg && cpu.avx512) return speedSse512;
  return cpu.avx2 ? speedSseAvx2 : speedSseScalar;
}

// Pair adjacent input samples. Each lane produces one horizontal DCT
// coefficient; the narrow arithmetic only touches the first 10-bit pass.
using RowDct=void (*)(const int*,const int*,int*,int,int);
void horizontal512(const int*,const int*,int*,int,int);
void horizontalVnni(const int*,const int*,int*,int,int);
inline void horizontalScalar(const int* m,const int* src,int* dst,int w,int h) {
  for (int j=0;j<h;++j) for (int u=0;u<w;++u) {
    int z=0;
    for (int i=0;i<w;++i) z+=m[u*w+i]*src[j*w+i];
    dst[j*w+u]=z;
  }
}
template<int N> inline const int* pairedDct(const int* m) {
  static const auto weights=[m] {
    std::array<int,N*N/2> p{};
    for (int i=0;i<N;i+=2) for (int u=0;u<N;++u)
      p[i/2*N+u]=int((unsigned(m[u*N+i])&65535u) | (unsigned(m[u*N+i+1])<<16));
    return p;
  }();
  return weights.data();
}
inline int pair10(const int* a) {
  return int((unsigned(a[0])&65535u) | (unsigned(a[1])<<16));
}
inline void horizontal256(const int* m,const int* src,int* dst,int w,int h) {
  for (int j=0;j<h;++j) for (int u=0;u<w;u+=8) {
    auto sum=_mm256_setzero_si256();
    for (int i=0;i<w;i+=2) {
      auto x=_mm256_set1_epi32(pair10(src+j*w+i));
      auto weights=_mm256_loadu_si256((const __m256i*)(m+i/2*w+u));
      sum=_mm256_add_epi32(sum,_mm256_madd_epi16(x,weights));
    }
    _mm256_storeu_si256((__m256i*)(dst+j*w+u),sum);
  }
}
inline RowDct chooseRows() {
  const char* mode=std::getenv("INK_DCT");
  if (mode && !std::strcmp(mode,"scalar")) return horizontalScalar;
  const auto caps=speedCpu();
  if (caps.vnni && !mode) return horizontalVnni;
  if (caps.avx512 && (!mode || !std::strcmp(mode,"avx512"))) return horizontal512;
  return caps.avx2 ? horizontal256 : horizontalScalar;
}
inline const char* rowDctName() {
  auto p=chooseRows();
  return p==horizontalVnni?"vnni":p==horizontal512?"avx512":p==horizontal256?"avx2":"scalar";
}
inline void horizontalDct(const int* matrix,const int* src,int* dst,int w,int h) {
  static const RowDct compute=chooseRows();
  if (compute==horizontalScalar) return horizontalScalar(matrix,src,dst,w,h);
  const int* m=w==8 ? pairedDct<8>(matrix) : w==16 ? pairedDct<16>(matrix) : pairedDct<32>(matrix);
  if (w==8) return horizontal256(m,src,dst,w,h);
  compute(m,src,dst,w,h);
}
