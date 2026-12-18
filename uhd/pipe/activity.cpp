#include "activity.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>

// Match the project's Q24 BT.709 matrix, 8-bit clipping before the 2x2
// chroma average, and final 8-to-10-bit lift. RGBX has no alpha semantics.
void splitRgb(const uint8_t* rgba, int w, int h, uint8_t* native) {
  const int cw=(w+1)/2, ch=(h+1)/2;
  auto put = [&](size_t pos,int v) {
    native[2*pos]=uint8_t(v<<2); native[2*pos+1]=uint8_t(v>>6);
  };
  for (int y=0; y<h; y+=2) for (int x=0; x<w; x+=2) {
    int sumU=0, sumV=0;
    for (int j=0; j<2; ++j) for (int i=0; i<2; ++i) {
      size_t pos=size_t(std::min(y+j,h-1))*w+std::min(x+i,w-1);
      auto p=rgba+4*pos;
      int r=p[0], g=p[1], b=p[2];
      uint32_t yy=(3566836u*r+11999065u*g+1211315u*b+8388608u)>>24;
      auto chroma=[](int s) { return std::min(255,128+(s>>24)+int((uint32_t(s)&0xffffff)>=8388608)); };
      sumU+=chroma(-1922201*r-6466407*g+8388608*b);
      sumV+=chroma(8388608*r-7619421*g-769187*b);
      put(pos,yy);
    }
    size_t uv=size_t(w)*h+size_t(y/2)*cw+x/2;
    put(uv,(sumU+2)/4); put(uv+size_t(cw)*ch,(sumV+2)/4);
  }
}

void Activity::unpack(const void* readback, uint8_t* native) {
  auto src=static_cast<const uint8_t*>(readback);
  std::memcpy(data.data(),src,data.size()*sizeof(Cell));
  if (!first.empty()) std::memcpy(first.data(),src+fineOffset(native!=nullptr),lineBytes());
  else if (!fine.empty()) std::memcpy(fine.data(),src+fineOffset(native!=nullptr),fine.size()*sizeof(FinePair));
  if (!native) return;
  for (int i=0; i<3; ++i) {
    const auto& p=planes[i];
    auto from=src+size_t(4)*rasterWord[i];
    auto to=native+size_t(2)*p.sample;
    if ((p.width&1)==0) std::memcpy(to,from,size_t(2)*p.width*p.height);
    else for (uint32_t j=0; j<p.height; ++j)
      std::memcpy(to+size_t(2)*j*p.width, from+size_t(2)*j*(p.width+1), 2*p.width);
  }
}

// 8x8 cell. Both the 4-neighbour filter and the two-level line use dyadic
// weights. All reductions, including SAD * 128, fit exactly in FP32.
static Cell analyzeCell(const uint8_t* src, int w, int h, int x, int y) {
  alignas(32) float pixels[8][8];
  __m256 sum = _mm256_setzero_ps(), top = sum;
  __m256 low = _mm256_set1_ps(65535.f), high = sum;
  for (int j = 0; j < 8; ++j) {
    const auto* row = src + 2 * (size_t(std::min(y + j, h - 1)) * w + x);
    uint16_t edge[8];
    if (x + 8 > w) {
      std::memcpy(edge, row, 2 * (w - x));
      std::fill(edge + (w - x), edge + 8, edge[w - x - 1]);
      row = reinterpret_cast<const uint8_t*>(edge);
    }
    auto v = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row))));
    _mm256_store_ps(pixels[j], v);
    sum = _mm256_add_ps(sum, v);
    if (j == 3) top = sum;
    low = _mm256_min_ps(low, v);
    high = _mm256_max_ps(high, v);
  }
  const auto halfSum = [](__m128 v) {
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_hadd_ps(v, v));
  };
  const auto total = [&](const __m256 v) {
    return halfSum(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
  };
  const float all = total(sum), left = halfSum(_mm256_castps256_ps128(sum)), upper = total(top);
  const bool vertical = std::abs(all - 2 * left) >= std::abs(all - 2 * upper);
  const float a = (vertical ? left : upper) / 32, b = all / 32 - a;
  alignas(32) static const float coverage[8] = {0,0,0,.25f,.75f,1,1,1};
  const auto absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  auto noise = _mm256_setzero_ps(), improvement = noise;
  for (int j = 0; j < 8; ++j) {
    auto c = _mm256_load_ps(pixels[j]);
    auto l = _mm256_permutevar8x32_ps(c, _mm256_setr_epi32(0,0,1,2,3,4,5,6));
    auto r = _mm256_permutevar8x32_ps(c, _mm256_setr_epi32(1,2,3,4,5,6,7,7));
    auto ud = _mm256_add_ps(_mm256_load_ps(pixels[std::max(0,j-1)]), _mm256_load_ps(pixels[std::min(7,j+1)]));
    auto smooth = _mm256_mul_ps(_mm256_add_ps(ud, _mm256_add_ps(l,r)), _mm256_set1_ps(.25f));
    noise = _mm256_add_ps(noise, _mm256_and_ps(absMask, _mm256_sub_ps(c, smooth)));
    auto f = vertical ? _mm256_load_ps(coverage) : _mm256_set1_ps(coverage[j]);
    auto line = _mm256_add_ps(_mm256_set1_ps(a), _mm256_mul_ps(f, _mm256_set1_ps(b-a)));
    auto dcError = _mm256_and_ps(absMask, _mm256_sub_ps(c, _mm256_set1_ps(all / 64)));
    auto lineError = _mm256_and_ps(absMask, _mm256_sub_ps(c, line));
    improvement = _mm256_add_ps(improvement, _mm256_sub_ps(dcError, lineError));
  }
  alignas(32) float lows[8], highs[8];
  _mm256_store_ps(lows, low);
  _mm256_store_ps(highs, high);
  const uint32_t lo = uint32_t(*std::min_element(lows, lows + 8)), hi = uint32_t(*std::max_element(highs, highs + 8));
  return {lo | (hi << 16), uint32_t(total(noise) / 64) | (uint32_t(std::max(0.f, total(improvement)) / 64) << 16)};
}

void analyzeCpu(const uint8_t* source, Activity& out) {
  for (auto p : out.planes)
    for (uint32_t y = 0; y < p.rows(); ++y) for (uint32_t x = 0; x < p.cols(); ++x)
      out.data[p.cell + y * p.cols() + x] = analyzeCell(source + size_t(p.sample) * 2, p.width, p.height, x*8, y*8);
}

// floor((abs(s) + 8192*q)/(16384*q)) == floor(((abs(s)>>13)+q)/(2*q)).
// At 10 bits the reduced numerator is below 2^23, so correctly rounded
// float division cannot cross an integer boundary. Preserve ties away from 0.
void quantizeDct10(const int* sums, const int* steps, int* levels, int count, bool wide) {
  if (wide) { quantizeDct512(sums, steps, levels, count); return; }
  for (int i = 0; i < count; i += 8) {
    auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums + i));
    auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(steps + i));
    auto n = _mm256_add_epi32(_mm256_srli_epi32(_mm256_abs_epi32(a), 13), q);
    auto ratio = _mm256_div_ps(_mm256_cvtepi32_ps(n), _mm256_cvtepi32_ps(_mm256_add_epi32(q,q)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(levels + i), _mm256_sign_epi32(_mm256_cvttps_epi32(ratio), a));
  }
}
