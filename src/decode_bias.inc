// Store the signed score above the low byte (observation count). The 16
// Counts 254 and 255 give the same shift, so SIMD can saturate at 255.
// The offsets belong to disjoint ranges, so updating all lanes at once is exact.
template<int width, bool enc>
__forceinline int spatialBit(jpeg::Range<enc>& rc, int* t, const int* ctx, int value) {
  auto decode = [&](int sum) {
    rc.prob[0] = uint16_t(jpeg::odds.p[512 + clamp((sum+512)>>10,-512,512)]);
    return rc.bit(0,value);
  };
  if constexpr (width == cpu::avx512) {
    auto index = _mm512_loadu_si512(ctx);
    auto z = _mm512_i32gather_epi32(index,t,4);
    auto score = _mm512_srai_epi32(z,8);
    auto n = _mm512_and_si512(z,_mm512_set1_epi32(255));
    auto shift = _mm512_sub_epi32(_mm512_set1_epi32(31),
        _mm512_lzcnt_epi32(_mm512_add_epi32(n,_mm512_set1_epi32(8))));
    int v = decode(_mm512_reduce_add_epi32(score));
    auto err = _mm512_set1_epi32((v<<16)-rc.prob[0]);
    score = _mm512_add_epi32(score,_mm512_srav_epi32(err,shift));
    score = _mm512_min_epi32(_mm512_max_epi32(score,_mm512_set1_epi32(-524288)),_mm512_set1_epi32(524288));
    n = _mm512_adds_epu8(n,_mm512_set1_epi32(1));
    _mm512_i32scatter_epi32(t,index,_mm512_or_si512(_mm512_slli_epi32(score,8),n),4);
    return v;
  } else if constexpr (width == cpu::avx2) {
    auto a = _mm256_i32gather_epi32(t,_mm256_loadu_si256((const __m256i*)ctx),4);
    auto b = _mm256_i32gather_epi32(t,_mm256_loadu_si256((const __m256i*)(ctx+8)),4);
    auto sum = _mm256_add_epi32(_mm256_srai_epi32(a,8),_mm256_srai_epi32(b,8));
    auto s = _mm_add_epi32(_mm256_castsi256_si128(sum),_mm256_extracti128_si256(sum,1));
    s = _mm_add_epi32(s,_mm_srli_si128(s,8));
    int v = decode(_mm_cvtsi128_si32(_mm_add_epi32(s,_mm_srli_si128(s,4))));
    auto update = [&](int i, __m256i z) {
      auto n = _mm256_and_si256(z,_mm256_set1_epi32(255));
      // 8..262 is exactly representable. The exponent is floor(log2).
      auto bits = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_add_epi32(n,_mm256_set1_epi32(8))));
      auto shift = _mm256_sub_epi32(_mm256_srli_epi32(bits,23),_mm256_set1_epi32(127));
      auto err = _mm256_set1_epi32((v<<16)-rc.prob[0]);
      auto score = _mm256_add_epi32(_mm256_srai_epi32(z,8),_mm256_srav_epi32(err,shift));
      score = _mm256_min_epi32(_mm256_max_epi32(score,_mm256_set1_epi32(-524288)),_mm256_set1_epi32(524288));
      n = _mm256_adds_epu8(n,_mm256_set1_epi32(1));
      alignas(32) int states[8];
      _mm256_store_si256((__m256i*)states,_mm256_or_si256(_mm256_slli_epi32(score,8),n));
      for(int j=0;j<8;++j) t[ctx[i+j]]=states[j];
    };
    update(0,a);
    update(8,b);
    return v;
  } else {
    int sum=0;
    for(int i=0;i<16;++i) sum+=t[ctx[i]]>>8;
    int v=decode(sum), err=(v<<16)-rc.prob[0];
    for(int i=0;i<16;++i) {
      int& z=t[ctx[i]];
      int n=z&255;
      int score=clamp((z>>8)+(err>>logFloor(8+n)),-524288,524288);
      z=score*256+min(n+1,254);
    }
    return v;
  }
}
