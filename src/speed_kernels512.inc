int speedDot512(const int16_t* a,const int16_t* b) {
  auto x=_mm512_madd_epi16(_mm512_loadu_si512(a),_mm512_loadu_si512(b));
  auto y=_mm512_madd_epi16(_mm512_loadu_si512(a+32),_mm512_loadu_si512(b+32));
  return _mm512_reduce_add_epi32(_mm512_add_epi32(x,y));
}

int speedDotVnni(const int16_t* a,const int16_t* b) {
  auto x=_mm512_dpwssd_epi32(_mm512_setzero_si512(),_mm512_loadu_si512(a),_mm512_loadu_si512(b));
  auto y=_mm512_dpwssd_epi32(x,_mm512_loadu_si512(a+32),_mm512_loadu_si512(b+32));
  return _mm512_reduce_add_epi32(y);
}

int64_t speedSse512(const int* a,const int* b,int w,int h,int stride) {
  if (w<16) return speedSseAvx2(a,b,w,h,stride);
  auto v=_mm512_setzero_si512(); int64_t tail=0;
  for (int j=0;j<h;++j) {
    int i=0;
    for (;i+16<=w;i+=16) {
      const auto d=_mm512_sub_epi32(_mm512_loadu_si512(a+j*stride+i),_mm512_loadu_si512(b+j*stride+i));
      v=_mm512_add_epi32(v,_mm512_mullo_epi32(d,d));
    }
    for (;i<w;++i) { const int d=a[j*stride+i]-b[j*stride+i]; tail+=d*d; }
  }
  alignas(64) int z[16]; _mm512_store_si512(z,v);
  for (int s:z) tail+=s;
  return tail;
}
