  // Native 4K path: identical centre-sited bilinear interpolation. Compute
  // all horizontal sums once, round signed values only after the vertical pass.
  void restoreWide(int x,int y,int bw,int bh,const int* low,const int* pre) {
    alignas(32) int tmp[32][64];
    const int sx=64/bw,sy=64/bh,dx=2*sx,dy=2*sy;
    const auto set=[](int v){return _mm256_set1_epi32(v);};
    const auto zero=set(0);
    for(int i=0;i<64;i+=8){
      auto a=_mm256_add_epi32(set(2*i+1-sx),_mm256_setr_epi32(0,2,4,6,8,10,12,14));
      auto u=_mm256_srav_epi32(a,set(sx==2?2:sx==4?3:4));
      auto l=_mm256_max_epi32(zero,u);
      auto r=_mm256_min_epi32(set(bw-1),_mm256_add_epi32(u,set(1)));
      auto f=_mm256_and_si256(a,set(dx-1));
      for(int j=0;j<bh;++j){
        auto left=_mm256_i32gather_epi32(low+j*bw,l,4);
        auto right=_mm256_i32gather_epi32(low+j*bw,r,4);
        auto v=_mm256_add_epi32(_mm256_mullo_epi32(left,set(dx)),_mm256_mullo_epi32(f,_mm256_sub_epi32(right,left)));
        _mm256_store_si256((__m256i*)(tmp[j]+i),v);
      }
    }
    const auto shift=set((sx==2?2:sx==4?3:4)+(sy==2?2:sy==4?3:4));
    for(int j=0;j<64;++j){
      int b=2*j+1-sy,v=b<0?-1:b/dy;
      const int *a=tmp[max(0,v)],*c=tmp[min(bh-1,v+1)];
      for(int i=0;i<64;i+=8){
        auto s=_mm256_load_si256((const __m256i*)(a+i)),t=_mm256_load_si256((const __m256i*)(c+i));
        auto num=_mm256_add_epi32(_mm256_mullo_epi32(s,set(dy)),_mm256_mullo_epi32(_mm256_sub_epi32(t,s),set(b-v*dy)));
        auto bias=_mm256_add_epi32(set(dx*dy/2),_mm256_srai_epi32(num,31));
        auto val=_mm256_srav_epi32(_mm256_add_epi32(num,bias),shift);
        auto z=_mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(pre+j*64+i)),val);
        z=_mm256_min_epi32(set(mx),_mm256_max_epi32(zero,z));
        _mm256_storeu_si256((__m256i*)(rec.data()+(y+j)*W+x+i),z);
      }
    }
  }
