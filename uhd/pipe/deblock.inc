// Decoder-visible geometry: all outer seams, and opt-in actual internal leaf
// edges. Use immutable pixels within a direction; the two directions are
// processed in fixed order. Neither pass feeds intra/IBC references or CfL.
static bool boundaryFilterOn(int exp) { return (exp & (X_TILE | X_DEBLOCK))!=0; }
static void reduceEdges(uint8_t* raw,int w,int h,const vector<Job>& jobs,int q,int exp,int workers,vector<int16_t>* scratch=nullptr) {
  if (!boundaryFilterOn(exp)) return;
  const int len=w*h;
  // No sample changes until every edge of the current axis has contributed.
  const auto pixel=[&](int i) {return readSample(raw,i);};
  vector<const Job*> luma;
  for (const auto& job:jobs) if (!job.component) luma.push_back(&job);
  vector<int16_t> localDelta;
  auto& delta=scratch?*scratch:localDelta;
  delta.assign(len,0);
  const int threads=len>=1024*1024 ? workers : 1;
  for (int axis=0;axis<2;++axis) {
    const int step=axis?w:1, along=axis?1:w;
    const auto edge=[&](int x,int y,bool tile) {
      const int z=axis?y:x, end=axis?h:w;
      if (z<3 || z+2>=end) return;
      const int pos=y*w+x,p=pixel(pos-step),r=pixel(pos);
      const int p1=pixel(pos-2*step),p2=pixel(pos-3*step),r1=pixel(pos+step),r2=pixel(pos+2*step);
      const int gap=r-p, d0=p-p1,d1=r1-r;
      const int local=max({abs(d0),abs(d1),abs(p1-p2),abs(r2-r1)});
      const int limit=tile ? clamp(q/2+16,24,79) : clamp(q/4+9,16,43);
      const int d=gap-rnd(d0+d1,2);
      if (abs(gap)>limit || local>limit*2/3 || abs(d)<3 || abs(d)<local) return;
      // Strong variation along the edge suggests real texture crossing it.
      const int t=axis?x:y, width=axis?w:h;
      const int ag=t>0 ? pixel(pos-along)-pixel(pos-step-along) : gap;
      const int bg=t+1<width ? pixel(pos+along)-pixel(pos-step+along) : gap;
      if (!tile && abs(ag-bg)>limit/2) return;
      const int z0=tile ? rnd(3*d,8) : rnd(d,4);
      delta[pos-step]+=int16_t(z0); delta[pos]-=int16_t(z0);
      if (tile || local<limit/3) {
        const int z1=rnd(z0,2);
        delta[pos-2*step]+=int16_t(z1); delta[pos+step]-=int16_t(z1);
        if (tile) { const int z2=rnd(z0,4); delta[pos-3*step]+=int16_t(z2); delta[pos+2*step]-=int16_t(z2); }
      }
    };
    const auto visit=[&](const Job& job) {
      const auto r=job.rect;
      if ((exp & X_TILE) && (axis?r.y:r.x)>0) {
        if (axis) for (int i=r.x;i<r.x+r.w;++i) edge(i,r.y,true);
        else for (int j=r.y;j<r.y+r.h;++j) edge(r.x,j,true);
      }
      if (exp & X_DEBLOCK) {
        const int stride=job.edgeW;
        for (int j=0;j<r.h;j+=4) for (int i=0;i<r.w;i+=4) {
          const int flag=job.edges.at((j/4)*stride+i/4);
          if (!(flag&(axis?10:5)) || !(axis?j:i)) continue;
          const int n=min(4,axis?r.w-i:r.h-j);
          for (int l=0;l<n;++l) edge(r.x+i+(axis?l:0),r.y+j+(axis?0:l),false);
        }
      }
    };
    // Internal taps reach two pixels from a 4-pixel aligned edge, so
    // separate tiles never share deltas. Seam taps cross tile boundaries.
    restoreRows(int(luma.size()),exp & X_TILE ? 1 : threads,[&](int first,int last) {
      for (int k=first;k<last;++k) visit(*luma[k]);
    });
    restoreRows(len,threads,[&](int first,int last) {
      int i=first;
      const auto zero=_mm256_setzero_si256(),hi=_mm256_set1_epi16(1023);
      for (;i+16<=last;i+=16) {
        auto* d=reinterpret_cast<__m256i*>(delta.data()+i);
        const auto v=_mm256_loadu_si256(d);
        if (_mm256_testz_si256(v,v)) continue;
        auto* dst=reinterpret_cast<__m256i*>(raw+2*i);
        const auto p=_mm256_adds_epi16(_mm256_loadu_si256(dst),v);
        _mm256_storeu_si256(dst,_mm256_min_epi16(hi,_mm256_max_epi16(p,zero)));
        if (!axis) _mm256_storeu_si256(d,zero);
      }
      for (;i<last;++i) if (delta[i]) {
        const int p=clamp(pixel(i)+delta[i],0,1023);
        raw[2*i]=uint8_t(p); raw[2*i+1]=uint8_t(p>>8);
        if (!axis) delta[i]=0;
      }
    });
  }
}

static void reduceEdges(V& raw,int w,int h,const vector<Job>& jobs,int q,int exp,int workers) {
  reduceEdges(raw.data(),w,h,jobs,q,exp,workers);
}
