  // Encoder-only. The GPU already optimizes coarse geometry against raw SSE;
  // this adds narrow Q3 positions around its retained finalists and tries the
  // top distinct refits with the real reconstructed chroma or luma anchors.
  std::array<StepGeom,4> refineSteps(int x,int y,int bw,int bh,int dc,
                                    const std::array<StepGeom,4>& seeds) const {
    std::array<StepGeom,4> out{};
    const I n=bw*bh;
    I sum=0;
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) sum+=src[size_t(y+j)*W+x+i];
    for (int k=0;k<4;++k) {
      const auto g=seeds[k];
      if (!g.valid) continue;
      const int len=g.axis ? bh : bw, other=g.axis ? bw : bh;
      I best=INT64_MAX;
      auto trial=[&](int a,int slope,int span) {
        if ((a==g.a && slope==g.slope && span==g.span) || a < -8*len || a > 8*(len+other) ||
            abs(slope)>8 || (g.band && (span<4 || span>8*other))) return;
        StepGeom p=g; p.a=a; p.slope=slope; p.span=span;
        int f[256]; I sf=0,sff=0,sfy=0;
        for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
          const int w=stepWeight(p,p.axis ? j : i,p.axis ? i : j);
          f[j*bw+i]=w;
          sf+=w; sff+=I(w)*w; sfy+=I(w)*src[size_t(y+j)*W+x+i];
        }
        const I det=n*sff-sf*sf;
        if (det<n*512) return;
        const I cv=n*sfy-sf*sum, den=n*det;
        const auto clipFit=[&](I m) {return rnd(min(I(mx)*den,max(I(0),m)),den);};
        const auto anchor=stepAnchors(x,y,bw,bh,dc,p);
        p.l0=stepLevel(clipFit(sum*det-cv*sf),anchor[0]);
        p.l1=stepLevel(clipFit(sum*det+cv*(256*n-sf)),anchor[1]);
        const int c0=anchor[0]+p.l0*stepQuant(), c1=anchor[1]+p.l1*stepQuant();
        if (c0==c1) return;
        I error=0;
        for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
          const int v=f[j*bw+i];
          const I e=src[size_t(y+j)*W+x+i]-((256-v)*c0+v*c1+128)/256;
          error+=e*e;
        }
        if (error < best) { best=error; out[k]=p; }
      };
      for (int d : {-2,-1,1,2}) trial(g.a+d,g.slope,g.span);
      for (int d : {-1,1}) {
        trial(g.a-rnd(d*(len-1),2),g.slope+d,g.span);
        if (g.band) trial(g.a-d,g.slope,g.span+2*d);
      }
    }
    return out;
  }
