  struct IbcAffine { int gain=256, offset=0; };
  IbcAffine ibcModel(int x,int y,int bw,int bh,IbcPick a) const {
    if (a.dc<2) return {256,ibcBias(x,y,bw,bh,a)};
    // BAWP-inspired bounded Q8 fit to matched causal edges. No least-squares
    // coefficients or source-pixel statistics are included in the syntax.
    I n=0,s=0,t=0,ss=0,st=0;
    const int rx=x+a.dx,ry=y+a.dy;
    auto sample=[&](int b,int c) { ++n; s+=b; t+=c; ss+=I(b)*b; st+=I(b)*c; };
    for (int i=0;i<bw && y && ry;++i) {
      if (modeMap[mapIdx(W,rx+i,ry-1)]!=0xFF && modeMap[mapIdx(W,x+i,y-1)]!=0xFF)
        sample(ref(rx+i,ry-1),ref(x+i,y-1));
    }
    for (int j=0;j<bh && x && rx;++j) {
      if (modeMap[mapIdx(W,rx-1,ry+j)]!=0xFF && modeMap[mapIdx(W,x-1,y+j)]!=0xFF)
        sample(ref(rx-1,ry+j),ref(x-1,y+j));
    }
    if (n<4) return {256,ibcBias(x,y,bw,bh,a)};
    const I var=n*ss-s*s;
    if (var<n*n*16) return {256,ibcBias(x,y,bw,bh,a)};
    const int gain=clampi(rnd(256*(n*st-s*t),var),176,336);
    return {gain,clampi(rnd(256*t-gain*s,n*256),-4*q,4*q)};
  }
  int ibcValue(IbcAffine p,int x,int y) const {
    return clampi(rnd(I(p.gain)*ref(x,y),256)+p.offset,0,mx);
  }
