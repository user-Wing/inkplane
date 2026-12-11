  // Read-only syntax transcode: a shared context with a causal specialist.
  // Context collisions simply fall back to the shared estimator. No fitting on
  // the source, no probability tables transmitted, no checkpointed RD trials.
  struct Specialist { uint32_t key=0; uint16_t prob=2048, seen=0; int16_t bias=0; };
  int richMode=0, tailBase=0, spectral=0;
  vector<array<uint8_t,1024>> oldBands;
  void enableSpectral(int mode) {
    ck(mode>=0 && mode<=3);
    spectral=mode;
    if (mode==2) oldBands.resize(24);
  }
  vector<Specialist> experts;
  uint16_t tailMean[12]{};
  void enableRich(int mode) {
    ck(mode>=1 && mode<=3 && !richMode);
    richMode=mode; tailBase=int(p.size());
    if (mode==3) p.resize(tailBase+3*384,2048);
    else experts.resize(65536);
    if (mode==2) p.resize(tailBase+192,2048);
  }
  int richCore(int c,int x,uint32_t hint) {
    if (!richMode || richMode==3) return bitCore(c,x);
    uint32_t k=(hint+1u)*4099u+uint32_t(c)+1u;
    uint32_t h=k; h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    auto& a=experts[h&65535u];
    if (a.key!=k) a={k,p[c],0};
    const int shared=this->shared(c),special=a.prob;
    const int weight=spectral?min(int(a.seen)/2,clampi(9+rnd(a.bias,160),1,15))
                             :min(14,int(a.seen)/3);
    const int pr=(shared*(16-weight)+special*weight+8)>>4;
    x=bitCore(c,x,pr);
    if (spectral) {
      // Increase the specialist weight when its predictive probability of
      // the decoded symbol is better than the shared estimate.
      const int gain=rnd(60*(x?shared-special:special-shared),128+(x?4096-pr:pr));
      a.bias=int16_t(clampi(a.bias+clampi(gain,-96,96)-rnd(a.bias,96),-1280,960));
    }
    const int z=a.prob,d=(x?0:4096)-z,s=(bucket==B_SIGN || bucket==B_LOW)?6:5;
    a.prob=uint16_t(clampi(z+(d>=0?max(1,d>>s):-max(1,(-d)>>s)),1,4095));
    a.seen=uint16_t(min(63,int(a.seen)+1));
    return x;
  }
  int richBit(int c,int x,uint32_t hint,int mirrorCtx=-1) {
    x=richCore(c,x,hint);
    if (mirror) {
      mirror->bucket=bucket;
      mirror->richCore(mirrorCtx<0?c:mirrorCtx,x,hint);
    }
    return x;
  }
  int richFixed(int c,int n,int v,uint32_t hint) {
    int k=0;
    for (int i=n-1;i>=0;--i) k=2*k+richBit(c+n-i-1,(v>>i)&1,hint);
    return k;
  }
  int riceTail(int value,int band,int touch) {
    ck(richMode==2 && value>=0);
    const int group=2*min(5,band)+int(touch>=5),start=tailBase+group*12;
    const int center=(tailMean[group]+8)/16;
    int k=0;
    while (k<6 && (1<<(k+1))<=center+1) ++k;
    bucket=B_LEVEL;
    int n=0;
    while (n<7 && bitCore(start+n,value>=(n+1)*(1<<k))) ++n;
    if (n<7) {
      bucket=B_LOW;
      int low=0;
      for (int i=k-1;i>=0;--i) low=2*low+bitCore(start+7+min(4,k-1-i),(value>>i)&1);
      value=(n<<k)+low;
    } else {
      const int off=7<<k,y=enc?value-off+1:0;
      int q=0;
      while (q<22 && bitCore(tailBase+144+q,y>=(2<<q))) ++q;
      bucket=B_LOW;
      value=off+(1<<q)+fixed(tailBase+167,q,y)-1;
      ck(value<(1<<22)-3);
    }
    const int goal=min(127,value)*16,err=goal-int(tailMean[group]);
    tailMean[group]=uint16_t(int(tailMean[group])+rnd(err,16));
    return value;
  }
