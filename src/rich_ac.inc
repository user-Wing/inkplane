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
  // Context counts are local to one plane. Shrink a sparse child toward
  // its parent rather than coding from a cold, independent probability.
  struct Counts {
    uint32_t key=0;
    int zero=0,total=0;
    int estimate(int prior,int strength) const {
      return (zero*4096+prior*strength+(total+strength)/2)/(total+strength);
    }
    void add(int x) {
      zero+=1-x;
      if (++total==512) { zero=(zero+1)/2; total=256; }
    }
  };
  bool projected=false,boundary=false,ranked=false;
  int edgeClass=0,suffix=0,groupBase=0;
  vector<Counts> ends;
  // Code the last occupied scan position using the already reconstructed
  // boundary for its exponent and the binary prefix for its mantissa.
  int endBit(int c,int x) {
    if (ends.empty()) ends.resize(16384);
    const int idx=bucket==B_CBP ? (c&15) : 16+(c&127);
    auto& common=ends[idx];
    auto& near=ends[256+idx+144*edgeClass];
    auto& tail=ends[12288+groupBase+suffix];
    int pr=common.estimate(shared(c),24);
    if (suffix) pr=tail.estimate(pr,12);
    else pr=near.estimate(pr,16);
    x=sparseBit(c,x,pr);
    common.add(x);
    if (suffix) {tail.add(x); suffix=2*suffix+x;}
    else near.add(x);
    return x;
  }
  bool signTV=false,templateMRL=false;
  vector<array<int,44>> mrlPrior;
  vector<Counts> rough;
  vector<Counts> signCounts,energy;
  int stripe=0,shell=0,lineEnergy=0;
  bool motif=false,guided=false;
  vector<int> guide;
  int finger=0;
  vector<Counts> colors,inks;
  bool sparse=false;
  int extent=-1,depth=0,sub=0,zone=0;
  vector<int> aux;
  struct BiasCount {
    I error=0,variance=0;
    int n=0;
    int predict(int p,int weight) const {
      const int var=(p*(4096-p)+2048)>>12;
      return p+clampi(int(error*var/(variance+4096*weight)),-p/2,(4096-p)/2);
    }
    void add(int p,int x) {
      error+=4096*(1-x)-p;
      variance+=(p*(4096-p)+2048)>>12;
      if (++n==8192) {n=4096;error/=2;variance/=2;}
    }
  };
  vector<BiasCount> cells;
  int sparseBit(int c,int x,int p) {
    p=clampi(p,1,4095);
    if (extent<0 || bucket==B_LOW) return bitCore(c,x,p);
    if (cells.empty()) cells.resize(1280);
    const int z=4096-p;
    const int bin=(z>63)+(z>127)+(z>255)+(z>511)+(z>1023)+(z>2047)+(z>3071);
    if (bucket==B_CBP || bucket==B_EOB) {
      if (suffix) return bitCore(c,x,p);
      const int rel=bucket==B_CBP ? 11+extent : 5+clampi(extent-depth++,-5,5);
      auto& a=cells[8*rel+bin];
      x=bitCore(c,x,a.predict(p,10));
      a.add(p,x);
      return x;
    }
    const int group=(bucket==B_LEVEL);
    auto& base=cells[176+8*(sub+7*group)+bin];
    auto& local=cells[288+8*(sub+7*zone)+bin];
    int q=base.predict(p,10);
    int r=group ? q : local.predict(q,16);
    x=bitCore(c,x,r);
    base.add(p,x);
    if (!group) local.add(q,x);
    return x;
  }
  vector<Counts> direction;
  vector<Counts> counts,calibration;
  int bandState=0,signState=0,axisState=0;
  int cascadeBit(int c,int x,uint32_t hint) {
    if (boundary && bucket==B_EOB) return endBit(c,x);
    if (counts.empty()) counts.resize(131072+p.size());
    auto& root=counts[131072+c];
    const uint32_t key=1u+c+4099u*hint;
    auto& leaf=counts[(key*2654435761u)>>15];
    if (leaf.key!=key) leaf={key};
    const int base=root.estimate(2048,2);
    const int prior=(3*base+shared(c)+2)/4;
    int pr=leaf.estimate(prior,bucket==B_SIGN || bucket==B_LOW ? 96 : 12);
    // Condition the zero/nonzero and level decisions on already decoded
    // spectral density. Probability bins share evidence across transform sizes.
    if (bucket==B_SIG || bucket==B_LEVEL || bucket==B_SIGN) {
      if (calibration.empty()) calibration.resize(65536);
      const int band=bucket==B_SIGN ? signState : bandState;
      const int bin=pr<256 ? 0 : pr<768 ? 1 : pr<1536 ? 2 : pr<2560 ? 3 :
                    pr<3328 ? 4 : pr<3840 ? 5 : pr<4032 ? 6 : 7;
      auto& child=calibration[(bucket==B_SIGN?32768:bucket==B_LEVEL?16384:0)+8*band+bin];
      const int predicted=child.estimate(pr,12);
      pr=(pr+3*predicted+2)/4;
      if (bucket!=B_SIGN) {
        auto& axial=calibration[49152+(bucket==B_LEVEL?8192:0)+8*axisState+bin];
        pr=(pr+axial.estimate(pr,16)+1)/2;
        if (projected) {
          if (energy.empty()) energy.resize(16384);
          const int group=bucket==B_LEVEL ? 8192 : 0;
          auto& a=energy[group+8*stripe+bin];
          auto& b=energy[group+4096+8*shell+bin];
          pr=(2*pr+a.estimate(pr,20)+b.estimate(pr,20)+2)/4;
          if (ranked) {
            if (direction.empty()) direction.resize(32768);
            const int k=pr<192 ? 0 : pr<640 ? 1 : pr<1280 ? 2 : pr<2048 ? 3 :
                        pr<2816 ? 4 : pr<3456 ? 5 : pr<3904 ? 6 : 7;
            auto& ctx=direction[(group?16384:0)+8*lineEnergy+k];
            const int p=ctx.estimate(pr,20);
            int mix=(pr+p+1)/2;
            if (finger) {
              if (colors.empty()) colors.resize(1600);
              auto& color=colors[(group?800:0)+16*finger+(mix>>8)];
              mix=(mix+3*color.estimate(mix,32)+2)/4;
              x=sparseBit(c,x,mix);
              color.add(x);
            } else x=sparseBit(c,x,mix);
            ctx.add(x);
          } else x=bitCore(c,x,clampi(pr,1,4095));
          a.add(x); b.add(x);
        } else x=bitCore(c,x,clampi(pr,1,4095));
        axial.add(x);
      } else x=bitCore(c,x,clampi(pr,1,4095));
      child.add(x);
    } else x=bitCore(c,x,clampi(pr,1,4095));
    root.add(x); leaf.add(x);
    return x;
  }
  int richCore(int c,int x,uint32_t hint) {
    if (stepSyntax==3) return cascadeBit(c,x,hint);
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
