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
    else if (stepSyntax!=3) experts.resize(65536);
    if (mode==2) p.resize(tailBase+192,2048);
  }
  // Context counts are local to one plane. Shrink a sparse child toward
  // its parent rather than coding from a cold, independent probability.
  struct Counts {
    uint32_t key=0;
    uint16_t zero=0,total=0;  // halved at 512
    int estimate(int prior,int strength) const {
      // d <= 511+96. With a 12-bit prior, the rounding error from
      // ceil(2^32/d) times the numerator is < 1/d, so division is exact.
      if (!total) return prior;
      static constexpr auto inverse=[] {
        array<uint32_t,608> a{};
        for (int d=2;d<608;++d) a[d]=uint32_t(((1ull<<32)+d-1)/d);
        return a;
      }();
      const int d=total+strength;
      return int((uint64_t(zero*4096+prior*strength+d/2)*inverse[d])>>32);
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
  bool jointTemplate=false,motionTemplate=false;
  vector<array<I,2>> jointCounts,motionCounts;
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
    // At most 8192 terms of magnitude <=4096. Only the product needs 64 bits.
    int error=0,variance=0;
    int n=0;
    int predict(int p,int weight) const {
      if(!error)return p;
      const int var=(p*(4096-p)+2048)>>12;
      // Numerator <= 2^35; divisor <= 2^24. A non-integral quotient
      // is > 2^-36 relative distance from the next integer. Truncation
      // after binary64 division is exact, including a negative bias.
      int shift=int((double(error)*var)/(variance+4096*weight));
      return p+clampi(shift,-p/2,(4096-p)/2);
    }
    void add(int p,int x) {
      error+=4096*(1-x)-p;
      variance+=(p*(4096-p)+2048)>>12;
      if (++n==8192) {n=4096;error/=2;variance/=2;}
    }
  };
  bool continuation=false;
  int posCtx=0,ridgeCtx=0;
  // Count-only, local to the arithmetic stream. The reader knows the same
  // syntax, context, prior and recent decisions before reading this bit.
  int recent[NBUCKET]{},runBits[NBUCKET]{},previousBucket=0;
  vector<BiasCount> trail,contextBias,continuity;
  struct PriceTrial { int p0,p1,a,b,p2,p3,k,l,m; };
  vector<Counts> shortCount;
  vector<BiasCount> ageBias,repeatBias;
  vector<uint8_t> history;
  int priceBefore(PriceTrial& t,int c,int prior,bool specified) {
    if (shortCount.empty()) {
      shortCount.resize(p.size());
      history.resize(p.size());
      trail.resize(NBUCKET*12*(32+12+NBUCKET));
      contextBias.resize(p.size());
      ageBias.resize(NBUCKET*96);
      repeatBias.resize(NBUCKET*192);
    }
    auto& count=shortCount[c];
    const int n=count.total;
    int pr=prior;
    if (!specified) {
      // Krichevsky-Trofimov for cold syntax. Gradually restore the
      // short-memory estimate as a context starts seeing several regions.
      const int kt=count.estimate(2048,1);
      const int w=n<32 ? 7 : n<128 ? 6 : 4;
      pr=(w*kt+(8-w)*pr+4)/8;
    }
    const int z=4096-pr;
    static constexpr auto bins=[]{
      array<uint8_t,129> a{};
      for(int k=0;k<=128;++k)a[k]=uint8_t((k>=1)+(k>=2)+(k>=4)+(k>=8)+(k>=16)+(k>=32)+(k>=64)+(k>=96)+(k>=112)+(k>=120)+(k>=124));
      return a;
    }();
    int bin=bins[z>>5];
    const int age=n<16 ? (n>0)+(n>2)+(n>6) : 4+(n>31)+(n>63)+(n>127);
    t.a=96*bucket+12*age+bin;
    t.p0=pr;
    pr=ageBias[t.a].predict(pr,12);
    t.b=192*bucket+12*history[c]+bin;
    t.p1=pr;
    pr=repeatBias[t.b].predict(pr,20);
    t.p2=pr;
    const int base=(32+12+NBUCKET)*12*bucket+bin;
    t.k=base+12*recent[bucket];
    t.l=base+12*(32+2*runBits[bucket]+(recent[bucket]&1));
    t.m=base+12*(44+previousBucket);
    pr=(2*trail[t.k].predict(pr,20)+trail[t.l].predict(pr,24)+trail[t.m].predict(pr,16)+2)/4;
    t.p3=pr;
    pr=contextBias[c].predict(pr,16);
    return clampi(pr,1,4095);
  }
  void priceAfter(const PriceTrial& t,int c,int x) {
    trail[t.k].add(t.p2,x);trail[t.l].add(t.p2,x);trail[t.m].add(t.p2,x);
    runBits[bucket]=(recent[bucket]&1)==x ? min(5,runBits[bucket]+1) : 0;
    recent[bucket]=(recent[bucket]*2+x)&31;
    previousBucket=bucket;
    contextBias[c].add(t.p3,x);
    shortCount[c].add(x);
    ageBias[t.a].add(t.p0,x);
    repeatBias[t.b].add(t.p1,x);
    history[c]=uint8_t((2*history[c]+x)&15);
  }
  // Layout 49. These are per-plane counts of errors in the ordinary
  // continuation model. Its state still advances with its original priors.
  bool phaseTemplate=false,phaseColor=false;
  vector<array<I,2>> inkCounts;
  vector<array<I,2>> slopeCounts,phaseCounts;
  bool gradient=false,haveVotes=false;
  int prevProb=0,levelPrefix=0,drift[NBUCKET]{};
  int localMass=0,outerMass=0,meanLevel=0,adjacent=0,guideMass=0,voteKey[6]{};
  vector<BiasCount> corrections;
  struct Correction {
    int prior,n;
    uint16_t key[12],p[12];
  };
  static int massClass(int a) {
    if (a<4) return a;
    return 4+(a>=6)+(a>=8)+(a>=12)+(a>=16)+(a>=24)+(a>=32)+(a>=64);
  }
  int correctBefore(Correction& t,int prob) {
    constexpr int stride=288;
    if (corrections.empty()) corrections.resize(4*stride*NBUCKET);
    t.prior=prob; t.n=0;
    const int base=(bucket*4+(prob>>10))*stride;
    const auto use=[&](int index) {
      t.key[t.n]=uint16_t(base+index);
      t.p[t.n++]=uint16_t(prob);
      prob=corrections[base+index].predict(prob,32);
    };
    use(8+clampi(drift[bucket]/2048,-8,8));
    use(17+(prevProb>>8));
    use(33+2*previousBucket+(recent[previousBucket]&1));
    if (bucket!=B_GEOM && bucket!=B_MODE && bucket!=B_TX && bucket!=B_LOW) {
      use(55+(edgeClass&7));
      use(63+(edgeClass>>3));
    }
    if (bucket==B_CBP || bucket==B_EOB) use(71+extent+1);
    if (bucket==B_LEVEL || bucket==B_SIG) {
      const int prefix=bucket==B_LEVEL ? 12*levelPrefix : 0;
      use(71+(recent[B_LEVEL]&7));
      use(79+prefix+massClass(localMass));
      use(139+massClass(outerMass));
      if (bucket==B_LEVEL) {
        use(151+prefix+massClass(meanLevel));
        use(211+prefix+massClass(adjacent));
      }
      use(271+massClass(guideMass));
    }
    if (bucket==B_SIGN && haveVotes)
      for (int k=0;k<6;++k) use(71+k*32+voteKey[k]);
    return prob;
  }
  void correctAfter(const Correction& t,int x) {
    prevProb=t.prior;
    drift[bucket]+=4096*(1-x)-prevProb-drift[bucket]/32;
    levelPrefix=bucket==B_LEVEL ? min(4,levelPrefix+1) : 0;
    for (int j=0;j<t.n;++j) corrections[t.key[j]].add(t.p[j],x);
  }
  vector<BiasCount> residual;
  int shapeBit(int c,int x,int p) {
    if (!continuation || (bucket!=B_SIG && bucket!=B_LEVEL)) return bitCore(c,x,p);
    if (residual.empty()) residual.resize(3072);
    const int z=4096-p;
    const int bin=(z>63)+(z>127)+(z>255)+(z>511)+(z>1023)+(z>2047)+(z>3071);
    const int base=bin+(bucket==B_LEVEL ? 1536 : 0);
    auto& a=residual[base+8*posCtx];
    auto& b=residual[base+8*(72+ridgeCtx)];
    const int q=a.predict(p,12);
    x=bitCore(c,x,b.predict(q,16));
    a.add(p,x);b.add(q,x);
    return x;
  }
  vector<BiasCount> cells;
  int sparseBit(int c,int x,int p) {
    p=clampi(p,1,4095);
    if (extent<0 || bucket==B_LOW) return shapeBit(c,x,p);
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
    x=shapeBit(c,x,r);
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
