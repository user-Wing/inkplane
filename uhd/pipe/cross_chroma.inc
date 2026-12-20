  // V may compete with the original CfL/intra branch using committed U.
  // This is causal cross-chroma prediction, not the AV2 coefficient rotation.
  const vector<uint16_t>* chromaUQ3=nullptr;
  Trials crossTrials;
  bool crossChromaLeaf(int x,int y,int bw,int bh,int dc,int fallback) {
    if (!chromaUQ3 || !(x||y) || max(bw,bh)<8 || x+bw>w || y+bh>h) return false;
    const auto u=[&](int a,int b) {return int((*chromaUQ3)[size_t(b)*w+a]);};
    int su=0,sv=0,n=0;
    I suu=0,suv=0;
    const auto add=[&](int a,int b) {
      const int l=u(a,b),v=ref(a,b);
      su+=l; sv+=v; suu+=I(l)*l; suv+=I(l)*v; ++n;
    };
    if (y) for (int i=0;i<bw;++i) add(x+i,y-1);
    if (x) for (int j=0;j<bh;++j) add(x-1,y+j);
    const int u0=rnd(su,n),v0=rnd(sv,n),s=sizeCls(max(bw,bh));
    const I var=I(n)*suu-I(su)*su;
    const int a=var>=I(n)*n*128?clampi(rnd(128*(I(n)*suv-I(su)*sv),var),-48,48):0;
    const bool implicit=abs(a)>=2;
    I e=0,sum=0;
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
      const int z=u(x+i,y+j)-u0;
      e+=I(z)*z; if (enc) sum+=I(z)*(src[size_t(y+j)*W+x+i]-v0);
    }
    if (!implicit && e<I(bw)*bh*576) return false;
    constexpr int ctx=NCTX_R18+11;
    const auto flag=[&](bool b) {
      io.bucket=B_MODE;
      return ntTagged(io.ntTrace,ntCrossChromaUse,[&]{return io.bit(ctx+2*s+implicit,b);});
    };
    const auto emit=[&](int gain,bool explicitGain) {
      io.bucket=B_MODE;
      {
        NtPhaseScope trace(io.ntTrace,ntCrossChromaSlope);
        if (!implicit || io.bit(ctx+8+s,explicitGain))
          gain=a+stepBoundedSigned(io,gain-a,-48-a,48-a,ctx+12);
        else gain=a;
      }
      int pr[32*32];
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
        pr[j*bw+i]=clampi(v0+rnd(gain*(u(x+i,y+j)-u0),128),0,mx);
      NtFamilyScope ntMode(io.ntTrace,ntCrossChroma);
      codeLeaf(x,y,bw,bh,0,pr);
      leafHistory(x,y,bw,bh,fallback);
    };
    const auto ordinary=[&] {
      if (!blockCflLeaf(x,y,bw,bh,dc,fallback)) chromaLeafOld(x,y,bw,bh,dc,fallback);
    };
    if (!enc) {
      if (flag(false)) emit(a,false); else ordinary();
      return true;
    }
    if(screen==4 || (screen>=6 && (!(ties&4) || (ties&512)))){flag(false);ordinary();return true;}
    const int b=e?clampi(rnd(128*sum,e),-48,48):0;
    if (!implicit && abs(b)<2) { flag(false); ordinary();return true; }
    auto& entry=crossTrials.entry; auto& winner=crossTrials.winner;
    entry.p=winner.p=this;
    entry.snapshot(x,y,bw,true,SIZE_MAX,bh);
    const double rate=io.rdBits();
    flag(false); ordinary();
    double best=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-rate);
    winner.snapshot(x,y,bw,true,entry.state.pos/8,bh);
    const auto tryGain=[&](int gain,bool explicitGain) {
      entry.restore(x,y,bw);
      flag(true); emit(gain,explicitGain);
      const double z=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-rate);
      if (z<best) { best=z;winner.snapshot(x,y,bw,true,entry.state.pos/8,bh); }
    };
    if (implicit) tryGain(a,false);
    if (abs(b)>=2 && b!=a) tryGain(b,true);
    winner.restore(x,y,bw);
    return true;
  }
