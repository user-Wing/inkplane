  // AVM IST kernels (selected subset) in our own transform/packet grammar.
#include "avm_ist_subset.inc"
  bool secondaryEligible(int x,int y,int bw,int bh,int type,bool shape) const {
    return lumaExperiment && (experiment & X_STX) && !shape && type==0 && bw==bh && bw<=16 &&
           x+bw<=w && y+bh<=h && (flags & F_REVERSE_COEFF);
  }
  static int secondaryPos(int n,int slot,bool trans) {
    const int p=n==4 ? stPos4[slot] : stPos8[slot];
    return trans ? (p%(n==4?4:8))*n+p/(n==4?4:8) : (p/(n==4?4:8))*n+p%(n==4?4:8);
  }
  void secondaryFwd(int n,int st,const uint16_t* zz,const int* qs,I* target,int* levels) const {
    const int wi=n==4?16:48, he=n==4?8:n==8?20:32;
    const int16_t* k=n==4?stKernel4:stKernel8;
    I src[48];
    for (int i=0;i<wi;++i) src[i]=target[secondaryPos(n,i,st==2)];
    fill_n(target,n*n,0); fill_n(levels,n*n,0);
    for (int j=0;j<he;++j) {
      I d=0;
      for (int i=0;i<wi;++i) d+=I(k[j*wi+i])*src[i];
      const int idx=zz[j];
      target[idx]=rnd(d,128);
      levels[idx]=rnd(target[idx],I(IPC1_NORM)*qs[idx]);
    }
  }
  void secondaryInv(int n,int st,const uint16_t* zz,int* co) const {
    const int wi=n==4?16:48, he=n==4?8:n==8?20:32;
    const int16_t* k=n==4?stKernel4:stKernel8;
    I out[48]{};
    for (int j=0;j<he;++j) if (const int c=co[zz[j]])
      for (int i=0;i<wi;++i) out[i]+=I(k[j*wi+i])*c;
    fill_n(co,n*n,0);
    for (int i=0;i<wi;++i) co[secondaryPos(n,i,st==2)]=rnd(out[i],128);
  }
  void secondaryLeaf(int x,int y,int n,const int* pr) {
    if (!enc) { codeLeafCore(x,y,n,n,0,pr,nullptr,false,0,true); return; }
    auto& base=stTrials.entry; auto& best=stTrials.winner;
    base.p=best.p=this;
    base.snapshot(x,y,n);
    const double prior=io.rdBits();
    if (!codeLeafCore(x,y,n,n,0,pr,nullptr,false,0,true)) return;
    const auto se=blockSse(x,y,n);
    if (!se) return;
    double score=rdObjective(se,io.rdBits()-prior);
    best.snapshot(x,y,n,false,base.state.pos/8);
    // 1) default orientation 2) transposed. For 16x16 the second multiply
    // is only a shortlist heuristic; whichever is tried is fully charged.
    int first=1;
    if (n==16) {
      I row=0,col=0;
      for (int i=0;i<n;i+=2) {
        row+=abs(src[size_t(y)*W+x+i]-pr[i]);
        col+=abs(src[size_t(y+i)*W+x]-pr[i*n]);
      }
      first=row>col ? 2 : 1;
    }
    for (int st=first;st<=(n==16?first:2);++st) {
      base.restore(x,y,n);
      codeLeafCore(x,y,n,n,0,pr,nullptr,false,st,true);
      const double c=rdObjective(blockSse(x,y,n),io.rdBits()-prior);
      if (c<score) { score=c; best.snapshot(x,y,n,false,base.state.pos/8); }
    }
    best.restore(x,y,n);
  }
  // AVM-like small bounded base range before a larger escape. Independent
  // causal magnitude contexts, separate from the EOB and base flags.
  bool rangeTail() const { return lumaExperiment && (experiment & X_TAIL); }
  int tailContext(int bw,int bh,int u,int v,int band,int i,const uint8_t* levels) const {
    const int n=(u+1<bw ? levels[i+1] : 0)+(v+1<bh ? levels[i+bw] : 0)+
                (u+1<bw && v+1<bh ? levels[i+bw+1] : 0);
    return CX_R_TAIL+6*(min(2,(band+1)/2)*5+min(4,(n+1)/2));
  }
  int extendedTail(int a,int ctx,int band) {
    io.bucket=B_LEVEL;
    int i=0;
    for (;i<6;++i) if (!io.bit(ctx+i,a>i+3)) return i+3;
    return 8+codeMagnitude(a-8,band);
  }
