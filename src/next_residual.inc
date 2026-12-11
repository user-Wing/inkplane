  bool modeledResidual() const { return lumaExperiment && (experiment & X_COEFF5); }
  template<class Levels>
  int modeledBase(int u,int v,int bw,int bh,int band,Levels levels) const {
    const int i=v*bw+u;
    const auto tap=[&](int a,int b) {
      return u+a<bw && v+b<bh ? min(u+v<4 ? 5 : 3,levels(i+a+b*bw)) : 0;
    };
    const int energy=min(5,(1+tap(1,0)+tap(0,1)+tap(1,1)+tap(2,0)+tap(0,2))/2);
    return CX_N_B5+3*((band+8*int(max(bw,bh)>=16))*6+energy);
  }

  void searchDependent(int x,int y,int bw,int bh,int g,const int* pr,int* co,const int* qs,
                       const I* target,const uint16_t* zz,const int* residualMap) {
    auto& saved=quantTrial;
    saved.save(io);
    const double prior=io.rdBits();
    const int count=bw*bh;
    int proposal[64], level[64], spatial[64];
    double best=HUGE_VAL;
    const auto test=[&] {
      copy_n(proposal,count,level);
      codeCoeffs(bw,bh,g,level,qs,zz,true);
      const double rate=io.rdBits()-prior;
      saved.restore(io);
      if (rdObjective(0,rate)>=best) return;
      invTx(bw,bh,0,level,spatial);
      I sse=0;
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const int k=j*bw+i;
        const I delta=clampi(pr[k]+spatial[residualMap ? residualMap[k] : k],0,mx)-src[size_t(y+j)*W+x+i];
        sse+=delta*delta;
      }
      const double score=rdObjective(sse,rate);
      if (score<best) {best=score; copy_n(proposal,count,co);}
    };
    fill_n(proposal,count,0); test();
    latticeRound(proposal,count,qs,target,zz,2); test();
    if (trellisProposal<true>(bw,bh,g,qs,target,zz,proposal)) test();
  }

  void codeLeaf(int x,int y,int bw,int bh,int type,const int* pr,const int* residualMap=nullptr,bool shape=false) {
    if (edgePredEligible(x,y,bw,bh,type,shape || residualMap!=nullptr) && !(experiment & (X_STX|X_TXSUB|X_DQ))) {
      edgePredLeaf(x,y,bw,bh,pr); return;
    }
    if (subTxAllowed(x,y,bw,bh,type,shape || residualMap!=nullptr) && !(experiment & X_DQ)) {
      subTxLeaf(x,y,bw,bh,pr); return;
    }
    if (secondaryEligible(x,y,bw,bh,type,shape || residualMap!=nullptr) && !(experiment & X_DQ)) {
      secondaryLeaf(x,y,bw,pr); return;
    }
    const bool dq=lumaExperiment && (experiment & X_DQ) && type==0 && max(bw,bh)<=8 &&
                  x+bw<=w && y+bh<=h && (flags & F_REVERSE_COEFF);
    if (!dq) { codeLeafCore(x,y,bw,bh,type,pr,residualMap,false); return; }
    const int ctx=CX_N_DQ+2*sizeCls(max(bw,bh))+int(bw!=bh);
    const auto emit=[&](bool want) {
      io.bucket=B_MODE;
      const bool dep=ntTagged(io.ntTrace,ntDqUse,[&]{return io.bit(ctx,want);})!=0;
      codeLeafCore(x,y,bw,bh,type,pr,residualMap,dep);
    };
    if (!enc) {emit(false); return;}
    auto& entry=dqTrials.entry;
    auto& packed=dqTrials.winner;
    entry.p=packed.p=this;
    entry.snapshot(x,y,bw,true,SIZE_MAX,bh);
    const double prior=io.rdBits();
    emit(false);
    const I se=blockSse(x,y,bw,bh);
    const double best=rdObjective(se,io.rdBits()-prior);
    if (!se) return;
    packed.snapshot(x,y,bw,true,entry.state.pos/8,bh);
    entry.restore(x,y,bw);
    emit(true);
    if (rdObjective(blockSse(x,y,bw,bh),io.rdBits()-prior)>=best) packed.restore(x,y,bw);
  }
