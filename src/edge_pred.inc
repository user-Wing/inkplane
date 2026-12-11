  // Position-dependent boundary correction, restricted to non-line leaves.
  // Coding the option rather than a new full predictor keeps the candidate
  // valid for DC, learned-by-geometry templates, MRL and IntraBC alike.
  bool edgePredEligible(int x,int y,int bw,int bh,int type,bool shape) const {
    return lumaExperiment && (experiment & X_EDGEPRED) && !shape && type==0 &&
      x>=2 && y>=2 && x+bw<=w && y+bh<=h && min(bw,bh)>=4 && max(bw,bh)<=32;
  }
  void correctPredictor(int x,int y,int bw,int bh,const int* pr,int* out) const {
    int top[32]{},left[32]{};
    const int lim=std::clamp(q/2,8,128),slim=max(3,lim/3);
    for (int axis=0;axis<2;++axis) {
      const int n=axis?bh:bw;
      for (int z=0;z<n;++z) {
        const int rx=x+(axis?-1:z),ry=y+(axis?z:-1);
        const int a=ref(rx,ry),b=ref(rx-int(axis),ry-int(!axis));
        const int prev=z>0?ref(rx-int(!axis),ry-int(axis)):a;
        const int next=z+1<n?ref(rx+int(!axis),ry+int(axis)):a;
        const int pred=axis?pr[z*bw]:pr[z];
        const int change=clamp(2*(a-b),-slim,slim);
        int d=a+change-pred;
        // Don't propagate a new colour across a hard contour in either the
        // predictor or the causal boundary. DC lock is used only for small
        // offsets that are coherent across this edge.
        if (max(abs(a-prev),abs(a-next))>lim || abs(d)>3*lim) d=0;
        (axis?left:top)[z]=clamp(d,-lim,lim);
      }
    }
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
      const int a=max(0,16-(32*i)/(bw+2)),b=max(0,16-(32*j)/(bh+2));
      out[j*bw+i]=clampi(pr[j*bw+i]+rnd(a*left[j]+b*top[i],max(18,a+b+3)),0,mx);
    }
  }
  void edgePredLeaf(int x,int y,int bw,int bh,const int* pr) {
    const auto flag=[&](bool want) {
      io.bucket=B_MODE;
      return ntTagged(io.ntTrace,ntEdgePred,[&]{return io.bit(CX_R11_EP+3*sizeCls(max(bw,bh))+nbrCtx(x,y),want);});
    };
    const auto code=[&](bool use) {
      if (!flag(use)) { codeLeafCore(x,y,bw,bh,0,pr,nullptr,false); return; }
      int out[1024]; correctPredictor(x,y,bw,bh,pr,out);
      codeLeafCore(x,y,bw,bh,0,out,nullptr,false);
    };
    if (!enc) { code(false); return; }
    auto& base=epTrials.entry; auto& best=epTrials.winner;
    base.p=best.p=this;
    base.snapshot(x,y,bw,false,SIZE_MAX,bh);
    const double rate=io.rdBits();
    code(false);
    const auto se=blockSse(x,y,bw,bh);
    if (!se) return;
    const double cost=rdObjective(se,io.rdBits()-rate);
    best.snapshot(x,y,bw,false,base.state.pos/8,bh);
    base.restore(x,y,bw);
    code(true);
    if (rdObjective(blockSse(x,y,bw,bh),io.rdBits()-rate)>=cost) best.restore(x,y,bw);
  }
