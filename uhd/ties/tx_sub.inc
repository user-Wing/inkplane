  // Residual partitions are orthogonal to the already selected predictor.
  // The full parent predictor is never regenerated from reconstructed children.
  bool subTxAllowed(int x,int y,int bw,int bh,int type,bool shape) const {
    return lumaExperiment && (experiment & X_TXSUB) && !shape && type==0 &&
      min(bw,bh)>=8 && max(bw,bh)<=32 && x+bw<=w && y+bh<=h && (flags & F_REVERSE_COEFF);
  }
  void unsplitResidual(int x,int y,int bw,int bh,const int* pr) {
    if (secondaryEligible(x,y,bw,bh,0,false) && !(experiment & X_DQ)) secondaryLeaf(x,y,bw,pr);
    else codeLeafCore(x,y,bw,bh,0,pr,nullptr,false);
  }
  int signalSubTx(int x,int y,int bw,int bh,int part) {
    const int ctx=CX_R9_SUB+8*sizeCls(max(bw,bh))+2*nbrCtx(x,y)+(bw!=bh);
    io.bucket=B_TX;
    if (!ntTagged(io.ntTrace,ntSubTx,[&]{return io.bit(ctx,part!=0);})) return 0;
    if (bw!=bh) return bw>bh ? 1 : 2;
    io.bucket=B_TX;
    if (ntTagged(io.ntTrace,ntSubTxKind,[&]{return io.bit(CX_R9_SUB+32+sizeCls(bw),part==3);})) return 3;
    io.bucket=B_TX;
    return 1+ntTagged(io.ntTrace,ntSubTxKind,[&]{return io.bit(CX_R9_SUB+36+sizeCls(bw),part==2);});
  }
  void emitSubTx(int x,int y,int bw,int bh,const int* pr,int part) {
    part=signalSubTx(x,y,bw,bh,part);
    if (!part) { unsplitResidual(x,y,bw,bh,pr); return; }
    const int ww=(part&1)?bw/2:bw,hh=(part&2)?bh/2:bh;
    for (int j=0;j<bh;j+=hh) for (int i=0;i<bw;i+=ww) {
      int child[512];
      for (int v=0;v<hh;++v) copy_n(pr+(j+v)*bw+i,ww,child+v*ww);
      codeLeafCore(x+i,y+j,ww,hh,0,child,nullptr,false);
      if (!lfEdges.empty()) {
        const uint8_t kind=(i==0?0:4)|(j==0?0:8);
        for (int a=0;a<hh;a+=4) for (int b=0;b<ww;b+=4)
          lfEdges[mapIdx(W,x+i+b,y+j+a)]|=uint8_t(kind&((a==0?8:0)|(b==0?4:0)));
      }
    }
  }
  void subTxLeaf(int x,int y,int bw,int bh,const int* pr) {
    if (!enc) { emitSubTx(x,y,bw,bh,pr,0); return; }
    auto& base=subTrials.entry; auto& win=subTrials.winner;
    base.p=win.p=this;
    base.snapshot(x,y,bw,false,SIZE_MAX,bh);
    const double rate=io.rdBits();
    emitSubTx(x,y,bw,bh,pr,0);
    const I se=blockSse(x,y,bw,bh);
    if (se*128 < I(q)*q*bw*bh) return;
    if((detailSearch&64) && group<2)return;
    double best=rdObjective(se,io.rdBits()-rate);
    win.snapshot(x,y,bw,false,base.state.pos/8,bh);
    int lo=bw==bh?1:bw>bh?1:2,hi=bw==bh?3:lo;
    if (bw==32 && bh==32) {
      I g[2]{};
      for (int i=1;i<bw;i+=2) {
        const auto e=[&](int a,int b) {return src[size_t(y+b)*W+x+a]-pr[b*bw+a];};
        g[0]+=abs(e(bw/2,i)-e(bw/2-1,i)); g[1]+=abs(e(i,bh/2)-e(i,bh/2-1));
      }
      // Crossings and near-ties need both directions and the quad split.
      bool tied=min(g[0],g[1])*2>=max(g[0],g[1]);
      if(!(detailSearch&32) || !(group==3||tied)){
        lo=g[0]>=g[1]?1:2; hi=lo;
      }
    }
    if((detailSearch&64)&&bw==bh&&group!=3&&lo!=hi) {
      I dx=0,dy=0;
      for(int j=1;j<bh;++j)for(int i=1;i<bw;++i) {
        const int k=(y+j)*W+x+i,t=j*bw+i;
        int e=src[k]-pr[t];
        dx+=abs(e-src[k-1]+pr[t-1]);
        dy+=abs(e-src[k-W]+pr[t-bw]);
      }
      if(dx>2*dy||dy>2*dx)lo=hi=dx>dy?1:2;
    }
    for (int split=lo;split<=hi;++split) {
      base.restore(x,y,bw);
      emitSubTx(x,y,bw,bh,pr,split);
      const double c=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-rate);
      if (c<best) { best=c; win.snapshot(x,y,bw,false,base.state.pos/8,bh); }
    }
    win.restore(x,y,bw);
  }
