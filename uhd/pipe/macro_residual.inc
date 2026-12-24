#include "macro_simd.inc"
  bool leanMode=false;
  // Tile-local top line, 1/64th pixel angle, replicated ends.
  int leanPixel(int x,int y,int i,int j,int slope) const {
    const int t=(j+1)*slope;
    const int left=t>>6,frac=t-64*left;
    const int u=x+i+left;
    return ((64-frac)*ref(clampi(u,0,w-1),y-1)+frac*ref(clampi(u+1,0,w-1),y-1)+32)>>6;
  }
  bool leanReady(int x,int y) const {
    if (!leanMode || !topReady(y) || !y) return false;
    int lo=mx,hi=0;
    for (int i=0;i<64;++i) {
      const int v=ref(x+i,y-1);
      lo=min(lo,v);hi=max(hi,v);
    }
    return hi-lo>=16;
  }

  // Wide, smooth non-line Y areas can do better than four independent 32
  // trees. Send a low-resolution *residual*, not a downsampled frame. Recreate
  // all 64x64 samples with a causal predictor plus an interpolated DCT plane.
  // The original prediction tree is still one of the charged candidates.
  bool macroEnabled(int x,int y) const {
    return lumaExperiment && (experiment & X_MACRO) && x+64<=w && y+64<=h && !(flags&F_LOCAL_LINE);
  }
  I macroNoise(int x,int y) const {
    I s=0; int n=0;
    for (int j=1;j<63;j+=3) for (int i=1;i<63;i+=3) {
      const int p=(y+j)*W+x+i;
      s+=abs(2*src[p]-src[p-1]-src[p+1])+abs(2*src[p]-src[p-W]-src[p+W]);
      ++n;
    }
    return s/n;
  }
  const CoarseGuide* coarseGuide=nullptr;
  int coarseX=0,coarseY=0;
#include "macro_profile.inc"
  void macroPalette(int x,int y,int n,int type,int* pre) const {
    if (type>=5) { ck(macroProfile); reconstructProfile(x,y,type,pre); return; }
    if (type==4) {
      ck(coarseGuide);
      for (int j=0;j<64;++j) for (int i=0;i<64;++i)
        pre[j*64+i]=coarseGuide->prediction(coarseX+x+i,coarseY+y+j);
      return;
    }
    I t=0,l=0; int top[64],left[64];
    for (int i=0;i<64;++i) {top[i]=ref(x+i,y-1);left[i]=ref(x-1,y+i);t+=top[i];l+=left[i];}
    const int dc=leftReady(x)&&topReady(y) ? rnd(t+l,128) : leftReady(x) ? rnd(l,64) : topReady(y) ? rnd(t,64) : (mx+1)/2;
    if (!type) {fill_n(pre,64*64,dc); return;}
    int a=0,b=0,c=0;
    if (type==1) planarFit(x,y,64,a,b,c);
    for (int j=0;j<64;++j) for (int i=0;i<64;++i) {
      if (type==1) pre[j*64+i]=planarPred({a,b,c},i,j);
      else {
        const int k=type==2?i:j,z=type==2?j:i;
        const int* e=type==2?top:left;
        const int p=rnd(e[max(0,k-1)]+2*e[k]+e[min(63,k+1)],4);
        pre[j*64+i]=rnd(p*(80-z)+dc*z,80);
      }
    }
    (void)n;
  }
  bool macroQWeight=false,macroIDIF=false,macroLow=false;
  int railProject=0,warpSearch=0;
  bool macroWarp=false;
  struct LumaWarp {
    array<array<int,1024>,2> curve{},inverse{};
    LumaWarp() {
      constexpr int x[4]={0,192,831,1023};
      constexpr int table[2][4]={{0,256,767,1023},{0,136,887,1023}};
      for (int p=0;p<2;++p) {
        for (int j=0;j<3;++j) for (int i=x[j];i<=x[j+1];++i)
          curve[p][i]=table[p][j]+rnd(I(i-x[j])*(table[p][j+1]-table[p][j]),x[j+1]-x[j]);
        for (int i=0,j=0;i<=1023;++i) {
          while (j<1023 && curve[p][j]<i) ++j;
          inverse[p][i]=j>0 && i-curve[p][j-1]<=curve[p][j]-i ? j-1:j;
        }
      }
    }
  };
  bool wideKernel=false;
  int kernelSearch=0;
  int leanFit(int x,int y) const {
    int pick=0;I best=INT64_MAX;
    auto test=[&](int k) {
      if (abs(k)>48) return;
      I cost=0;
      for (int j=3;j<64 && cost<best;j+=8) for (int i=1;i<64;i+=3) {
        const int d=leanPixel(x,y,i,j,k)-src[size_t(y+j)*W+x+i];
        cost+=I(d)*d;
      }
      if (cost<best) {pick=k;best=cost;}
    };
    for (int k=-48;k<=48;k+=4) test(k);
    const int middle=pick;
    for (int k=middle-3;k<=middle+3;++k) if (k!=middle) test(k);
    return pick;
  }
  void macroCoeffs(int x,int y,int n,int type,bool large,int axis,bool optimize,int kernel,int weighted,bool idif,bool project,int warp) {
    const int bw=axis==1?n/2:n,bh=axis==2?n/2:n,sx=64/bw,sy=64/bh;
    const auto* zz=scanOf(bw,bh);
    int pre[64*64],co[32*32]{},scratch[32*32],out[64*64];
    if (type>=32) {
      for (int j=0;j<64;++j) for (int i=0;i<64;++i) pre[64*j+i]=leanPixel(x,y,i,j,type-80);
    } else macroPalette(x,y,n,type,pre);
    static const LumaWarp lu;
    const int knee=clamp(q/4,12,72);
    int warped[64*64];
    if (warp) {
      ck(!project && warp<=3 && mx==1023);
      for (int j=0;j<64;++j) for (int i=0;i<64;++i) {
        const int k=j*64+i,a=clampi(pre[k],0,mx);
        if (enc) {
          const int s=src[size_t(y+j)*W+x+i];
          const int e=s-a, m=abs(e);
          // Preserve small errors, round only the tail by 2/3. The inverse
          // expands that tail above the same Q-dependent, causal threshold.
          warped[k]=warp<3 ? lu.curve[warp-1][s]
                           : a+(e<0?-1:1)*(m<=knee?m:knee+rnd(2*(m-knee),3));
        }
        pre[k]=warp<3?lu.curve[warp-1][a]:a;
      }
    }
    const int* steps=cachedSteps(bw,bh,0);
    const int den=large?1024:(64/n)*(axis?1448:1024);
    // Same Q, shape and matrix within one constant-quantizer tile. Keep
    // weighted/long transforms and any region-AQ search on the old path.
    int* sq=scratch;
    bool reuse=false;
    if(cacheShape && !weighted && !large && !(experiment&X_AQ)){
      auto& a=shapeQuant[4*sizeCls(bw)+sizeCls(bh)];
      reuse=!a.empty();
      if(!reuse)a.resize(bw*bh);
      sq=a.data();
    }
    if(!reuse)for (int i=0;i<bw*bh;++i) {
      const int u=i%bw,v=i/bw, f=u+v;
      int weight=256;
      if (weighted==1) weight=f<=3?224:f<=8?248:f<=14?288:352;
      else if (weighted>1) {
        const int sharp=weighted==2?u:v,other=weighted==2?v:u;
        weight=clamp(218+4*sharp+12*other,224,384);
      }
      sq[i]=max(1,rnd(I(steps[i])*5120*weight,1024*den));
    }
    I targets[32*32];
    const auto forward=[&](int* dst,I* target,const int* projected) {
      if (large) {long64Tx(bw,bh,x,y,pre,dst,sq,out,true,target,kernel,projected);return;}
      int average[32*32];
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        int m=0;
        for (int v=0;v<sy;++v) for (int u=0;u<sx;++u)
          m+=(projected?projected[(j*sy+v)*64+i*sx+u]:src[size_t(y+j*sy+v)*W+x+i*sx+u])-pre[(j*sy+v)*64+i*sx+u];
        average[j*bw+i]=rnd(m,sx*sy);
      }
      fwdTx(bw,bh,0,average,dst,sq,target);
    };
    const bool batched=enc && spectral && (wideMode<4||n!=32) && !type && !large && !optimize && !weighted && !warp && !project && !idif && n>=16 && (!axis || n==16);
    int index=0,shape=0;
    if (batched) {
      index=wideIndex(x,y);shape=axis?axis+1:n==32;
      pipe2::Shape a(*tables,shape,index);
      auto& data=spectral->meta[index];
      co[0]=rnd(data.sum[shape]-I(pre[0])*a.f[0]*a.g[0]*a.n,I(IPC1_NORM)*sq[0]);
      copy_n(spectral->quantized(index,a.off)+1,a.n-1,co+1);
      ++routes[15];
    } else if (enc) forward(co,optimize?targets:nullptr,warp?warped:nullptr);
    const auto synth=[&](int* levels,int* unclipped=nullptr) {
    const auto put=[&](int i,int j,int z) {
      const int a=pre[j*64+i];
      const int m=abs(z);
      const int v=warp==0 ? a+z : warp<3 ? lu.inverse[warp-1][clampi(a+z,0,mx)]
                                         : a+(z<0?-1:1)*(m<=knee?m:knee+rnd(3*(m-knee),2));
      if (unclipped) unclipped[j*64+i]=v;
      rec[size_t(y+j)*W+x+i]=clampi(v,0,mx);
    };
    if (large) {
      long64Tx(bw,bh,x,y,pre,levels,sq,out,false,nullptr,kernel);
      for (int j=0;j<64;++j) for (int i=0;i<64;++i)
        put(i,j,out[j*64+i]);
    } else {
    if(batched){
      pipe2::Shape a(*tables,shape,index);
      auto& data=spectral->meta[index];
      const int* sums=spectral->inverse(index,a.off);
      for(int j=0;j<bh;++j) {
        int val=pipe2::roundS(data.axis[a.vec+j]+a.v[0]*levels[0],128)*a.u[0];
        for(int i=0;i<bw;++i)out[j*bw+i]=pipe2::roundS(val+sums[j*bw+i],128);
      }
      if(checkWide){
        int gold[1024];invTx(bw,bh,0,levels,gold);
        ck(equal(gold,gold+bw*bh,out));
      }
      ++routes[16];
    }else invTx(bw,bh,0,levels,out);
    // At most 16*16 interpolation weight; reserve headroom for signed rounding.
    if (nativeFast && !idif && !warp && !unclipped && bw>=8 && bh>=8 &&
        (enc || all_of(out,out+bw*bh,[](int z){return abs(I(z))<(1<<22);}))){
      restoreWide(x,y,bw,bh,out,pre);return;
    }
    // DCT samples represent cell centres. Separable interpolation with
    // constant outside extension, never feeds the other luma predictors.
    const auto near=[&](int x,int y) {return out[clampi(x,0,bw-1)+bw*clampi(y,0,bh-1)];};
    if (idif) {
#include "avm_idif.inc"
      int hor[32*64];
      for (int j=0;j<bh;++j) for (int i=0;i<64;++i) {
        const int s=2*sx,k=2*i+1-sx,u=k>=0?k/s:-1;
        const int* t=a[(k-u*s)*8/s];
        int dot=0;for (int d=0;d<4;++d) dot+=t[d]*near(u+d-1,j);
        hor[j*64+i]=rnd(dot,128);
      }
      for (int j=0;j<64;++j) {
        const int s=2*sy,k=2*j+1-sy,v=k>=0?k/s:-1;
        const int* t=a[(k-v*s)*8/s];
        for (int i=0;i<64;++i) {
          int dot=0;for (int d=0;d<4;++d) dot+=t[d]*hor[64*clampi(v+d-1,0,bh-1)+i];
          put(i,j,rnd(dot,128));
        }
      }
    } else for (int j=0;j<64;++j) for (int i=0;i<64;++i) {
      const int stepX=2*sx,stepY=2*sy,a=2*i+1-sx,b=2*j+1-sy;
      const int u=a>=0?a/stepX:-1,v=b>=0?b/stepY:-1,af=a-u*stepX,bf=b-v*stepY;
      const int z=rnd(I(stepY-bf)*((stepX-af)*near(u,v)+af*near(u+1,v))+
                        I(bf)*((stepX-af)*near(u,v+1)+af*near(u+1,v+1)),I(stepX)*stepY);
      put(i,j,z);
    }
    }
    };
    const int ctx=nbrCtx(x,y);
    if (enc && project) {
      int rail=0;
      for (int j=0;j<64;j+=4) for (int i=0;i<64;i+=4) {
        const int s=src[size_t(y+j)*W+x+i]; rail+=s<=4 || s>=mx-4;
      }
      if (rail>=8 && rail<=252) {
        const int count=bw*bh,cap=clamp(q/2,16,120);
        int levels[32*32],trial[32*32],clip[64*64];
        AC::Checkpoint start;start.save(io);
        const double rate=io.rdBits();
        const auto make=[&](const int* qco) {
          copy_n(qco,count,levels);
          groupMacro=true;codeCoeffs(bw,bh,ctx,levels,sq,zz);groupMacro=false;
          const double bits=io.rdBits()-rate;
          start.restore(io);
          synth(levels,clip);
          return rdObjective(blockSse(x,y,64),bits);
        };
        double best=make(co);
        for (int pass=0;pass<railProject;++pass) {
          int changed=0;
          for (int j=0;j<64;++j) for (int i=0;i<64;++i) {
            const int s=src[size_t(y+j)*W+x+i],pos=j*64+i;
            const int t=clip[pos];
            clip[pos]=s<=4?max(-cap,min(s,t)):s>=mx-4?min(mx+cap,max(s,t)):s;
            changed+=clip[pos]!=s;
          }
          if (changed<8) break;
          forward(trial,nullptr,clip);
          if (std::equal(trial,trial+count,co)) break;
          const double cost=make(trial);
          if (cost<best) {best=cost;copy_n(trial,count,co);}
        }
      }
    }
    if (optimize) {
      int trial[32*32],levels[32*32];
      const int count=bw*bh;
      if (reverseProposal(bw,bh,ctx,sq,targets,zz,co,trial,large?1:sx*sy)) {
        AC::Checkpoint start;
        start.save(io);
        const double rate=io.rdBits();
        const auto cost=[&](const int* qco) {
          copy_n(qco,count,levels);
          codeCoeffs(bw,bh,ctx,levels,sq,zz);
          const double bits=io.rdBits()-rate;
          start.restore(io);
          synth(levels);
          return rdObjective(blockSse(x,y,64),bits);
        };
        const double a=cost(co),b=cost(trial);
        if (b<a) copy_n(trial,count,co);
      }
    }
    int any;
    {
      NtFamilyScope f(io.ntTrace,ntMacro);
      NtCoeffScope c(io.ntTrace,bw,bh,0,64*64);
      groupMacro=true;
      any=codeCoeffs(bw,bh,ctx,co,sq,zz,false,x,y,64,64,kernel || warp ? nullptr : pre,large);
      groupMacro=false;
      c.nonempty(any);
    }
    if (committed) replayBlock(x,y,64,64);
    else synth(co);
    if (any) for (int j=0;j<64;j+=4) for (int i=0;i<64;i+=4) nz[mapIdx(W,x+i,y+j)]=1;
    leafHistory(x,y,64,64,M_DC);
  }
  #include "macro_detail.inc"
  void macroTrial(int x,int y) {
    const auto emit=[&](bool enable,int side,int type,bool large=false,int axis=0,bool detail=false,bool optimize=false,int kernel=0,int weighted=0,bool idif=false,bool project=false,int warp=0) {
      bool use;
      {
        NtPhaseScope tag(io.ntTrace,ntMacroUse);
        io.bucket=B_MODE;
        use=io.bit(CX_R14_MACRO+nbrCtx(x,y),enable)!=0;
        if (use) {
          if (macroLow && io.bit(NCTX_R18+76+nbrCtx(x,y),side==8)) side=8;
          else side=16*(1+io.bit(CX_R14_MACRO+3,side==32));
          if (leanReady(x,y) && io.bit(NCTX_R18+107,type>=32))
            type=80+stepBoundedSigned(io,enc?type-80:0,-48,48,NCTX_R18+108);
          else if (macroProfile && io.bit(NCTX_R18+48+int(side==32),type>=5))
            type=5+truncCode(NCTX_R18+50,14,type-5);
          else if (coarseGuide && io.bit(NCTX_R18+9+(side==32),type==4)) type=4;
          else type=truncCode(CX_R14_MACRO+4,4,type);
          if (experiment & X_RECT_WIDE) {
            const int nz=io.bit(CX_R18_SHAPE+(side==32),axis!=0);
            axis=nz?1+io.bit(CX_R18_SHAPE+2,axis==2):0;
          }
          if ((experiment & X_LONG64) && side==32) {
            if (!axis) large=io.bit(CX_R14_MACRO+7,large)!=0;
            else if (wideKernel) large=io.bit(NCTX_R18+2+(axis==2),large)!=0;
            if (large && wideKernel) {
              const int extra=io.bit(NCTX_R18+4+int(axis!=0),kernel!=0);
              kernel=extra?1+truncCode(NCTX_R18+6,3,kernel-1):0;
            }
          }
          if (macroQWeight && io.bit(NCTX_R18+64+int(side==32),weighted!=0))
            weighted=1+truncCode(NCTX_R18+66,3,weighted-1);
          if (macroIDIF && !large) idif=io.bit(NCTX_R18+72+int(side==32)+2*int(axis!=0),idif)!=0;
        }
      }
      if (use) {
        io.bucket=B_MODE;
        if (macroWarp && io.bit(NCTX_R18+79+int(axis!=0),warp!=0))
          warp=1+truncCode(NCTX_R18+81,3,warp-1);
        if (detailMode) detail=ntTagged(io.ntTrace,ntDetailFlag,[&]{return io.bit(NCTX_R18+int(side==32),detail);})!=0;
        macroCoeffs(x,y,side,type,large,axis,optimize,kernel,weighted,idif,project,warp);
        if (detail) macroDetail(x,y);
      } else normalTile(x,y);
    };
    if (!enc || ((screen<4 || screen==5) && macroNoise(x,y)>max(40,q/2))) { emit(false,16,0); return; }
    auto& base=wideTrials.entry; auto& win=wideTrials.winner;
    base.p=win.p=this;
    base.snapshot(x,y,64,true);
    const double rate=io.rdBits();
    if(wideMode && (fastIntra || screen)) {
      // Open-loop rank, then visit only the top shape and the ordinary tree.
      auto costs=spectral->meta[wideIndex(x,y)].rd;
      int s=int(min_element(costs,costs+4)-costs);
      if (s>=2 && !(experiment&X_RECT_WIDE)) s=costs[1]<costs[0];
      if(screen){
        auto h=hint(x,y,64);
        int limit=screen==1?16:screen==2?36:screen==5?40:screen==6?48:64;
        if((ties&1) && h){
          bool detail=h->cls>=2 && h->span>q;
          limit=detail?(h->cls==3?8:16):32;
        }
        bool compare=(ties&64) && h && h->cls>=2 && h->span>q && h->copy<80;
        if(!compare && screen>=6 && h && h->copy>=limit){
          ++routes[22];emit(false,16,0);return;
        }
        if(!compare && h && (screen==4 || screen>=6 || (h->copy<limit && h->span>q/2))){
          emit(true,s==1?32:16,0,false,s<2?0:s-1);
          if(screen>=3 || rdObjective(blockSse(x,y,64),io.rdBits()-rate)
              <=20.*costs[s]+q*double(q)*16){
            ++routes[20];return;
          }
          ++routes[21];base.restore(x,y,64);
        }
      }
      emit(false,16,0);
      const double spent=io.rdBits()-rate;
      const double score=rdObjective(blockSse(x,y,64),spent);
      if ((spent<32 && score<q*double(q)*20) || 16.*costs[s]>score*1.5+q*double(q)*16) return;
      win.snapshot(x,y,64,true,base.state.pos/8);
      base.restore(x,y,64);
      emit(true,s==1?32:16,0,false,s<2?0:s-1);
      if (rdObjective(blockSse(x,y,64),io.rdBits()-rate)>=score) win.restore(x,y,64);
      return;
    }
    if(wideMode && (route&4096)){
      // Check the suggested shape using actual reconstructed references and
      // coded bits. Avoid the competing tree only if both checks agree.
      auto p=hint(x,y,64);
      if(p && p->cls==1 && p->span>7){
        auto costs=spectral->meta[wideIndex(x,y)].rd;
        int s=int(min_element(costs,costs+4)-costs);
        double cap=q*double(q)*(wideMode==5?39:18);
        if(16.*costs[s]<cap && (s<2 || (experiment&X_RECT_WIDE))){
          emit(true,s==1?32:16,0,false,s<2?0:s-1);
          double spent=io.rdBits()-rate;
          if(spent<72 && rdObjective(blockSse(x,y,64),spent)<cap){
            ++routes[19];return;
          }
          base.restore(x,y,64);
        }
      }
    }
    emit(false,16,0);
    double score=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
    // A cheap 32x32 tree needs no wide transform search. Keep full RD on
    // gradients and contours where the ordinary prediction still costs bits.
    if (route && skipWide(x,y,io.rdBits()-rate,score)) return;
    if (pruneMacro && score<q*double(q)*4 && io.rdBits()-rate<12) return;
    // Retain wide transforms on expensive trees. The fast path avoids
    // rect and alternate 32x32 trials once a square loses decisively.
    if (fastPath && io.rdBits()-rate<32 && score<q*double(q)*24) return;
    if(wideMode>=2 && !probeShape(x,y,0,score) && !probeShape(x,y,1,score) &&
       !probeShape(x,y,2,score) && !probeShape(x,y,3,score)){
      ++routes[18];return;
    }
    win.snapshot(x,y,64,true,base.state.pos/8);
    if (leanReady(x,y)) {
      const int slope=leanFit(x,y);
      if (slope) for (int side:{16,32}) for (int axis:{0,2}) {
        if (axis && !(experiment & X_RECT_WIDE)) continue;
        base.restore(x,y,64);
        emit(true,side,80+slope,false,axis);
        const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        if (c<score) {score=c;win.snapshot(x,y,64,true,base.state.pos/8);}
      }
    }
    double macroBest=1.e30,sampledBest=1.e30;
    int sampledSide=16,sampledPred=0,sampledAxis=0;
    int bestSide=16,bestPred=0,bestAxis=0,bestWeight=0;
    bool bestLong=false;
    const auto note=[&](double c,int n,int p,bool l,int a,int b=0) {
      if (!l && !b && c<sampledBest) {sampledBest=c;sampledSide=n;sampledPred=p;sampledAxis=a;}
      if (c<macroBest) { macroBest=c; bestSide=n; bestPred=p; bestLong=l; bestAxis=a;bestWeight=b; }
    };
    for (int type=0;type<4;++type) {
      if ((type==1&&(!leftReady(x)||!topReady(y))) || (type==2&&!topReady(y)) || (type==3&&!leftReady(x))) continue;
      if (speedBudget>=2 && type>=2) continue;
      base.restore(x,y,64);
      emit(true,16,type);
      const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
      note(c,16,type,false,0);
      if (c<score) { score=c; win.snapshot(x,y,64,true,base.state.pos/8); }
      if ((experiment & X_RECT_WIDE) && (!pruneMacro || c<score*(fastPath ? 1.08 : 1.5))) {
        for (int axis=1;axis<=2;++axis) {
          if ((type==2 && axis==2) || (type==3 && axis==1)) continue;
          for (int size:{16,32}) {
            if (speedBudget && (type>=2 || (size==32 && type!=0))) continue;
            if (speedBudget>=2 && (size==32 || type!=0)) continue;
            if(wideMode>1 && !probeShape(x,y,axis+1,score))continue;
            base.restore(x,y,64);
            emit(true,size,type,false,axis);
            const double d=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
            note(d,size,type,false,axis);
            if (d<score) { score=d; win.snapshot(x,y,64,true,base.state.pos/8); }
          }
        }
      }
      if (type>=2 || (fastPath && c>score*1.4)) continue;
      if(wideMode>1 && !probeShape(x,y,1,score))continue;
      base.restore(x,y,64);
      emit(true,32,type);
      const double d=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
      note(d,32,type,false,0);
      if (d<score) { score=d; win.snapshot(x,y,64,true,base.state.pos/8); }
      if ((experiment & X_LONG64) && (!speedBudget || (speedBudget<=2 && type==0))) {
        base.restore(x,y,64);
        emit(true,32,type,true);
        const double l=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        note(l,32,type,true,0);
        if (l<score) { score=l; win.snapshot(x,y,64,true,base.state.pos/8); }
      }
    }
    if (coarseGuide) {
      const auto compete=[&](int size,bool native,int axis) {
        base.restore(x,y,64);
        emit(true,size,4,native,axis,false,(greedyQuant&2)!=0);
        const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        note(c,size,4,native,axis);
        if (c<score) { score=c; win.snapshot(x,y,64,true,base.state.pos/8); }
      };
      compete(16,false,0); compete(32,false,0);
      if (experiment & X_LONG64) compete(32,true,0);
      if (experiment & X_RECT_WIDE) { compete(16,false,1); compete(16,false,2); }
    }
    if (macroProfile) {
      // Rank extra proposals on a stratified source sample. It only prunes the
      // encoder; the finalists compete on full clipped SSE and entropy bits.
      array<pair<I,int>,14> rank{};
      int n=0,pr[64*64];
      for (int type=5;type<19;++type) {
        if (type<=6 ? !(leftReady(x)&&topReady(y)) : type>=13 ? !leftReady(x):!topReady(y)) continue;
        reconstructProfile(x,y,type,pr);
        I e=0;
        for (int j=1;j<64;j+=3) for (int i=1+(j&1);i<64;i+=3) {
          const I d=src[size_t(y+j)*W+x+i]-pr[64*j+i];
          e+=min<I>(d*d,6*q*I(q));
        }
        rank[n++]={e,type};
      }
      sort(rank.begin(),rank.begin()+n);
      const int size=bestSide,axis=bestAxis; const bool large=bestLong;
      for (int k=0;k<min(n,2);++k) for (int variant=0;variant<2;++variant) {
        if (variant && size==16 && !axis) continue;
        const int s=variant?16:size,a=variant?0:axis,p=rank[k].second;
        const bool l=!variant && large;
        base.restore(x,y,64);
        emit(true,s,p,l,a);
        const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        note(c,s,p,l,a);
        if (c<score) { score=c; win.snapshot(x,y,64,true,base.state.pos/8); }
      }
    }
    if (kernelSearch) {
      // Prune only by the preceding ordinary RD search, not by image identity.
      const int predictor=bestPred;
      const auto compete=[&](int axis,int kernel) {
        base.restore(x,y,64);
        emit(true,32,predictor,true,axis,false,(greedyQuant&2)!=0,kernel);
        const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        if (c<score) { score=c; win.snapshot(x,y,64,true,base.state.pos/8); }
      };
      if (kernelSearch&1) { compete(1,0); compete(2,0); }
      if (kernelSearch&2) {
        if (x) compete(0,1);
        if (y) compete(0,2);
        if (x&&y) compete(0,3);
      }
    }
    if (macroQWeight) {
      const int n=bestSide,p=bestPred,a=bestAxis; const bool l=bestLong;
      for (int i=1;i<=3;++i) {
        base.restore(x,y,64);
        emit(true,n,p,l,a,false,false,0,i);
        const double cost=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        note(cost,n,p,l,a,i);
        if (cost<score) {score=cost;win.snapshot(x,y,64,true,base.state.pos/8);}
      }
    }
    if (macroLow) {
      // A low-frequency 8x8 or 4x8/8x4 lattice spans all 64x64
      // samples. Truncated interpolation still sees the full causal predictor.
      for (int axis=0;axis<=((experiment&X_RECT_WIDE)?2:0);++axis) {
        for (int pred:{0,bestPred}) {
          base.restore(x,y,64);
          emit(true,8,pred,false,axis);
          const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
          if (c<score) {score=c;win.snapshot(x,y,64,true,base.state.pos/8);}
          if (!bestPred) break;
        }
      }
    }
    if (warpSearch) {
      const auto compete=[&](int n,int p,bool l,int a,int k) {
        base.restore(x,y,64);
        emit(true,n,p,l,a,false,false,0,bestWeight,false,false,k);
        const double z=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        if (z<score) {score=z;win.snapshot(x,y,64,true,base.state.pos/8);}
      };
      for (int k=1;k<=3;++k) if (k==3 ? warpSearch&2 : warpSearch&1) {
        compete(bestSide,bestPred,bestLong,bestAxis,k);
        if (bestLong || bestAxis) compete(sampledSide,sampledPred,false,sampledAxis,k);
      }
    }
    if (railProject) {
      base.restore(x,y,64);
      emit(true,bestSide,bestPred,bestLong,bestAxis,false,false,0,bestWeight,false,true);
      const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
      if (c<score) {score=c;win.snapshot(x,y,64,true,base.state.pos/8);}
    }
    if (macroIDIF) {
      for (int n:{sampledSide,48-sampledSide}) {
        base.restore(x,y,64);
        emit(true,n,sampledPred,false,sampledAxis,false,false,0,0,true,railProject!=0);
        const double c=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
        if (c<score) {score=c;win.snapshot(x,y,64,true,base.state.pos/8);}
      }
    }
    if (detailMode) {
      base.restore(x,y,64);
      emit(true,bestSide,bestPred,bestLong,bestAxis,true,false,0,bestWeight);
      const double z=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
      if (z<score) win.snapshot(x,y,64,true,base.state.pos/8);
    }
    if (greedyQuant&2) {
      base.restore(x,y,64);
      emit(true,bestSide,bestPred,bestLong,bestAxis,false,true,0,bestWeight);
      const double z=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
      if (z<score) win.snapshot(x,y,64,true,base.state.pos/8);
    }
    win.restore(x,y,64);
  }
