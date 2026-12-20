  // Traditional intra alternatives. Every reference outside the immediate edge
  // must belong to an already committed 4x4 cell. Use local tile coordinates.
  struct ExtraRefs { int x, y, w, h; RailEdges a[3]; };
  struct ExtraDir { int axis=0, slope=0, distance=1, mix=0; };
  static constexpr int extraSlopes[]={-16,-12,-8,-5,-2,0,2,5,8,12,16};

  ExtraRefs extraReference(int x,int y,int bw,int bh) const {
    ExtraRefs r{x,y,bw,bh,{}};
    for (int offset=1;offset<=3;++offset) for (int axis=0;axis<2;++axis) {
      auto& e=r.a[offset-1];
      const int len=axis ? bh : bw, side=axis ? bw : bh;
      e.p[axis][0]=ref(x-offset,y-offset);
      for (int u=0;u<len+2*side+2;++u) {
        const int px=axis ? x-offset : x+u, py=axis ? y+u : y-offset;
        if (px>=w || py>=h || modeMap[mapIdx(W,px,py)]==0xFF) break;
        e.p[axis][u+1]=ref(px,py);
        ++e.end[axis];
      }
    }
    return r;
  }

  int r9Interp(const int* edge,int len,int z) const {
    if (!(experiment & X_IDIF)) return railInterp(edge,len,z);
    const int k=z>=0 ? z/8 : -((-z+7)/8), f=z-8*k;
    const auto at=[&](int i) {return edge[clampi(i,-1,len-1)+1];};
    if (!f) return at(k);
#include "avm_idif.inc"
    const int l=at(k),r=at(k+1);
    return clampi(rnd(a[f][0]*at(k-1)+a[f][1]*l+a[f][2]*r+a[f][3]*at(k+2),128),min(l,r),max(l,r));
  }
  int extraProjection(const ExtraRefs& r,int axis,int slope,int distance,int u,int v) const {
    const auto& e=r.a[distance-1];
    const int z=8*u-slope*(v+distance);
    // At the far corner use the opposite projected edge only if it is causal.
    if (slope>0 && z < -8 && e.end[axis^1]) {
      const int z2=8*v-rnd(64*(u+distance),slope);
      return r9Interp(e.p[axis^1],e.end[axis^1],z2);
    }
    return r9Interp(e.p[axis],e.end[axis],z);
  }

  int extraPredict(const ExtraRefs& r,ExtraDir dir,int i,int j) const {
    const int u=dir.axis ? j : i,v=dir.axis ? i : j;
    const int pr=extraProjection(r,dir.axis,dir.slope,dir.distance,u,v);
    if (dir.mix==1) return (pr+extraProjection(r,dir.axis,dir.slope,1,u,v)+1)/2;
    if (dir.mix==2) {
      // IBP-inspired: combine different axes from nearest lines, with more
      // opposite-edge weight close to that edge. Not AVM's angle weights.
      const int second=extraProjection(r,dir.axis^1,dir.slope<0 ? dir.slope : 0,1,v,u);
      const int w=clampi(rnd(24*(v+1),u+v+2),2,18);
      return ((32-w)*pr+w*second+16)/32;
    }
    return pr;
  }

  bool extraDirAllowed(const ExtraRefs& r,ExtraDir a) const {
    return r.a[a.distance-1].end[a.axis]>=(a.axis ? r.h : r.w) &&
           (a.mix!=2 || r.a[0].end[a.axis^1]>=(a.axis ? r.w : r.h));
  }

  static ExtraDir extraDirOf(int v) {
    const int sl=sizeof(extraSlopes)/sizeof(*extraSlopes);
    const int kind=v/(2*sl);
    if (kind==5) return {v/sl%2,extraSlopes[v%sl],1,0};
    return {v/sl%2,extraSlopes[v%sl],kind==0 ? 1 : 2+(kind-1)/2,
            kind==0 ? 2 : (kind-1)%2};
  }

#include "mrl_model.inc"
  struct ExtraRank { I score=INT64_MAX; int arg=-1; };
  static constexpr int extraDirsLegacy=5*2*int(sizeof(extraSlopes)/sizeof(*extraSlopes));
  static constexpr int extraDirs=extraDirsLegacy+2*int(sizeof(extraSlopes)/sizeof(*extraSlopes));
  array<ExtraRank,6> extraDirShortlist(const ExtraRefs& r) const {
    array<ExtraRank,6> best{};
    if((route&49152) && r.w==r.h && speedBudget>=4 && !cautious){
      auto p=hint(r.x,r.y,r.w);
      if(p&&p->angle&&p->cls>=2&&(p->certain||(route&32768))){
        for(int arg:{int(p->angle)-1,int(p->runner)-1}){
          if(arg<0||!extraMrlGroupOK(arg)||!extraDirAllowed(r,extraDirOf(arg)))continue;
          ++routes[20];
          if(!p->certain)++routes[21];
          best[0]={0,arg};return best;
        }
      }
      ++routes[22];
    }
    // Split the shortlist into far/near-far and different-axis blend, plus an
    // AC-only score so a one-coefficient mean fix won't eliminate a direction.
    const int stride=max(r.w,r.h)>=16 ? 4 : 2;
    // Use the two best source-only SATD angles and their neighbours. A
    // reconstructed predictor still competes on the actual coded bits.
    unsigned angles=0;
    if (activity.ranked) {
      const int rows=min(activity.rows,(r.y+r.h+7)/8),cols=min(activity.cols,(r.x+r.w+7)/8);
      for (int j=r.y/8;j<rows;++j) for (int i=r.x/8;i<cols;++i) {
        const unsigned d=activity.cells[j*activity.stride+i].detail;
        for (int shift:{10,26}) {
          const unsigned k=(d>>shift)&31;
          if (!k) continue;
          const int axis=(k-1)/8, index=(k-1)%8+2;
          angles|=(fastPath ? 2u : 7u)<<(axis*11+index-1);
        }
      }
    }
    // One RD slot uses the near-edge blend group first.
    for (int id=0;id<(speedBudget>=4 ? 22 : extraDirs);++id) {
      if (angles && !(angles & (1u<<(id%22)))) continue;
      const auto a=extraDirOf(id);
      if (!extraMrlGroupOK(id) || !extraDirAllowed(r,a)) continue;
      I sum=0,sse=0,n=0;
      for (int j=0;j<r.h;j+=stride) for (int i=0;i<r.w;i+=stride) {
        const I e=src[size_t(r.y+j)*W+r.x+i]-extraPredict(r,a,i,j);
        sse+=e*e; sum+=e; ++n;
      }
      const int grp=id>=extraDirsLegacy ? 5 : a.mix==2 ? 0 : 1+a.mix;
      if (sse<best[grp].score) best[grp]={sse,id};
      const I ac=n*sse-sum*sum;
      const int j=3+(a.mix==2);
      if (ac<best[j].score) best[j]={ac,id};
    }
    return best;
  }

  bool extraMrlEligible(int x,int y,int bw,int bh) const {
    if (x<4 || y<4 || max(bw,bh)<8) return false;
    int lo=mx,hi=0;
    for (int i=0;i<bw;i+=2) {
      const int z=ref(x+i,y-1); lo=min(lo,z); hi=max(hi,z);
    }
    for (int j=0;j<bh;j+=2) {
      const int z=ref(x-1,y+j); lo=min(lo,z); hi=max(hi,z);
    }
    return hi-lo>=max(12,q/3);
  }

  void extraMrl(int x,int y,int bw,int bh,int fallback,int id,const ExtraRefs& r) {
    io.bucket=B_MODE;
    id=ntTagged(io.ntTrace,ntMrlMode,[&]{return mrlModelCode(id,r);});
    const auto a=extraDirOf(id);
    ck(extraDirAllowed(r,a));
    int pr[1024];
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) pr[j*bw+i]=extraPredict(r,a,i,j);
    NtFamilyScope family(io.ntTrace,ntMrl);
    codeLeaf(x,y,bw,bh,0,pr);
    leafHistory(x,y,bw,bh,fallback,(experiment & X_MRL_MODEL) ? uint8_t(64+id) : 0);
  }

  struct PaletteFit { int n=0; array<int,4> centers{}; array<int,1024> index{}; };
  static int paletteClosest(const PaletteFit& p,int v) {
    int k=0;
    for (int i=1;i<p.n;++i) if (abs(v-p.centers[i])<abs(v-p.centers[k])) k=i;
    return k;
  }

  PaletteFit paletteFit(int x,int y,int bw,int bh,int n,bool dominant) const {
    const int count=bw*bh;
    int vals[1024];
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) vals[j*bw+i]=src[size_t(y+j)*W+x+i];
    sort(vals,vals+count);
    if (vals[count-1]-vals[0]<max(8,q/4)) return {};
    PaletteFit p; p.n=n;
    if (dominant) {
      // Count dominant levels on a narrow lattice, then Lloyd-refine using exact
      // samples. Bound candidate work; never signal an uninitialized centroid.
      array<int,256> f{};
      for (int k=0;k<count;++k) ++f[vals[k]>>2];
      for (int k=0;k<n;++k) {
        const auto it=max_element(f.begin(),f.end());
        if (*it<=0) return {};
        const int c=int(it-f.begin());
        p.centers[k]=4*c+2;
        for (int j=max(0,c-1);j<=min(255,c+1);++j) f[j]=0;
      }
    } else {
      for (int k=0;k<n;++k) p.centers[k]=vals[(count-1)*(2*k+1)/(2*n)];
      p.centers[0]=vals[0]; p.centers[n-1]=vals[count-1];
    }
    for (int turn=0;turn<4;++turn) {
      array<int,4> sums{},num{};
      for (int k=0;k<count;++k) {
        const int a=paletteClosest(p,vals[k]); sums[a]+=vals[k]; ++num[a];
      }
      for (int k=0;k<n;++k) if (num[k]) p.centers[k]=rnd(sums[k],num[k]);
    }
    sort(p.centers.begin(),p.centers.begin()+n);
    p.n=int(unique(p.centers.begin(),p.centers.begin()+n)-p.centers.begin());
    if (p.n<2) return {};
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
      p.index[j*bw+i]=paletteClosest(p,src[size_t(y+j)*W+x+i]);
    return p;
  }

  void extraPalette(int x,int y,int bw,int bh,int dc,int fallback,const PaletteFit& want) {
    PaletteFit p=want;
    io.bucket=B_MODE;
    {
      NtPhaseScope tag(io.ntTrace,ntPalColors);
      p.n=2+truncCode(CX_N_PALETTE,3,p.n-2);
      // Encode the middle color around causal DC. Subsequent colors are ordered;
      // adjacent positive gaps are previous-gap predicted for larger palettes.
      const int mid=(p.n-1)/2;
      p.centers[mid]=dc+stepBoundedSigned(io,p.centers[mid]-dc,-dc,mx-dc,CX_N_PAL_LEVEL);
      for (int k=mid-1;k>=0;--k) {
        const int end=p.centers[k+1]-1,base=max(k,end-q/2);
        ck(end>=k);
        p.centers[k]=base+stepBoundedSigned(io,p.centers[k]-base,k-base,end-base,CX_N_PAL_DIFF);
      }
      for (int k=mid+1;k<p.n;++k) {
        const int start=p.centers[k-1]+1,end=mx-(p.n-1-k),base=min(end,start+q/2);
        ck(start<=end);
        p.centers[k]=base+stepBoundedSigned(io,p.centers[k]-base,start-base,end-base,CX_N_PAL_DIFF+24);
      }
    }
    int pr[1024];
    {
      NtPhaseScope tag(io.ntTrace,ntPalMap);
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const int k=j*bw+i;
        const int l=i ? p.index[k-1] : -1, t=j ? p.index[k-bw] : -1;
        const int tl=i&&j ? p.index[k-bw-1] : -1;
        const int a=l<0 ? t : t<0 || l==t || t==tl ? l : t;
        int v=p.index[k];
        if (a<0) v=truncCode(CX_N_PAL_MAP+9,p.n,v);
        else if (io.bit(CX_N_PAL_MAP+int(l>=0 && t>=0)+int(l==t)*2+(p.n-2)*3,v!=a)) {
          const int z=truncCode(CX_N_PAL_MAP+12,p.n-1,v-(v>a));
          v=z+(z>=a);
        } else v=a;
        p.index[k]=v;
        pr[k]=p.centers[v];
      }
    }
    NtFamilyScope family(io.ntTrace,ntPalette);
    codeLeaf(x,y,bw,bh,0,pr);
    leafHistory(x,y,bw,bh,fallback);
  }

  void extraDpcm(int x,int y,int bw,int bh,int fallback,int arg) {
    io.bucket=B_MODE;
    arg=ntTagged(io.ntTrace,ntDpcmMode,[&]{return io.fixed(CX_N_DPCM,2,arg);});
    const bool horizontal=arg&1;
    const int step=max(1,(arg&2) ? q/2 : (3*q+2)/4);
    int co[1024]{}, qs[1024]; fill_n(qs,bw*bh,step);
    if (enc) {
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const int a=x+i,b=y+j;
        const int pr=ref(a-int(horizontal),b-int(!horizontal));
        const int lv=rnd(src[size_t(b)*W+a]-pr,step);
        co[j*bw+i]=lv;
        rec[size_t(b)*W+a]=clampi(pr+lv*step,0,mx);
      }
    }
    NtFamilyScope family(io.ntTrace,ntDpcm);
    const auto zz=scanOf(bw,bh);
    {
      NtCoeffScope scope(io.ntTrace,bw,bh,2,bw*bh);
      const int any=codeCoeffs(bw,bh,nbrCtx(x,y),co,qs,zz,false,x,y);
      scope.nonempty(any);
      nz[mapIdx(W,x,y)]=uint8_t(any);
    }
    if (!enc) for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
      const int a=x+i,b=y+j;
      const int pr=ref(a-int(horizontal),b-int(!horizontal));
      rec[size_t(b)*W+a]=clampi(pr+co[j*bw+i],0,mx);
    }
    leafHistory(x,y,bw,bh,fallback);
  }

#include "ibc.inc"
  bool extraLeaf(int x,int y,int bw,int bh,int dc,int fallback) {
    if (!lumaExperiment || x+bw>w || y+bh>h) return false;
    int ids[4],n=0,mask=0;
    if ((experiment & X_MRL) && extraMrlEligible(x,y,bw,bh)) { ids[n++]=0; mask|=1; }
    if ((experiment & X_PALETTE) && max(bw,bh)>=8) { ids[n++]=1; mask|=2; }
    if ((experiment & X_DPCM) && x && y && max(bw,bh)<=16) { ids[n++]=2; mask|=4; }
    if ((experiment & X_IBC) && extraIbcEligible(x,y,bw,bh)) { ids[n++]=3; mask|=8; }
    if (!n) return false;
    const bool newGrammar=experiment & (X_MRL_MODEL | X_IBC);
    int peers=0;
    if (x>=4 && y>=4 && (experiment & X_MRL_MODEL) && !railModeMap.empty()) {
      peers=int(railModeMap[mapIdx(W,x-4,y)]>=64)+int(railModeMap[mapIdx(W,x,y-4)]>=64);
    }
    const auto select=[&](bool use) {
      io.bucket=B_MODE;
      return ntTagged(io.ntTrace,ntNewUse,[&]{return io.bit((newGrammar ? CX_N_USE6+12*mask+4*peers : CX_N_USE+4*mask)+sizeCls(max(bw,bh)),use);})!=0;
    };
    auto tool=[&](int k) {
      io.bucket=B_MODE;
      return ids[ntTagged(io.ntTrace,ntNewID,[&]{return truncCode(newGrammar ? CX_N_ID6+3*mask : CX_N_ID+2*mask,n,k);})];
    };
    auto emit=[&](int id,int arg,const PaletteFit& palette,const ExtraRefs* refs,IbcPick ibc) {
      if (id==0) { if (refs) extraMrl(x,y,bw,bh,fallback,arg,*refs);
                   else extraMrl(x,y,bw,bh,fallback,arg,extraReference(x,y,bw,bh)); }
      else if (id==1) extraPalette(x,y,bw,bh,dc,fallback,palette);
      else if (id==2) extraDpcm(x,y,bw,bh,fallback,arg);
      else extraIbc(x,y,bw,bh,fallback,ibc);
    };
    if (!enc) {
      if (select(false)) { emit(tool(0),0,{},nullptr,{}); return true; }
      return false;
    }
    if(screen>=6){
      auto h=hint(x,y,bw);
      if(!(ties&128) || !h || h->cls<2 || h->span<=q || bw<16){select(false);return false;}
    }
    if (speedBudget>=4 && activity.cells) {
      const auto s=activity.block(x,y,bw,bh);
      if (s.high-s.low<=q/2 || (speedBudget==5 && (s.line<s.noise || bw<16))) {
        select(false);
        return false;
      }
    }
    if(candidate>=3 && cheapTrial(x,y,bw,bh)){++routes[20];select(false);return false;}
    if(route && !(mask&8) && skipMrl(x,y,bw)){select(false);return false;}
    auto& entry=extraTrials.entry;
    auto& winner=extraTrials.winner;
    entry.p=winner.p=this;
    entry.snapshot(x,y,bw,true,SIZE_MAX,bh);
    const double before=io.rdBits();
    select(false);
    chromaLeafOld(x,y,bw,bh,dc,fallback);
    double cost=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-before);
    if (fastIntra && cost<=double(bw*bh)*q*q/(bw==32?65:44)) return true;
    winner.snapshot(x,y,bw,true,entry.state.pos/8,bh);
    auto test=[&](int k,int arg,const PaletteFit& palette,const ExtraRefs* refs,IbcPick ibc={}) {
      entry.restore(x,y,bw);
      select(true);
      emit(tool(k),arg,palette,refs,ibc);
      const double s=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-before);
      if (s<cost) { cost=s; winner.snapshot(x,y,bw,true,entry.state.pos/8,bh); }
    };
    for (int k=0;k<n;++k) {
      entry.restore(x,y,bw);
      if (ids[k]==0) {
        if(route && (mask&8) && skipMrl(x,y,bw))continue;
        const auto refs=extraReference(x,y,bw,bh);
        bool tested[extraDirs]{};
        if (experiment & X_MRL_MODEL) {
          const int p=extraMrlPeer(refs).id;
          if (p>=0) {tested[p]=true; test(k,p,{},&refs);}
        }
        int remaining=speedBudget==1?2:speedBudget?1:extraDirs;
        for (const auto p:extraDirShortlist(refs)) if (p.arg>=0 && !tested[p.arg]) {
          if (!remaining--) break;
          tested[p.arg]=true; test(k,p.arg,{},&refs);
        }
      } else if (ids[k]==1) {
        // Source-only coarse gate saves search, never changes decoder syntax.
        if (activity.cells) {
          const auto s=activity.block(x,y,bw,bh);
          if (s.high-s.low<max(8,q/3) || (s.noise>q/2 && s.line<s.noise)) continue;
        }
        for (int count=2;count<=4;++count) for (bool dominant:{false,true}) {
          const auto p=paletteFit(x,y,bw,bh,count,dominant);
          if (p.n>=2) test(k,0,p,nullptr);
        }
      } else if (ids[k]==3) {
        if(route&32){
          auto h=hint(x,y,bw);
          if(!h||!h->win||bw!=8||bh!=8)continue;
          int j=h->copy,d=pipe2::dist(j);
          IbcPick a{j&1?0:-d,j&1?-d:0,0};
          if(ibcValid(x,y,bw,bh,a)){++routes[11];test(k,0,{},nullptr,a);}
          continue;
        }
        const auto copy=ibcShortlist(x,y,bw,bh);
        for (auto a:copy) if (a.dx || a.dy) {
          test(k,0,{},nullptr,a);
          if (speedBudget>=2) break;
        }
      } else {
        if (activity.cells) {
          const auto s=activity.block(x,y,bw,bh);
          if (s.high-s.low<max(8,q/3) || s.noise>q/2) continue;
        }
        for (int a=0;a<4;++a) test(k,a,{},nullptr);
      }
    }
    winner.restore(x,y,bw);
    return true;
  }
