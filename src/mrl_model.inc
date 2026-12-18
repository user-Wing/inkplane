  // The outer L predicts the committed inner L. Compare all legal axes
  // and slopes for the transmitted reference kind. Ties use the mode id.
  int rankDirection(AC& coder,const ExtraRefs& r,int kind,int id) const {
    constexpr int nSlope=int(sizeof(extraSlopes)/sizeof(*extraSlopes));
    const auto outer=extraReference(r.x-1,r.y-1,r.w,r.h);
    pair<int,int> order[2*nSlope];
    int n=0;
    for (int j=0;j<2*nSlope;++j) {
      const int v=2*kind*nSlope+j;
      const auto a=extraDirOf(v);
      if (!extraDirAllowed(r,a)) continue;
      int cost=0;
      for (int x=0;x<r.w;++x)
        cost+=abs(extraPredict(outer,a,x+1,0)-r.a[0].p[0][x+1]);
      for (int y=0;y<r.h;++y)
        cost+=abs(extraPredict(outer,a,0,y+1)-r.a[0].p[1][y+1]);
      int grad=0;
      for (int side=0;side<2;++side) {
        const int* p=r.a[0].p[side];
        const int* q=r.a[1].p[side];
        const int len=min(side ? r.h : r.w,min(r.a[0].end[side],r.a[1].end[side]));
        for (int k=1;k<len;++k) {
          const int along=p[k+1]-p[k]+q[k+1]-q[k];
          const int cross=p[k+1]+p[k]-q[k+1]-q[k];
          grad+=abs(side==a.axis ? a.slope*along+8*cross : a.slope*cross+8*along);
        }
      }
      const int norm=abs(a.slope);
      grad/=(norm==16?18:norm==12?14:norm==8?11:norm==5?9:8);
      cost=cost*2+grad;
      order[n++]={cost,v};
    }
    ck(n>0);
    sort(order,order+n);
    int rank=0;
    if (coder.enc) {
      while (rank<n && order[rank].second!=id) ++rank;
      ck(rank<n);
    }
    const int cx=CX_N_MRL_SLOPE+24*int(kind==0);
    // Integer odds from past direction and rank counts, local to this tile.
    if (coder.mrlPrior.empty()) coder.mrlPrior.resize(6);
    auto& count=coder.mrlPrior[kind];
    I sum[2*nSlope+1]{};
    for (int k=0;k<n;++k) {
      const int j=order[k].second%(2*nSlope);
      sum[k+1]=sum[k]+I(8+count[j])*(8+count[2*nSlope+k]);
    }
    int lo=0,hi=n;
    while (hi-lo>1) {
      int mid=(lo+hi)/2;
      const int p=int(4096*(sum[mid]-sum[lo])/(sum[hi]-sum[lo]));
      if (coder.bitCore(cx+mid-1,rank>=mid,clampi(p,1,4095))) lo=mid;
      else hi=mid;
    }
    ++count[order[lo].second%(2*nSlope)];
    if (++count[2*nSlope+lo]>=1024) for (int& v:count) v=(v+1)/2;
    return order[lo].second;
  }

  bool extraMrlGroupOK(int id) const {
    if (id>=extraDirsLegacy) return (experiment & X_NEARDIR)!=0;
    const bool blend=id<2*int(sizeof(extraSlopes)/sizeof(*extraSlopes));
    return blend ? !(experiment & X_FARONLY) : !(experiment & X_IBPONLY);
  }

  struct MrlPeer { int id=-1, n=0, state=0; };
  MrlPeer extraMrlPeer(const ExtraRefs& refs) const {
    if (railModeMap.empty()) return {};
    auto candidate=[&](int x,int y) {
      const int a=int(railModeMap[mapIdx(W,x,y)])-64;
      return a>=0 && a<extraDirs && extraMrlGroupOK(a) && extraDirAllowed(refs,extraDirOf(a)) ? a : -1;
    };
    // x,y >= 4 by syntax guard. Use existing transactional rail word storage;
    // values 1..36 still have precisely their old RAIL meaning.
    const int t=candidate(refs.x,refs.y-4),l=candidate(refs.x-4,refs.y);
    return {t>=0 ? t : l,int(t>=0)+int(l>=0),t>=0 && l>=0 ? 1+int(t==l) : 0};
  }

#include "joint_mrl.inc"
  int mrlModelCode(int id,const ExtraRefs& refs) {
    if (!(experiment & X_MRL_MODEL)) return truncCode(CX_N_MRL,extraDirsLegacy,id);
    const auto near=extraMrlPeer(refs);
    if (near.id>=0 && io.bit(CX_N_MRL_PEER+near.state,id==near.id)) return near.id;
    if (io.mirror && io.mirror->nextMirror) {
      AC* first=io.mirror;
      io.mirror=nullptr;
      const int coded=mrlTuple(id,refs,near);
      for (AC* dst=first;dst;dst=dst->nextMirror) {
        dst->bucket=B_MODE;
        swap(io,*dst);
        ck((io.jointTemplate ? jointMrl(io,refs,near,coded) : mrlTuple(coded,refs,near))==coded);
        swap(io,*dst);
      }
      io.mirror=first;
      return coded;
    }
    if (io.jointTemplate) {
      const int coded=jointMrl(io,refs,near,id);
      if (io.mirror) {
        io.mirror->bucket=B_MODE;
        ck(io.mirror->jointTemplate && jointMrl(*io.mirror,refs,near,coded)==coded);
      }
      return coded;
    }
    AC* out=io.mirror && io.mirror->jointTemplate?io.mirror:nullptr;
    if (out) io.mirror=nullptr;
    const int coded=mrlTuple(id,refs,near);
    if (out) {
      io.mirror=out;
      out->bucket=B_MODE;
      ck(jointMrl(*out,refs,near,coded)==coded);
    }
    return coded;
  }
  int mrlTuple(int id,const ExtraRefs& refs,const MrlPeer& near) {
    constexpr int sl=int(sizeof(extraSlopes)/sizeof(*extraSlopes));
    auto v=extraDirOf(id);
    const auto base=near.id>=0 ? extraDirOf(near.id) : ExtraDir{};
    const int previous=near.id>=0 ? near.id%sl : sl/2;
    const bool nearOnly=(experiment & X_NEARDIR) && io.bit(CX_R10_NEAR+int(near.id>=0)
                                             +2*int(near.id>=extraDirsLegacy),id>=extraDirsLegacy);
    if (nearOnly) { v.distance=1; v.mix=0; }
    else if (!(experiment & X_FARONLY)) {
      const bool ibp=(experiment & X_IBPONLY) || io.bit(CX_N_MRL_TUPLE+int(base.mix==2),v.mix==2);
      if (ibp) { v.distance=1; v.mix=2; }
      else { v.distance=2+io.bit(CX_N_MRL_TUPLE+2+int(base.distance==3),v.distance==3);
             v.mix=io.bit(CX_N_MRL_TUPLE+4+int(base.mix==1),v.mix==1); }
    } else {
      v.distance=2+io.bit(CX_N_MRL_TUPLE+2+int(base.distance==3),v.distance==3);
      v.mix=io.bit(CX_N_MRL_TUPLE+4+int(base.mix==1),v.mix==1);
    }
    const int kind=nearOnly ? 5 : v.mix==2 ? 0 : 1+2*(v.distance-2)+v.mix;
    if (io.templateMRL) {
      const int coded=rankDirection(io,refs,kind,id);
      if (io.mirror) {
        io.mirror->bucket=B_MODE;
        ck(rankDirection(*io.mirror,refs,kind,coded)==coded);
      }
      return coded;
    }
    // Consume the old direction once without copying its bits into the new stream.
    AC* dst=io.mirror && io.mirror->templateMRL ? io.mirror : nullptr;
    if (dst) io.mirror=nullptr;
    const auto& e=refs.a[v.distance-1];
    int possible=0;
    for (int a=0;a<2;++a) if (extraDirAllowed(refs,{a,0,v.distance,v.mix})) possible|=1<<a;
    ck(possible!=0);
    v.axis=possible==3 ? base.axis^io.bit(CX_N_MRL_TUPLE+6+int(near.id>=0),v.axis!=base.axis) : int(possible==2);
    const int pivot=near.id>=0 && v.axis==base.axis ? previous : sl/2;
    const int delta=stepBoundedSigned(io,id%sl-pivot,-pivot,sl-1-pivot,CX_N_MRL_SLOPE+24*int(near.id>=0 && v.axis==base.axis));
    (void)e;
    const int coded=(2*kind+v.axis)*sl + pivot + delta;
    if (dst) {
      io.mirror=dst;dst->bucket=B_MODE;
      ck(rankDirection(*dst,refs,kind,coded)==coded);
    }
    return coded;
  }
