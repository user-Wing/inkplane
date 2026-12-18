  struct IbcPick { int dx=0,dy=0; int dc=0; };
  // Encoder-only source descriptor index. Static positions, not a mutable
  // reconstruction dictionary, so failed partition trials cannot pollute it.
  vector<vector<int>> ibcIndex;
  int ibcHash(int x,int y) const {
    const int* s=&src[size_t(y)*W+x];
    const int a=s[0], b=s[3], c=s[3*W], e=s[3*W+3];
    const int base=clampi(a/32,0,31);
    const auto delta=[&](int v){return clampi(rnd(v-a,32)+4,0,8);};
    return base+32*(delta(b)+9*(delta(c)+9*delta(e)));
  }
  void ibcPrepare() {
    if (!ibcIndex.empty()) return;
    ibcIndex.resize(32*9*9*9);
    for (int j=0;j+4<=h;j+=4) for (int i=0;i+4<=w;i+=4)
      ibcIndex[ibcHash(i,j)].push_back(j*W+i);
  }
  bool ibcValid(int x,int y,int bw,int bh,IbcPick b) const {
    const int rx=x+b.dx,ry=y+b.dy;
    if (rx<0 || ry<0 || rx+bw>w || ry+bh>h || (b.dx>-bw && b.dy>-bh)) return false;
    for (int j=ry&~3;j<ry+bh;j+=4) for (int i=rx&~3;i<rx+bw;i+=4)
      if (modeMap[mapIdx(W,i,j)]==0xFF) return false;
    return true;
  }
  int ibcBias(int x,int y,int bw,int bh,IbcPick a) const {
    if (!a.dc) return 0;
    I d=0; int n=0;
    const int rx=x+a.dx,ry=y+a.dy;
    for (int i=0;i<bw && y>=4 && ry>=4;++i) {
      if (modeMap[mapIdx(W,rx+i,ry-1)]==0xFF) continue;
      d+=ref(x+i,y-1)-ref(rx+i,ry-1); ++n;
    }
    for (int j=0;j<bh && x>=4 && rx>=4;++j) {
      if (modeMap[mapIdx(W,rx-1,ry+j)]==0xFF) continue;
      d+=ref(x-1,y+j)-ref(rx-1,ry+j); ++n;
    }
    return n ? clampi(rnd(d,n),-q,q) : 0;
  }
#include "ibc_model.inc"
  bool extraIbcEligible(int x,int y,int bw,int bh) const {
    if (min(bw,bh)<8 || (x<bw && y<bh)) return false;
    int lo=mx,hi=0;
    if (x) for (int j=0;j<bh;j+=4) {const int a=ref(x-1,y+j);lo=min(lo,a);hi=max(hi,a);}
    if (y) for (int i=0;i<bw;i+=4) {const int a=ref(x+i,y-1);lo=min(lo,a);hi=max(hi,a);}
    return hi-lo>=max(16,q/3);
  }
  array<IbcPick,3> ibcShortlist(int x,int y,int bw,int bh) {
#ifdef IPL_COPY
    auto proposals=priorDir.copyMode?priorDir.getCopy(x,y,bw,bh):0;
    if(!(experiment&X_IBC_1PX))proposals=0;
#endif
    I best[3]={INT64_MAX,INT64_MAX,INT64_MAX}; array<IbcPick,3> out{};
    const int modes=(experiment & X_IBC_LS) ? 3 : 2;
    const auto test=[&](int rx,int ry) {
      IbcPick a{rx-x,ry-y,false};
      if (!ibcValid(x,y,bw,bh,a)) return;
      // Reward nearby vectors in the proposal; final selection includes the
      // actual coded displacement, prediction and quantized residuals.
      const I rate=(abs(a.dx)>bw)+(abs(a.dy)>bh)+(abs(a.dx)+abs(a.dy))/64;
      for (int dc=0;dc<modes;++dc) {
        a.dc=dc;
        const auto m=ibcModel(x,y,bw,bh,a);
        if (dc && abs(m.offset)<4 && m.gain==256) continue;
        I sse=I(q)*q*(min(I(12),rate)+2*int(((a.dx|a.dy)&3)!=0))/3;
        for (int j=1;j<bh && sse<best[dc];j+=3) for (int i=1;i<bw;i+=3) {
          const I d=src[size_t(y+j)*W+x+i]-ibcValue(m,rx+i,ry+j);
          sse+=d*d;
        }
        if (sse<best[dc]) {best[dc]=sse;out[dc]=a;}
      }
    };
#ifdef IPL_COPY
    if(proposals){
      for (int j=0;j<8;j++){
        int id=int((proposals>>(8*j))&255)-1;if(id<0)break;
        auto off=hot::offset(id,bw,bh);
        test(x+off.dx,y+off.dy);++priorDir.refTrials;
      }
      if(best[0]!=INT64_MAX){
        ++priorDir.matched;
        if(priorDir.copyMode==1)return out;
        if(priorDir.copyMode==3){
          const auto a=out[0];
          for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)
            if(dx||dy)test(x+a.dx+dx,y+a.dy+dy);
          return out;
        }
      }
    }
#endif
    ibcPrepare();
    for (int scale:{1,2,3,4}) {
      test(x-scale*bw,y); test(x,y-scale*bh); test(x-scale*bw,y-bh); test(x+bw,y-scale*bh);
    }
    const int key=ibcHash(x+bw/2,y+bh/2);
    const int cur=y*W+x;
    for (int shift:{0,-1,1}) {
      if ((key%32==0 && shift<0) || (key%32==31 && shift>0)) continue;
      const auto& refs=ibcIndex[key+shift];
      const auto pivot=lower_bound(refs.begin(),refs.end(),cur);
      const auto n=pivot-refs.begin();
      for (int k=1;k<=12 && k<=n;++k) {
        const int val=*(pivot-k);
        test((val%W)-bw/2,(val/W)-bh/2);
      }
      for (int k=1;k<=5 && k<n;++k) {
        const int val=refs[(n-1)*k/5];
        test((val%W)-bw/2,(val/W)-bh/2);
      }
    }
    if (experiment & X_IBC_1PX) {
      const auto seed=out;
      for (const auto a:seed) if (a.dx || a.dy) {
        for (int dy=-2;dy<=2;++dy) for (int dx=-2;dx<=2;++dx)
          if (dx || dy) test(x+a.dx+dx,y+a.dy+dy);
      }
    }
    return out;
  }
  IbcPick legacyVector(AC& coder,int x,int y,int bw,int bh,IbcPick a,bool* fineBit=nullptr) const {
    const bool above=y>=bh && (x<bw || coder.bit(CX_N_IBC,a.dy<=-bh));
    const bool fine=(experiment & X_IBC_1PX) && coder.bit(CX_N_REFINE+int(above),((a.dx|a.dy)&3)!=0);
    const int p=fine ? 1 : 4;
    const int cx=fine ? CX_N_DIAG : CX_N_IBC_DX, cy=fine ? CX_N_DIAG+24 : CX_N_IBC_DY;
    if (above) {
      a.dy=-bh-p*stepBoundedUnsigned(coder,(-a.dy-bh)/p,(y-bh)/p,cy);
      a.dx=p*stepBoundedSigned(coder,a.dx/p,-x/p,(w-x-bw)/p,cx);
    } else {
      ck(x>=bw);
      a.dx=-bw-p*stepBoundedUnsigned(coder,(-a.dx-bw)/p,(x-bw)/p,cx);
      a.dy=p*stepBoundedSigned(coder,a.dy/p,-y/p,(h-y-bh)/p,cy);
    }
    if (fineBit) *fineBit=fine;
    return a;
  }
#include "template_ibc.inc"
  void extraIbc(int x,int y,int bw,int bh,int fallback,IbcPick a) {
    io.bucket=B_MODE;
    {
      NtPhaseScope tag(io.ntTrace,ntIbcMode);
      AC* out=io.mirror && io.mirror->motionTemplate ? io.mirror : nullptr;
      if (out) io.mirror=nullptr;
      bool fine=false;
      a=io.motionTemplate?templateVector(io,x,y,bw,bh,a):legacyVector(io,x,y,bw,bh,a,&fine);
      if (out) {
        io.mirror=out;out->bucket=B_MODE;
        const auto other=templateVector(*out,x,y,bw,bh,a);
        ck(other.dx==a.dx && other.dy==a.dy);
      }
      const bool refined=((a.dx|a.dy)&3)!=0;
      if (io.motionTemplate) fine=refined;
      if ((experiment & X_IBC_LS) && io.bit(CX_N_REFINE+2+int(fine),a.dc==2,out?CX_N_REFINE+2+int(refined):-1)) a.dc=2;
      else a.dc=io.bit(CX_N_IBC+1,a.dc==1);
    }
    ck(ibcValid(x,y,bw,bh,a));
    const auto m=ibcModel(x,y,bw,bh,a);
    int pr[1024];
    for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
      pr[j*bw+i]=ibcValue(m,x+a.dx+i,y+a.dy+j);
    NtFamilyScope family(io.ntTrace,ntIbc);
    codeLeaf(x,y,bw,bh,0,pr);
    leafHistory(x,y,bw,bh,fallback);
  }
