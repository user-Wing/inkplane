// Multi-hypothesis causal CfL / cross-plane prediction. Regression trains
// only on reconstructed top/left samples of the target plane. The input Y
// and, for V, U planes are already committed. No pixels/coefficients from
// the undecoded target rectangle enter a decoder-side fit.
  bool jointCfL=false;
#ifdef IPL_HINGE
  static constexpr int featureCount=9;
#elif defined(IPL_MH1)
  static constexpr int featureCount=6;
#else
  static constexpr int featureCount=4;
#endif
  Trials jointCfLTrials;
  bool jointCflLeaf(int x,int y,int bw,int bh,int dc,int fallback) {
    if (!jointCfL || !(x||y) || !lumaQ3 || max(bw,bh)<8 || x+bw>w || y+bh>h) return false;
    const bool second=chromaUQ3!=nullptr;
    const auto sample=[&](const vector<uint16_t>& p,int i,int j) {
      return (int(p[size_t(clampi(j,0,h-1))*w+clampi(i,0,w-1)])+4)>>3;
    };
#ifdef IPL_HINGE
    // Choose the hinge from reconstructed causal luma. The two affine
    // segments meet at pivot. A second response isolates a colour step.
    int totalY=0,countY=0;
    if(y)for(int i=0;i<bw;++i){totalY+=sample(*lumaQ3,x+i,y-1);++countY;}
    if(x)for(int j=0;j<bh;++j){totalY+=sample(*lumaQ3,x-1,y+j);++countY;}
    int pivot=rnd(totalY,countY);
#endif
    const auto features=[&](int i,int j) {
      const auto& l=*lumaQ3;
      const int z=sample(l,i,j),v=z-512;
      return array<int,featureCount>{z,rnd(4*z-sample(l,i-1,j)-sample(l,i+1,j)-sample(l,i,j-1)-sample(l,i,j+1),4),
                         rnd(I(v)*v,512),second?sample(*chromaUQ3,i,j):0
#ifdef IPL_MH1
                         ,rnd(sample(l,i+1,j)-sample(l,i-1,j),2),
                         rnd(sample(l,i,j+1)-sample(l,i,j-1),2)
#endif
#ifdef IPL_HINGE
                         ,abs(z-pivot),clampi((z-pivot)*4,-64,64)
                         ,second?rnd(I(v)*(sample(*chromaUQ3,i,j)-512),256):0
#endif
                         };
    };
    struct Fit {int a,b,u,v,dc,k;};
    I sum[featureCount]{},g[featureCount]{},gg[featureCount]{},s0[featureCount]{};
    I n=0,c=0;
    const auto add=[&](int i,int j) {
      const auto f=features(i,j);const int z=ref(i,j);
      for (int k=0;k<featureCount;++k) {
        sum[k]+=f[k];g[k]+=I(f[k])*z;gg[k]+=I(f[k])*f[k];s0[k]+=I(f[k])*f[0];
      }
      ++n;c+=z;
    };
    if (y) for (int i=0;i<bw;++i) add(x+i,y-1);
    if (x) for (int j=0;j<bh;++j) add(x-1,y+j);
    // Add a farther line only when the causal reference exists; this uses
    // predecided neighbor samples in the target plane, not future top-right.
    if (y>=4) for (int i=0;i<bw;i+=2) add(x+i,y-2);
    if (x>=4) for (int j=0;j<bh;j+=2) add(x-2,y+j);
    const auto scale=[&](I z,I p,I t) {return I(rnd(n*z-p*t,n*n));};
    const I var=scale(gg[0],sum[0],sum[0]);
    if (var<16 && (!second || scale(gg[3],sum[3],sum[3])<16)) return false;
    const I yy=var+10, yc=scale(g[0],sum[0],c);
    Fit fs[featureCount-1]{};int nf=0;
    for (int k=1;k<featureCount;++k) {
      if (k==3 && !second) continue;
#ifdef IPL_HINGE
      if(k>=6 && (n<16||var<100||(k==8&&!second)))continue;
#endif
      if (k>=4 && (n<12 || var<16)) continue;
      const I vv=scale(gg[k],sum[k],sum[k]);
      if (vv<(k==1?3:10)) continue;
      const I zz=vv+(k==1?12:18), yz=scale(s0[k],sum[0],sum[k]), zc=scale(g[k],sum[k],c);
      const I det=yy*zz-yz*yz;
      if (det<=128) continue;
      const int a=clampi(rnd(256*(yc*zz-zc*yz),det),-384,384);
      const int b=clampi(rnd(256*(zc*yy-yc*yz),det),-384,384);
      if (abs(b)<6 || abs(a)+abs(b)<18) continue;
      fs[nf++]={a,b,rnd(sum[0],n),rnd(sum[k],n),rnd(c,n),k};
    }
    if (!nf) return false;
    const int cx=NCTX_R18+85+4*int(second)+sizeCls(max(bw,bh));
    const auto choice=[&](int idx) {
      io.bucket=B_MODE;
      return ntTagged(io.ntTrace,ntJointCfl,[&] {
        if (!io.bit(cx,idx>=0)) return -1;
        return nf>1 ? truncCode(NCTX_R18+93+4*int(second),nf,max(0,idx)) : 0;
      });
    };
    const auto emit=[&](int idx) {
      if (idx<0) {
        if (!crossChromaLeaf(x,y,bw,bh,dc,fallback) && !blockCflLeaf(x,y,bw,bh,dc,fallback))
          chromaLeafOld(x,y,bw,bh,dc,fallback);
        return;
      }
      const Fit f=fs[idx];
      int pred[32*32];
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const auto a=features(x+i,y+j);
        pred[j*bw+i]=clampi(f.dc+rnd(I(f.a)*(a[0]-f.u)+I(f.b)*(a[f.k]-f.v),256),0,mx);
      }
      NtFamilyScope scope(io.ntTrace,ntJointCflFamily);
      codeLeaf(x,y,bw,bh,0,pred);
      leafHistory(x,y,bw,bh,fallback);
    };
    if (!enc) {emit(choice(-1)); return true;}
    auto& entry=jointCfLTrials.entry;auto& winner=jointCfLTrials.winner;
    entry.p=winner.p=this;entry.snapshot(x,y,bw,true,SIZE_MAX,bh);
    const double rate=io.rdBits();
    double best=HUGE_VAL;
    for (int k=-1;k<((blockTools&24)?0:nf);++k) {
      if (k!=-1) entry.restore(x,y,bw);
#ifdef IPL_HINGE
      if(k>=0 && fs[k].k>=6 && (blockTools&(1<<(14+fs[k].k-6))))continue;
#endif
      emit(choice(k));
      const double score=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-rate);
      if (score<best) {best=score;winner.snapshot(x,y,bw,true,entry.state.pos/8,bh);}
    }
    winner.restore(x,y,bw);
    return true;
  }
