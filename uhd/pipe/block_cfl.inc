  // 420-only experimental intra mode. lumaQ3 is an immutable whole-plane
  // table from the completed, pre-restoration luma reconstruction (sum of
  // 2x2 * 2, so no downsampling rounding). Chroma refs are committed local
  // top/left pixels; the choice is a real RD trial, not a source-domain offset.
  bool blockCflLeaf(int x, int y, int bw, int bh, int dc, int fallback) {
    if (!lumaQ3 || !(x || y) || max(bw,bh) < 8 || x+bw > w || y+bh > h) return false;
    int ly = 0, cc = 0, n = 0;
    I ll = 0, lc = 0;
    const auto luma = [&](int i,int j) { return int((*lumaQ3)[size_t(j)*w+i]); };
    const auto add = [&](int i,int j) {
      const int l = luma(i,j), c = ref(i,j);
      ly += l; cc += c; ll += l*l; lc += l*c; ++n;
    };
    if (y) for (int i=0;i<bw;++i) add(x+i,y-1);
    if (x) for (int j=0;j<bh;++j) add(x-1,y+j);
    const I var = I(n)*ll-I(ly)*ly;
    const bool useExplicit = (experiment & X_EXPLICIT) != 0;
    const bool strong = var >= I(n)*n*256;
    if (!strong && !useExplicit) return false;
    const int baseL = rnd(ly,n), baseC = rnd(cc,n);
    // Q4 slope, measured against Q3 luma; denominator and covariance use
    // all paired boundary samples. Suppress weak slopes before signaling.
    const int a = strong ? clampi(rnd(128*(I(n)*lc-I(ly)*cc),var),-32,32) : 0;
    const bool implicit = abs(a)>=2;
    if (!implicit && !useExplicit) return false;
    I energy=0, sourceCov=0;
    if (useExplicit) {
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const int z=luma(x+i,y+j)-baseL;
        energy+=I(z)*z;
        if (enc) sourceCov+=I(z)*(src[size_t(y+j)*W+x+i]-baseC);
      }
      if (!implicit && energy < I(bw)*bh*576) return false;
    }
    const int cx = CX_X_CFL + 4*(y && x) + sizeCls(max(bw,bh));
    const auto select = [&](bool use) {
      io.bucket = B_MODE;
      return ntTagged(io.ntTrace, ntCflUse, [&] { return io.bit(cx,use); }) != 0;
    };
    const auto emit = [&](int gain,bool explicitGain) {
      if (useExplicit) {
        io.bucket=B_MODE;
        NtPhaseScope tag(io.ntTrace,ntCflSlope);
        if (!implicit || io.bit(CX_X_EXPLICIT+sizeCls(max(bw,bh)),explicitGain))
          gain = a + stepBoundedSigned(io,gain-a,-32-a,32-a,CX_X_SLOPE);
        else gain=a;
      }
      int pr[32*32];
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
        pr[j*bw+i] = clampi(baseC + rnd(gain * (luma(x+i,y+j)-baseL),128),0,mx);
      NtFamilyScope ntMode(io.ntTrace,ntCfl);
      codeLeaf(x,y,bw,bh,0,pr);
      leafHistory(x,y,bw,bh,fallback);
    };
    if (!enc) {
      if (select(false)) { emit(a,false); return true; }
      return false;
    }
    if(screen==4 || (screen>=6 && !(ties&4))){select(false);return false;}
    if(screen>=6 && (ties&512) && !implicit && abs(sourceCov)*32<energy){
      select(false);return false;
    }
    auto& entry = cflTrials.entry;
    auto& winner = cflTrials.winner;
    entry.p = winner.p = this;
    entry.snapshot(x,y,bw,true,SIZE_MAX,bh);
    const double prior = io.rdBits();
    double candidate=HUGE_VAL;
    const auto check=[&](int gain,bool explicitGain) {
      entry.restore(x,y,bw);
      select(true);
      emit(gain,explicitGain);
      const double cost=rdObjective(blockSse(x,y,bw,bh),io.rdBits()-prior);
      if (cost<candidate) {
        candidate=cost;
        winner.snapshot(x,y,bw,true,entry.state.pos/8,bh);
      }
    };
    if (implicit) check(a,false);
    if (useExplicit && energy) {
      const int b=clampi(rnd(128*sourceCov,energy),-32,32);
      if (abs(b)>=2 && b!=a) check(b,true);
      const int mid=rnd(a+b,2);
      if (abs(mid)>=2 && mid!=a && mid!=b) check(mid,true);
    }
    entry.restore(x,y,bw);
    select(false);
    chromaLeafOld(x,y,bw,bh,dc,fallback);
    if (candidate < rdObjective(blockSse(x,y,bw,bh),io.rdBits()-prior)) winner.restore(x,y,bw);
    return true;
  }

#include "cross_chroma.inc"
#include "joint_cfl.inc"
  void chromaLeaf(int x, int y, int bw, int bh, int dc, int fallback) {
    if (extraLeaf(x,y,bw,bh,dc,fallback) || jointCflLeaf(x,y,bw,bh,dc,fallback) || crossChromaLeaf(x,y,bw,bh,dc,fallback)) return;
    if (!blockCflLeaf(x,y,bw,bh,dc,fallback)) chromaLeafOld(x,y,bw,bh,dc,fallback);
  }
