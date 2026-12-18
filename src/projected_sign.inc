  // Project the reconstructed top and left onto the same two 1-D bases
  // as the residual. Only magnitudes and earlier signs are known here.
  void projectSigns(AC& ac,int bw,int bh,int* co,const int* qs,const uint16_t* zz,
                    int x,int y,const int* pred,bool large) const {
    struct Edge {
      I gap[32]{}, unseen[32]{};
      int weight[32]{};
    } top,left;
    const auto project=[&](Edge& e,bool vertical,int n) {
      const int* fwd; const int* inv;
      txMats(n,0,&fwd,&inv);
      const int width=groupMacro?64:bw;
      const int scale=large?1:groupMacro?64/n:1;
      const int len=large?64:n;
      for (int u=0;u<n;++u) e.weight[u]=large ? long64Basis[u][0] : inv[u];
      if (!pred || !(vertical ? x : y)) return;
      int d[64]{};
      for (int j=0;j<len;++j) {
        for (int k=j*scale;k<(j+1)*scale;++k)
          d[j]+=vertical ? ref(x-1,y+k)-pred[k*width] : ref(x+k,y-1)-pred[k];
        d[j]=rnd(d[j],scale);
      }
      for (int u=0;u<n;++u) {
        const int* b=large ? long64Basis[u] : fwd+u*n;
        for (int j=0;j<len;++j) e.gap[u]+=I(b[j])*d[j];
      }
    };
    project(left,true,bh);
    project(top,false,bw);
    for (int k=0;k<bw*bh;++k) if (co[k]) {
      const int u=k%bw,v=k/bw;
      left.unseen[v]+=I(top.weight[u])*abs(co[k]);
      top.unseen[u]+=I(left.weight[v])*abs(co[k]);
    }
    if (ac.signCounts.empty()) ac.signCounts.resize(8192);
    ac.bucket=B_SIGN;
    const int S=large ? 4096 : 128;
    int8_t known[1024]{};
    const int dir=ac.boundary ? -1 : 1;
    uint16_t sorted[1024];
    int count=bw*bh;
    if (ac.ranked) {
      // Both sides have dequantized magnitudes. Break ties by scan order.
      count=0;
      for (int j=0;j<bw*bh;++j) if (co[zz[j]]) sorted[count++]=zz[j];
      stable_sort(sorted,sorted+count,[&](int a,int b) {
        return abs(co[a])>abs(co[b]);
      });
    }
    // A partial inverse transform contains only earlier signs. Test both
    // polarities of the next basis against the same reconstructed gradients.
    const bool tv=ac.signTV && pred;
    const int *hx,*hy,*unused;
    I plane[1024],wave[1024];
    const int sx=groupMacro ? 64/bw : 1,sy=groupMacro ? 64/bh : 1;
    const int scale=S*S;
    if (tv) {
      txMats(bw,0,&unused,&hx);txMats(bh,0,&unused,&hy);
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
        plane[j*bw+i]=I(scale)*pred[(j*sy+sy/2)*(bw*sx)+i*sx+sx/2];
      if (ac.rough.empty()) ac.rough.resize(1056);
    }
    // Match color groups using decoded 2x2 luma. Negative keys encode a
    // neutral highlight or an already decoded chroma value. Positive keys
    // index the partial inverse, which never contains the sign under test.
    const bool white=tv && ac.guided && lumaQ3;
    const bool curves=tv && ac.guided && !lumaQ3;
    int neighbor[1024];
    bool whiteHit=false,groupHit=false;
    if (white) {
      const auto bin=[&](int i,int j) { return int((*lumaQ3)[size_t(j)*w+i])>>7; };
      int last[64]{};
      if (y) for (int i=0;i<bw;++i) last[bin(x+i,y-1)]=-1-ref(x+i,y-1);
      if (x) for (int j=0;j<bh;++j) last[bin(x-1,y+j)]=-1-ref(x-1,y+j);
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const int k=j*bw+i,z=bin(x+i,y+j);
        const bool peak=int((*lumaQ3)[size_t(y+j)*w+x+i])>=940*8;
        neighbor[k]=peak ? -1025 : last[z];
        if (peak) whiteHit=true;
        else if (neighbor[k]) groupHit=true;
        last[z]=1+k;
      }
    }
    const bool ink=groupHit || curves || whiteHit;
    if (ink && ac.inks.empty()) ac.inks.resize(3*256);
    for (int j=0;j<count;++j) {
      const int idx=ac.ranked ? sorted[j] : zz[ac.boundary ? j : bw*bh-1-j],m=abs(co[idx]);
      if (!m) continue;
      const int u=idx%bw,v=idx/bw;
      const int wx=top.weight[u],wy=left.weight[v];
      left.unseen[v]-=I(wx)*m;
      top.unseen[u]-=I(wy)*m;
      const auto vote=[&](const Edge& e,int a,int weight,bool use) {
        if (!use) return 0;
        const I noise=I(S)*qs[idx]/4+e.unseen[a]+I(weight)*m;
        const I z=e.gap[a]*6/noise;
        return int(clamp<I>(z,-7,7));
      };
      int a=vote(left,v,wx,pred && x>0);
      int b=vote(top,u,wy,pred && y>0);
      const bool vertical=abs(a)<abs(b);
      if (vertical) swap(a,b);
      const int flip=a<0;
      if (flip) {a=-a;b=-b;}
      const int freq=vertical?v:u;
      const int cls=(freq==0)+2*int(m>qs[idx])+4*int(groupMacro)+8*int(u+v<=2);
      auto& parent=ac.signCounts[a+8*(b+7)];
      auto& child=ac.signCounts[128+a+8*(b+7+15*cls)];
      const int prior=child.estimate(parent.estimate(2048,8),28);
      const int bin=clampi((prior-2048)/256+3,0,10);
      const auto sample=[&](int i,int j) {
        const int x=u+dir*i,y=v+dir*j;
        return x>=0 && x<bw && y>=0 && y<bh ? int(known[y*bw+x]) : 0;
      };
      int pattern=sample(1,0)+3*sample(0,1)+9*sample(2,0)+27*sample(0,2)+81*sample(1,1);
      if (flip) pattern=-pattern;
      auto& local=ac.signCounts[2048+bin+11*(121+pattern+243*int(m>qs[idx]))];
      const int pr=clampi((local.estimate(prior,48)+prior+1)/2,1,4095);
      int chance=pr;
      AC::Counts *ctx=nullptr,*smooth=nullptr;
      if (tv) {
        I delta=0,mass=0;
        const auto diff=[&](I d,I t) {
          delta+=abs(d-t)-abs(d+t);
          mass+=abs(t);
        };
        for (int r=0;r<bh;++r) {
          const I z=I(m)*(large ? long64Basis[v][r*sy+sy/2] : hy[r*bh+v]);
          for (int s=0;s<bw;++s) {
            const int k=r*bw+s;
            wave[k]=z*(large ? long64Basis[u][s*sx+sx/2] : hx[s*bw+u]);
            if (s) diff(plane[k]-plane[k-1],wave[k]-wave[k-1]);
            else if (x) diff(plane[k]-I(scale)*ref(x-1,y+r*sy+sy/2),wave[k]);
            if (r) diff(plane[k]-plane[k-bw],wave[k]-wave[k-bw]);
            else if (y) diff(plane[k]-I(scale)*ref(x+s*sx+sx/2,y-1),wave[k]);
          }
        }
        const int vote=int(clamp<I>(delta*(bw+bh)/(mass+1),-12,12));
        const int strength=flip ? -vote : vote;
        const int probBin=pr>>9;
        smooth=&ac.rough[12+strength+25*probBin];
        ctx=&ac.rough[256+12+strength+25*(probBin+8*(int(m>qs[idx])+2*int(groupMacro)))];
        const int fit=smooth->estimate(pr,16);
        chance=clampi(ctx->estimate((fit*3+pr+2)/4,56),1,4095);
      }
      if (ac.rankedFirst) {ac.prior29=pr;ac.prior30=chance;}
      AC::Counts* pigment[2]{};
      if (ink) {
        I cost[2]{},norm[2]{};
        const auto pair=[&](int t,I d,I z) {
          cost[t]+=abs(d-z)-abs(d+z);
          norm[t]+=abs(z);
        };
        for (int k=0;k<bw*bh;++k) {
          if (white) {
            const int a=neighbor[k];
            if (!a) continue;
            if (a==-1025) pair(0,plane[k]-I(scale)*512,wave[k]);
            else if (a<0) pair(1,plane[k]-I(scale)*(-a-1),wave[k]);
            else pair(1,plane[k]-plane[a-1],wave[k]-wave[a-1]);
          } else {
            const auto bend=[&](int d) {
              pair(0,plane[k]-2*plane[k-d]+plane[k-2*d],wave[k]-2*wave[k-d]+wave[k-2*d]);
            };
            if (k%bw>=2) bend(1);
            if (k>=2*bw) bend(bw);
          }
        }
        for (int n=0;n<2;++n) if (norm[n]) {
          const int gain=curves ? bw+bh : max(bw,bh);
          const int v=int(clamp<I>(cost[n]*gain/(norm[n]+1),-7,7));
          const int index=256*(curves?2:n)+16*(7+(flip?-v:v))+(chance>>8);
          pigment[n]=&ac.inks[index];
          chance=clampi((chance+3*pigment[n]->estimate(chance,32)+2)/4,1,4095);
        }
      }
      // Test continuity of the first derivative across the decoded seam.
      // Use both normals. The two polarities change the innermost sample
      // by exactly +/-wave. Clamp the effect of a single hard step.
      AC::BiasCount* seam=nullptr;
      const int before=chance;
      if (ac.rankedFirst) ac.prior32=ac.prior33=before;
      if (ac.continuation && tv && !large && !groupMacro && x>=0 && y>=0 &&
          x+bw<=this->w && y+bh<=this->h && (x>=2 || y>=2)) {
        I delta=0,mass=0;
        const auto add=[&](int k,int a,int b) {
          const I residual=plane[k]-scale*(2*a-b);
          delta+=abs(residual-wave[k])-abs(residual+wave[k]);
          mass+=abs(wave[k]);
        };
        if (x>=2) for (int r=0;r<bh;++r) add(r*bw,ref(x-1,y+r),ref(x-2,y+r));
        if (y>=2) for (int s=0;s<bw;++s) add(s,ref(x+s,y-1),ref(x+s,y-2));
        const int v=clampi(int(3*delta/(1+mass)),-5,5);
        const int code=(5+(flip?-v:v))+11*((chance>>9)+8*int(m>qs[idx]));
        if (ac.continuity.empty()) ac.continuity.resize(176);
        seam=&ac.continuity[code];
        chance=seam->predict(chance,24);
      }
      if (ac.gradient) {
        ac.haveVotes=tv;
        if (tv) {
          // Only earlier signs contribute to plane. Compare both signs of
          // this wave at hard and soft edges, diagonals, bends and seams.
          I score[6]{},weight[6]{};
          const I floor=I(qs[idx])*scale/8;
          const auto test=[&](int n,I d,I z) {
            score[n]+=abs(d-z)-abs(d+z);
            weight[n]+=abs(z);
          };
          for (int r=0;r<bh;++r) for (int s=0;s<bw;++s) {
            const int k=r*bw+s;
            const auto edge=[&](int i) {
              const I d=plane[k]-plane[i],z=wave[k]-wave[i];
              const I gate=max(floor,abs(z));
              if (abs(d)>8*gate) test(0,d,z);
              if (abs(d)<2*gate) test(3,d,z);
              if (abs(d)>2*gate) test(5,d,z);
            };
            if (s) edge(k-1);
            else if (x) test(4,plane[k]-I(scale)*ref(x-1,y+r*sy+sy/2),wave[k]);
            if (r) edge(k-bw);
            else if (y) test(4,plane[k]-I(scale)*ref(x+s*sx+sx/2,y-1),wave[k]);
            if (r && s) test(2,plane[k]-plane[k-bw-1],wave[k]-wave[k-bw-1]);
            if (r && s+1<bw) test(2,plane[k]-plane[k-bw+1],wave[k]-wave[k-bw+1]);
            if (s && r && s+1<bw && r+1<bh) {
              const auto lap=[&](const I* p) {return 4*p[k]-p[k-1]-p[k+1]-p[k-bw]-p[k+bw];};
              test(1,lap(plane),lap(wave));
            }
          }
          const int group=8*int(!u || !v)+16*int(m>qs[idx]);
          for (int n=0;n<6;++n) {
            const I z=(flip ? -score[n] : score[n])*(bw+bh)/(weight[n]+1);
            ac.voteKey[n]=group+((16+int(clamp<I>(z,-15,15)))>>2);
          }
        }
      }
      const int bit=ac.bitCore(cxSign(idx),int(co[idx]<0)^flip,chance);
      if (seam) seam->add(before,bit);
      for (auto* p:pigment) if (p) p->add(bit);
      if (ctx) {
        ctx->add(bit);smooth->add(bit);
        for (int k=0;k<bw*bh;++k) plane[k]+=(bit^flip) ? -wave[k] : wave[k];
      }
      parent.add(bit);child.add(bit);local.add(bit);
      known[idx]=(bit^flip)?-1:1;
      co[idx]=known[idx]*m;
      left.gap[v]-=I(wx)*co[idx];
      top.gap[u]-=I(wy)*co[idx];
    }
  }
