  // A non-neural causal reference profile: additive surface, extrapolated
  // trend, or a fractional-pel ray which can intersect the other edge.
  // Candidate angles use the same fixed table on every image.
  bool macroProfile=false;
  void reconstructProfile(int x,int y,int mode,int* out) const {
    ck(mode>=5 && mode<19);
    int t[64],l[64],td[64],ld[64];
    const bool hasT=topReady(y),hasL=leftReady(x);
    const int corner=ref(x-1,y-1),lim=clamp(q/6,8,36);
    const auto smooth=[&](bool top,int i,int depth) {
      const int a=max(i-1,0),b=min(i+1,63);
      const auto at=[&](int j){return top?ref(x+j,y-depth):ref(x-depth,y+j);};
      const int v=at(i),d0=at(a)-v,d1=at(b)-v;
      return v+rnd(clamp(d0,-lim,lim)+clamp(d1,-lim,lim),4);
    };
    for (int i=0;i<64;++i) {
      t[i]=smooth(true,i,1);l[i]=smooth(false,i,1);
      td[i]=topReady(y-1)?clamp(t[i]-smooth(true,i,2),-lim,lim):0;
      ld[i]=leftReady(x-1)?clamp(l[i]-smooth(false,i,2),-lim,lim):0;
    }
    if (mode<=6) {
      ck(hasT && hasL);
      const int t0=rnd(2*t[0]+t[1]+corner,4),l0=rnd(2*l[0]+l[1]+corner,4);
      for (int j=0;j<64;++j) for (int i=0;i<64;++i) {
        const int u=t[i]-t0,v=l[j]-l0,vt=64-j,vl=64-i;
        const int a=mode==5?u:rnd(u*(64+vt),128);
        const int b=mode==5?v:rnd(v*(64+vl),128);
        const int blend=rnd(t0*vt+l0*vl,vt+vl);
        const int z=mode==5 ? 0 : rnd(td[i]*min(j+1,8)*vt+ld[j]*min(i+1,8)*vl,6*(vt+vl));
        out[j*64+i]=clampi(blend+a+b+z,0,mx);
      }
      return;
    }
    const bool side=mode>=13;
    ck(side?hasL:hasT);
    const int theta[6]={-12,-8,-4,4,8,12};
    const int s=theta[(mode-7)%6];
    const int* edge=side?l:t,*opp=side?t:l;
    const auto at=[&](const int* p,int k) {
      k=clamp(k,0,63*16);
      const int pos=k/16,frac=k%16;
      return rnd((16-frac)*p[pos]+frac*p[min(63,pos+1)],16);
    };
    const bool other=side?hasT:hasL;
    const auto ray=[&](int a,int b) {
      const int cross=16*a+s*(b+1);
      if (cross>=0 || !other) return at(edge,cross);
      // The ray meets the opposite causal edge. -1 at the corner.
      const int d=16*(b+1)-rnd(256*(a+1),-s)-16;
      if (d<0) return rnd(clamp(16+d,0,16)*opp[0]+clamp(-d,0,16)*corner,16);
      return at(opp,d);
    };
    for (int j=0;j<64;++j) for (int i=0;i<64;++i) {
      const int a=side?j:i,b=side?i:j;
      const int basic=ray(a,b);
      const int adjust=other?clamp(opp[b]-ray(0,b),-2*lim,2*lim):0;
      out[j*64+i]=clampi(basic+rnd(adjust*(64-a)*(64-a),4096),0,mx);
    }
  }
