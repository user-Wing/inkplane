  // Rank canonical displacement neighbourhoods from already committed Ls.
  // Everything else goes through the original bounded-vector syntax.
  IbcPick templateVector(AC& coder,int x,int y,int bw,int bh,IbcPick input) const {
    constexpr int features=9;
    struct Candidate {
      int score,seed,dx,dy,delta,valid,mass;
      int key[features]{};
    };
    Candidate pool[400];
    int n=0,target=-1;
    for (int seed=0;seed<16;++seed) {
      const int scale=seed/4+1,k=seed%4;
      const int u=k==1?0:k==3?bw:-scale*bw;
      const int v=k==0?0:k==2?-bh:-scale*bh;
      for (int j=-2;j<=2;++j) for (int i=-2;i<=2;++i) {
        if (!(experiment & X_IBC_1PX) && (i || j)) continue;
        const int dx=u+i,dy=v+j,rx=x+dx,ry=y+dy;
        if (!ibcValid(x,y,bw,bh,{dx,dy,0})) continue;
        int sad=0,sum=0,grad=0,ok=0;
        for (int side=0;side<2;++side) {
          if (side ? !x || !rx : !y || !ry) continue;
          int last=0;
          bool used=false;
          for (int p=0;p<(side?bh:bw);++p) {
            const int ax=x+(side?-1:p),ay=y+(side?p:-1);
            if (modeMap[mapIdx(W,ax+dx,ay+dy)]==0xFF ||
                modeMap[mapIdx(W,ax,ay)]==0xFF) {used=false;continue;}
            const int diff=ref(ax,ay)-ref(ax+dx,ay+dy);
            sad+=abs(diff);sum+=diff;
            if (used) grad+=abs(diff-last);
            used=true;last=diff;++ok;
          }
        }
        const int cost=ok ? (2*sad-abs(sum)+grad)*32/ok : 1<<20;
        pool[n++]={cost,seed,dx,dy,5*(j+2)+i+2,ok};
      }
    }
    sort(pool,pool+n,[](const Candidate& a,const Candidate& b) {
      if (a.score!=b.score) return a.score<b.score;
      if (a.seed!=b.seed) return a.seed<b.seed;
      return a.delta<b.delta;
    });
    int rank[16]{};
    const auto group=[](int i) {int b=0;for (;i;i>>=1) ++b;return b;};
    for (int k=0;k<n;++k) {
      auto& a=pool[k];
      if (a.dx==input.dx && a.dy==input.dy) target=k;
      const int r=rank[a.seed]++,zero=a.delta==12;
      const int shape=bw==bh?0:bw>bh?1:2;
      a.mass=(1<<20)/n;
      a.key[0]=a.seed;
      a.key[1]=a.delta;
      a.key[2]=group(k);
      a.key[3]=group(r);
      a.key[4]=min(10,group((a.score-pool[0].score)/max(1,q)));
      a.key[5]=4*a.delta+(a.seed&3);
      a.key[6]=16*shape+a.seed;
      a.key[7]=2*group(k)+zero;
      a.key[8]=2*int(a.valid==bw+bh)+int(a.valid>0);
    }
    if (!n || !coder.bit(CX_N_MRL_TUPLE+int(pool[0].score>32*q)+2*int(bw==bh),target>=0))
      return legacyVector(coder,x,y,bw,bh,input);
    constexpr int prior[features]={1,1,2,2,3,4,6,5,3};
    const auto& best=pool[indexTemplate(coder,coder.motionCounts,100,prior,pool,n,target)];
    return {best.dx,best.dy,input.dc};
  }
