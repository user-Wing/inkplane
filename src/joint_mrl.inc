  template<size_t features,class Candidate,size_t capacity>
  static int indexTemplate(AC& coder,vector<array<I,2>>& past,int stride,const int (&prior)[features],
                           Candidate (&pool)[capacity],int n,int target,int start=CX_N_MRL_SLOPE) {
    // Estimate how much more often each bucket wins than its previously
    // offered probability mass. Counts are local to this arithmetic stream.
    if (past.empty()) past.resize(features*stride);
    int64_t offered[capacity]{};
    for (int j=0;j<features;++j) {
      I total=0;
      const I base=I(prior[j])<<20;
      for (int k=0;k<n;++k) {
        auto& p=pool[k];
        auto& counter=past[j*stride+p.key[j]];
        const I w=I(p.mass)*(counter[0]+base)/(counter[1]+base);
        total+=(offered[k]=max<I>(1,w));
      }
      for (int k=0;k<n;++k) {
        past[j*stride+pool[k].key[j]][1]+=pool[k].mass;
        pool[k].mass=max(1,int((offered[k]<<20)/total));
      }
    }
    int sum[capacity+1]{};
    for (int k=0;k<n;++k) sum[k+1]=sum[k]+pool[k].mass;
    int l=0,h=n;
    const bool saved=coder.continuation;
    coder.continuation=false;
    while (h-l>1) {
      const int m=(l+h)/2,p=int(I(sum[m]-sum[l])*4096/(sum[h]-sum[l]));
      if (coder.bitCore(start+min(21,m-1),target>=m,clampi(p,1,4095))) l=m;
      else h=m;
    }
    coder.continuation=saved;
    for (int j=0;j<features;++j) past[j*stride+pool[l].key[j]][0]+=1<<20;
    return l;
  }

  // Joint reference-line and direction index. The already committed
  // inner L is a test strip for predictions made from the next outer L.
  int jointMrl(AC& coder,const ExtraRefs& r,const MrlPeer& peer,int id) const {
    constexpr int dirs=2*int(sizeof(extraSlopes)/sizeof(*extraSlopes));
    constexpr int features=11, stride=6*dirs;
    struct Candidate {
      int id,score,edge,polar,mass=0;
      int key[features]{};
    };
    Candidate pool[stride];
    const auto outer=extraReference(r.x-1,r.y-1,r.w,r.h);
    int n=0,edgeMin=INT_MAX,polarMin=INT_MAX;
    for (int v=0;v<stride;++v) {
      const auto a=extraDirOf(v);
      if (v==peer.id || !extraMrlGroupOK(v) || !extraDirAllowed(r,a)) continue;
      int fit=0,edge=0,grad=0;
      for (int side=0;side<2;++side) {
        const int* p=r.a[0].p[side];
        const int* t=r.a[1].p[side];
        const int len=side?r.h:r.w;
        for (int k=0;k<len;++k) {
          const int x=side?0:k,y=side?k:0;
          fit+=abs(extraPredict(outer,a,x+!side,y+side)-p[k+1]);
          edge+=abs(extraPredict(r,a,x,y)-p[k+1]);
          if (k && k<r.a[1].end[side]) {
            const int along=p[k+1]-p[k]+t[k+1]-t[k];
            const int across=p[k+1]+p[k]-t[k+1]-t[k];
            grad+=abs(side==a.axis?a.slope*along+8*across:a.slope*across+8*along);
          }
        }
      }
      const int s=abs(a.slope);
      grad/=s==16?18:s==12?14:s==8?11:s==5?9:8;
      edgeMin=min(edgeMin,edge);polarMin=min(polarMin,grad);
      pool[n++]={v,2*fit+grad,edge,grad};
    }
    ck(n>0);
    sort(pool,pool+n,[](const auto& a,const auto& b) {
      return a.score==b.score?a.id<b.id:a.score<b.score;
    });
    int ranks[6]{},target=0;
    auto group=[](int t) {return int(t>0)+int(t>1)+int(t>3)+int(t>7)+int(t>15)+int(t>31);};
    const int norm=max(1,(r.w+r.h)*q/8);
    const int texture=group(pool[0].score/norm);
    for (int k=0;k<n;++k) {
      auto& p=pool[k];
      const int v=p.id,d=v%dirs,s=v/dirs;
      const int rank=ranks[s]++;
      const int near=peer.id<0?0:peer.id%dirs==d?1:peer.id/dirs==s?2:3;
      const int shape=r.w==r.h?0:r.w>r.h?1:2;
      p.mass=(1<<20)/n;
      int* f=p.key;
      f[0]=s; f[1]=d; f[2]=v; f[3]=rank;
      f[4]=s*dirs+rank;
      f[5]=near;
      f[6]=group((p.edge-edgeMin)*4/norm);
      f[7]=group((p.polar-polarMin)*4/norm);
      f[8]=group((p.score-pool[0].score)*4/norm);
      f[9]=group(k)+7*texture;
      f[10]=d+dirs*shape;
      if (v==id) target=k;
    }
    ck(!coder.enc || pool[target].id==id);

    constexpr int prior[features]={2,2,6,2,8,2,6,6,6,6,8};
    return pool[indexTemplate(coder,coder.jointCounts,stride,prior,pool,n,target)].id;
  }
