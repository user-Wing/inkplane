  // The encoder batches committed levels on GPU. The decoder rebuilds
  // the same integer first and second differences without a GPU.
  pipe2::SignBatch captured;
  pipe2::SignBatch* collectVotes=nullptr;
  static bool voteEligible(int w,int h,const int* pred,bool large){
    return pred && !large && (w==8 || w==16 || w==32) && (h==8 || h==16 || h==32);
  }
  void readSwift(int bw,int bh,int* co,const uint16_t* zz,int x,int y,const int* pred){
    const int sx=groupMacro?64/bw:1,sy=groupMacro?64/bh:1,n=bw*bh;
    const bool curves=!groupMacro && x>=0 && y>=0 && x+bw<=w && y+bh<=h;
    const int *hx,*hy,*unused;
    txMats(bw,0,&unused,&hx);txMats(bh,0,&unused,&hy);
    I p[1024],b[1024];uint16_t order[1024];int count=0;
    for(int k=0;k<n;++k){
      p[k]=I(16384)*pred[(k/bw*sy+sy/2)*(bw*sx)+k%bw*sx+sx/2];
      if(co[zz[k]])order[count++]=zz[k];
    }
    stable_sort(order,order+count,[&](int a,int b){return abs(co[a])>abs(co[b]);});
    for(int j=0;j<count;++j){
      int i=order[j],m=abs(co[i]),u=i%bw,v=i/bw;
      I cost=0,mass=0,bend=0,norm=0;
      for(int k=0;k<n;++k){
        const int r=k/bw,s=k%bw;
        b[k]=I(m)*hx[s*bw+u]*hy[r*bh+v];
        auto add=[&](I d,I z){cost+=abs(d-z)-abs(d+z);mass+=abs(z);};
        auto pair=[&](int t){
          I d=p[k]-2*p[k-t]+p[k-2*t],z=b[k]-2*b[k-t]+b[k-2*t];
          bend+=abs(d-z)-abs(d+z);norm+=abs(z);
        };
        if(s)add(p[k]-p[k-1],b[k]-b[k-1]);
        else if(x)add(p[k]-I(16384)*ref(x-1,y+r*sy+sy/2),b[k]);
        if(r)add(p[k]-p[k-bw],b[k]-b[k-bw]);
        else if(y)add(p[k]-I(16384)*ref(x+s*sx+sx/2,y-1),b[k]);
        if(curves){if(r>=2)pair(bw);if(s>=2)pair(1);}
      }
      int a=12+int(clamp<I>(cost*(bw+bh)/(mass+1),-12,12));
      int d=norm?7+int(clamp<I>(bend*(bw+bh)/(norm+1),-7,7)):15;
      int flat=u==0||v==0;
      int bit=io.bitCore(cxSign(i),0,io.swift.signProb(a,d,flat));
      io.swift.signProb(a,d,flat,bit);
      co[i]=bit?-m:m;
      for(int k=0;k<n;++k)p[k]+=bit?-b[k]:b[k];
    }
  }
  void collectBlock(int bw,int bh,const int* co,const uint16_t* zz,int x,int y,const int* pred,int entryBin) const {
    auto& batch=*collectVotes;
    auto& buf=batch.input;
    int at=int(buf.size());
    const int n=bw*bh,sx=groupMacro?64/bw:1,sy=groupMacro?64/bh:1;
    const bool curves=!groupMacro && x>=0 && y>=0 && x+bw<=w && y+bh<=h;
    buf.resize(at+5+n+bw+bh);
    auto p=buf.data()+at;
    p[0]=bw;p[1]=bh;
    p[4]=(x>0)+2*(y>0)+4*int(curves);
    for(int r=0;r<bh;++r){
      for(int s=0;s<bw;++s)p[5+r*bw+s]=pred[(r*sy+sy/2)*(bw*sx)+s*sx+sx/2];
      if(x)p[5+n+r]=ref(x-1,y+r*sy+sy/2);
    }
    if(y)for(int s=0;s<bw;++s)p[5+n+bh+s]=ref(x+s*sx+sx/2,y-1);
    int count=0;
    for(int j=0;j<n;++j)count+=co[j]!=0;
    if(!count){buf.resize(at);return;}
    p[3]=count;
    const int levels=at+5+n+bw+bh;
    buf.resize(levels+2*count+3);
    int k=levels;
    for(int j=0;j<n;++j)if(co[zz[j]]){
      buf[k++]=zz[j];buf[k++]=co[zz[j]];
    }
    buf[k]=entryBin;
    buf[k+1]=k+3-at;
    buf[k+2]=int(io.tape.size());
  }
  static void prepareVotes(pipe2::SignBatch& batch){
    int begin=0;
    for(int off=0;off<int(batch.input.size());){
      auto* p=batch.input.data()+off;
      batch.offsets.push_back(off);
      const int count=p[3];
      p[2]=begin;begin+=count;
      int* levels=p+5+p[0]*p[1]+p[0]+p[1];
      pair<int,int> order[1024];
      for(int j=0;j<count;++j)order[j]={levels[2*j],levels[2*j+1]};
      stable_sort(order,order+count,[](auto a,auto b){return abs(a.second)>abs(b.second);});
      for(int j=0;j<count;++j){
        levels[2*j]=order[j].first;
        levels[2*j+1]=order[j].second;
      }
      off+=levels[2*count+1];
    }
    batch.votes.resize(begin);
  }
