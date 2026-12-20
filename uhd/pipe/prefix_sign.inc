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
      int bit=io.bitCore(cxSign(i),0,io.swift.signProb(a,d,flat,bw));
      io.swift.signProb(a,d,flat,bw,bit);
      co[i]=bit?-m:m;
      for(int k=0;k<n;++k)p[k]+=bit?-b[k]:b[k];
    }
  }
  void collectBlock(int bw,int bh,const int* co,int x,int y,const int* pred,int entryBin) const {
    auto& batch=*collectVotes;
    auto& buf=batch.input;
    int at=int(buf.size());
    const int n=bw*bh,sx=groupMacro?64/bw:1,sy=groupMacro?64/bh:1;
    const bool curves=!groupMacro && x>=0 && y>=0 && x+bw<=w && y+bh<=h;
    // Transfer signed predictor samples in pairs. Keep sparse dequantized
    // levels in raster order here. The GPU derives the causal scan order.
    const int levels=at+5+(n+bw+bh)/2;
    buf.resize(levels);
    auto p=buf.data()+at;
    p[0]=bw;p[1]=bh;
    p[4]=(x>0)+2*(y>0)+4*int(curves);
    auto samples=reinterpret_cast<short*>(p+5);
    for(int r=0;r<bh;++r){
      const int* row=pred+(r*sy+sy/2)*(bw*sx);
      if(sx==1){
        for(int u=0;u<bw;u+=8){
          auto a=_mm_loadu_si128((const __m128i*)(row+u));
          auto b=_mm_loadu_si128((const __m128i*)(row+u+4));
          _mm_storeu_si128((__m128i*)(samples+r*bw+u),_mm_packs_epi32(a,b));
        }
      }else for(int u=0;u<bw;++u)samples[r*bw+u]=short(row[u*sx+sx/2]);
      if(x)samples[n+r]=short(ref(x-1,y+r*sy+sy/2));
    }
    if(y)for(int u=0;u<bw;++u)samples[n+bh+u]=short(ref(x+u*sx+sx/2,y-1));
    for(int k=0;k<n;k+=8){
      auto z=_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(co+k)),_mm256_setzero_si256());
      unsigned nz=255u^_mm256_movemask_ps(_mm256_castsi256_ps(z));
      while(nz){
        int i=k+_tzcnt_u32(nz);
        buf.push_back(i);buf.push_back(co[i]);nz&=nz-1;
      }
    }
    int count=(int(buf.size())-levels)/2;
    if(!count){buf.resize(at);return;}
    buf[at+3]=count;
    buf.push_back(entryBin);
    buf.push_back(int(buf.size())+2-at);
    buf.push_back(int(io.tape.size()));
  }
  static void prepareVotes(pipe2::SignBatch& batch){
    int begin=0;
    for(int off=0;off<int(batch.input.size());){
      auto* p=batch.input.data()+off;
      batch.offsets.push_back(off);
      p[2]=begin;begin+=p[3];
      off+=5+(p[0]*p[1]+p[0]+p[1])/2+2*p[3]+3;
    }
    batch.votes.resize(begin);
  }
