  // IPW2 keeps the causal magnitude pass, then codes a block's signs in
  // descending magnitude order. The sign predictor sees only earlier signs.
  struct Swift {
    vector<Counts> zero,level,ink,near;
    int type=0;
    unsigned recent=0;
    unsigned key(unsigned c)const{return (c*31+recent*199)&16383;}
    bool defer=false,signs=false,reading=false;
    void init(size_t n,bool enabled,int model){
      type=model;
      if(model==6)near.resize(16384);
      zero.resize(n); signs=enabled;
      if(signs){level.resize(25);ink.resize(25*16*2);}
    }
    int general(int c)const{
      int pr=zero[c].estimate(2048,1);
      if(type==6)pr=near[key(c)].estimate(pr,24);
      return clampi(pr,1,4095);
    }
    void update(int c,int x){
      zero[c].add(x);
      if(type==6){near[key(c)].add(x);recent=((recent<<1)|x)&15;}
    }
    int signProb(int a,int d,int flat,int v=-1){
      const int k=a+25*(d+16*flat);
      const int prior=level[a].estimate(2048,4);
      int p=clampi(ink[k].estimate(prior,16),1,4095);
      if(v>=0){ink[k].add(v);level[a].add(v);}
      return p;
    }
  } swift;
  void writeSwift(pipe2::SignBatch& batch,int signBase){
    b.clear();lo=0;hi=~0u;pos=0;pending=0;tapeMode=false;
    size_t at=0;
    auto range=[&](size_t end,bool defer){
      int count=0;
      for(;at<end;++at){
        unsigned s=uint32_t(tape[at]),c=s>>16,x=s&1;
        if(defer && unsigned(c-signBase)<=1){++count; continue;}
        calibratedBit(x,swift.general(c));
        swift.update(c,x);
      }
      return count;
    };
    for(int off:batch.offsets){
      auto p=batch.input.data()+off;
      const int w=p[0],h=p[1],n=p[3];
      auto z=p+5+w*h+w+h;
      range(z[2*n],false);
      ck(n==range(z[2*n+2],true));
      for(int j=0;j<n;++j){
        int idx=z[2*j],v=z[2*j+1]<0;
        unsigned a=batch.votes[p[2]+j];
        calibratedBit(v,swift.signProb(a&255,a>>8,idx<w||idx%w==0,v));
      }
    }
    range(tape.size(),false);flushEnc();
  }
