  // IPW2 keeps the causal magnitude pass, then codes a block's signs in
  // descending magnitude order. The sign predictor sees only earlier signs.
  struct Swift {
    // Modes 8 and 9. Only the current syntax context and decoded prefix are visible.
    struct Prior {
      const signed char* rows=nullptr;
      const short* logit=nullptr;
      const short* probability=nullptr;
      unsigned history=0,older=0,prev=0,plane=0;
      vector<unsigned char> local;
      vector<unsigned long long>* bins=nullptr;
      void init(unsigned channel){
        plane=channel;
        rows=priorModel();
        ck(rows!=nullptr);
        logit=reinterpret_cast<const short*>(rows+65536*16);
        probability=logit+4096+1024;
        local.resize(65536);
      }
      static unsigned hash(unsigned code){return (code*2654435761u)>>19;}
      int predict(unsigned code,int n,int pr)const{
        auto lookup=[&](int group,unsigned index){
          const auto addr=rows+16*(group*8192+index);
          return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(addr)));
        };
        unsigned long bit;
        const unsigned bin=_BitScanReverse(&bit,unsigned(n))?min(8u,unsigned(bit)+1):0;
        if(bins){
          bins->push_back(code | (unsigned(pr)<<16) | (bin<<28) | (uint64_t(local[code]&15)<<33));
          return 0;
        }
        auto a=_mm256_add_epi16(lookup(0,code&8191),lookup(1,hash(prev*2+(history&1))));
        auto b=_mm256_add_epi16(lookup(2,history&4095),lookup(3,hash(code*16+(history&15))));
        auto d=_mm256_add_epi16(lookup(4,hash(older*313+prev*23+code)),lookup(5,(pr>>6)*10+bin+640*plane));
        auto e=_mm256_add_epi16(lookup(6,hash(code*16+(local[code]&15))),lookup(7,hash(code*97+prev*2+(history&1))));
        // Eight signed bytes per lane. The horizontal difference fits in int16.
        auto z=_mm256_max_epi16(_mm256_add_epi16(_mm256_add_epi16(a,b),_mm256_add_epi16(d,e)),_mm256_setzero_si256());
        auto v=_mm_sub_epi16(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
        v=_mm_add_epi16(v,_mm_srli_si128(v,8));
        v=_mm_add_epi16(v,_mm_srli_si128(v,4));
        v=_mm_add_epi16(v,_mm_srli_si128(v,2));
        return probability[clampi(logit[pr]+short(_mm_extract_epi16(v,0)),-1024,1023)];
      }
      void add(unsigned code,int x){
        if(bins)bins->back()|=uint64_t(x)<<32;
        else {older=prev;prev=code;history=(history<<1)|x;}
        local[code]=static_cast<unsigned char>((local[code]<<1)|x);
      }
    } prior;

    vector<Counts> zero,level,ink,near;
    int type=0;
    unsigned recent=0;
    unsigned key(unsigned c)const{return (c*31+recent*199)&16383;}
    bool defer=false,signs=false,reading=false;
    void init(size_t n,bool enabled,int model,int plane){
      if(model>=8) prior.init(plane);
      type=model;
      if(model>=6)near.resize(16384);
      zero.resize(n); signs=enabled;
      if(signs){level.resize(25);ink.resize(25*16*2);}
    }
    int general(int c)const{
      int pr=zero[c].estimate(2048,1);
      if(type>=6)pr=near[key(c)].estimate(pr,24);
      pr=clampi(pr,1,4095);
      return type>=8?prior.predict(c,zero[c].total,pr):pr;
    }
    void update(int c,int x){
      if(type>=8)prior.add(c,x);
      zero[c].add(x);
      if(type>=6){near[key(c)].add(x);recent=((recent<<1)|x)&15;}
    }
    static int signCode(int k,int width){return 4096+k+800*(width==8?0:width==16?1:2);}
    void addSign(int k,int width,int bit){
      if(type>=8)prior.add(signCode(k,width),bit);
      ink[k].add(bit);level[k%25].add(bit);
    }
    int signContext(int k,int width,int v){
      const int fallback=level[k%25].estimate(2048,4);
      int p=clampi(ink[k].estimate(fallback,16),1,4095);
      if(type>=8)p=prior.predict(signCode(k,width),ink[k].total,p);
      if(v>=0)addSign(k,width,v);
      return p;
    }
  } swift;
  void writeSwift(pipe2::SignBatch& batch,int signBase,pipe2::Frame* device){
    vector<unsigned long long> bins;
    if(device && swift.type>=8){bins.reserve(tape.size());swift.prior.bins=&bins;}
    b.clear();lo=0;hi=~0u;pos=0;pending=0;tapeMode=false;
    size_t at=0;
    auto range=[&](size_t end,bool defer){
      int count=0;
      for(;at<end;++at){
        unsigned s=uint32_t(tape[at]),c=s>>16,x=s&1;
        if(defer && unsigned(c-signBase)<=1){++count; continue;}
        const auto pr=swift.general(c);
        if(!swift.prior.bins)calibratedBit(x,pr);
        swift.update(c,x);
      }
      return count;
    };
    for(int off:batch.offsets){
      auto p=batch.input.data()+off;
      const int w=p[0],h=p[1],n=p[3];
      auto z=p+5+(w*h+w+h)/2;
      range(z[2*n],false);
      ck(n==range(z[2*n+2],true));
      for(int j=0;j<n;++j){
        unsigned a=batch.votes[p[2]+j];
        int v=a>>10;
        const auto pr=swift.signContext(a&1023,w,v);
        if(!swift.prior.bins)calibratedBit(v,pr);
      }
    }
    range(tape.size(),false);
    if(swift.prior.bins){
      swift.prior.bins=nullptr;
      vector<unsigned short> probability(bins.size());
      device->infer(bins,swift.prior.rows,swift.prior.plane,probability);
      for(size_t k=0;k<bins.size();++k)calibratedBit((bins[k]>>32)&1,probability[k]);
    }
    flushEnc();
  }
