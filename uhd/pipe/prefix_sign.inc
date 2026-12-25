  // The encoder batches committed levels on GPU. The decoder rebuilds
  // the same integer first and second differences without a GPU.
  pipe2::SignBatch captured;
  pipe2::SignBatch* collectVotes=nullptr;
  static bool voteEligible(int w,int h,const int* pred,bool large){
    return pred && !large && (w==8 || w==16 || w==32) && (h==8 || h==16 || h==32);
  }
  void readSwift(int bw,int bh,int* co,const uint16_t* zz,int x,int y,const int* pred){
    const int sx=groupMacro?64/bw:1,sy=groupMacro?64/bh:1,n=bw*bh;
    uint16_t order[1024];int count=0;
    I sum=0,peak=1023;
    for(int k=0;k<n;++k)if(co[zz[k]]){
      sum+=abs(co[zz[k]]);
      order[count++]=zz[k];
    }
    if(count>1){
      auto byLevel=[&](int a,int b){return abs(co[a])>abs(co[b]);};
      if(count<=16){
        for(int i=1;i<count;++i){
          uint16_t v=order[i];int k=i;
          while(k && byLevel(v,order[k-1])){order[k]=order[k-1];--k;}
          order[k]=v;
        }
      }
      else stable_sort(order,order+count,byLevel);
    }
    for(int r=0;r<bh;++r)for(int s=0;s<bw;++s)
      peak=max(peak,abs(I(pred[(r*sy+sy/2)*(bw*sx)+s*sx+sx/2])));
    // Upper bounds for IDCT entries for 8/16/32. Each second difference uses at
    // most four samples. A lane accumulates n/8 sites, two directions,
    // and |abs(d-z)-abs(d+z)| <= 2*abs(z).
    auto limit=[](int size){return size==8?64:size==16?46:32;};
    const I basis=limit(bw)*limit(bh);
    if(count && 4*(peak*16384+sum*basis)<=INT_MAX && 2*n*basis*abs(co[order[0]])<=INT_MAX){
      if(bw>=16 && x>0 && y>0 && residualAvx512())wideSigns(bw,bh,co,order,count,x,y,pred,sx,sy);
      else swiftSigns<int>(bw,bh,co,order,count,x,y,pred,sx,sy);
    }else swiftSigns<I>(bw,bh,co,order,count,x,y,pred,sx,sy);
  }
  // Only enter after the int32 bounds and CPU/OS checks. A complete
  // left/top edge contributes a zero residual outside the block. Hence
  // sum |dx(H*V)| = sum |dx(H)| * sum |V|, likewise for the other axes.
  __declspec(noinline) void wideSigns(int bw,int bh,int* co,const uint16_t* order,int count,int x,int y,const int* pred,int sx,int sy){
    struct Axis { int val[32],diff[32],bend[32],mass,first,second; };
    static const auto axes=[]{
      array<array<Axis,32>,3> tab{};
      for(int n:{8,16,32}){
        const int *h,*f;
        txMats(n,0,&f,&h);
        for(int j=0;j<n;++j){
          auto& a=tab[n/16][j];
          for(int i=0;i<n;++i){
            a.val[i]=h[i*n+j];
            a.diff[i]=a.val[i]-(i?a.val[i-1]:0);
            a.bend[i]=i<2?0:a.diff[i]-a.diff[i-1];
            a.mass+=abs(a.val[i]);a.first+=abs(a.diff[i]);a.second+=abs(a.bend[i]);
          }
        }
      }
      return tab;
    }();
    const bool curves=!groupMacro && x+bw<=w && y+bh<=h;
    const int pitch=bw+2;
    int p[33*34],z[32*32];
    for(int s=0;s<bw;++s)p[2+s]=16384*ref(x+s*sx+sx/2,y-1);
    for(int r=0;r<bh;++r){
      const int k=(r+1)*pitch+2;
      p[k-2]=0;p[k-1]=16384*ref(x-1,y+r*sy+sy/2);
      const int* row=pred+(r*sy+sy/2)*(bw*sx);
      for(int s=0;s<bw;++s)p[k+s]=16384*row[s*sx+sx/2];
    }
    for(int j=0;j<count;++j){
      int i=order[j],m=abs(co[i]),u=i%bw,v=i/bw;
      const auto& hx=axes[bw/16][u];
      const auto& hy=axes[bh/16][v];
      auto cost=_mm512_setzero_si512(),bend=cost;
      for(int s=0;s<bw;s+=16){
        auto h0=_mm512_loadu_si512(hx.val+s),h1=_mm512_loadu_si512(hx.diff+s),h2=_mm512_loadu_si512(hx.bend+s);
        auto prev=_mm512_loadu_si512(p+2+s),prevZ=_mm512_setzero_si512(),dy=prevZ,ey=prevZ;
        for(int r=0;r<bh;++r){
          const int k=(r+1)*pitch+2+s;
          const auto scale=_mm512_set1_epi32(m*hy.val[r]);
          auto q=_mm512_mullo_epi32(h0,scale),a=_mm512_loadu_si512(p+k),left=_mm512_loadu_si512(p+k-1);
          _mm512_storeu_si512(z+r*bw+s,q);
          auto diff=[](__m512i d,__m512i e){
            return _mm512_sub_epi32(_mm512_abs_epi32(_mm512_sub_epi32(d,e)),_mm512_abs_epi32(_mm512_add_epi32(d,e)));
          };
          auto dx=_mm512_sub_epi32(a,left),d=_mm512_sub_epi32(a,prev),e=_mm512_sub_epi32(q,prevZ);
          cost=_mm512_add_epi32(cost,_mm512_add_epi32(diff(dx,_mm512_mullo_epi32(h1,scale)),diff(d,e)));
          if(curves){
            auto ddx=_mm512_add_epi32(dx,_mm512_sub_epi32(_mm512_loadu_si512(p+k-2),left));
            bend=_mm512_add_epi32(bend,diff(ddx,_mm512_mullo_epi32(h2,scale)));
            if(r>=2)bend=_mm512_add_epi32(bend,diff(_mm512_sub_epi32(d,dy),_mm512_sub_epi32(e,ey)));
          }
          prev=a;prevZ=q;dy=d;ey=e;
        }
      }
      auto score=[&](__m512i a,int mass,int bound){
        if(!mass)return 15;
        auto q=_mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a)),_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a,1)));
        I sum=_mm512_reduce_add_epi64(q);
        return bound+int(clamp<I>(sum*(bw+bh)/(I(mass)*m+1),-bound,bound));
      };
      int a=score(cost,hx.first*hy.mass+hx.mass*hy.first,12);
      int d=curves?score(bend,hx.second*hy.mass+hx.mass*hy.second,7):15;
      int key=a+25*(d+16*int(!u || !v));
      int bit=io.bitCore(cxSign(i),0,io.swift.signContext(key,bw,-1));
      io.swift.addSign(key,bw,bit);
      co[i]=bit?-m:m;
      if(j+1<count)for(int r=0;r<bh;++r)for(int s=0;s<bw;s+=16){
        int k=(r+1)*pitch+2+s;
        auto a=_mm512_loadu_si512(p+k),b=_mm512_loadu_si512(z+r*bw+s);
        _mm512_storeu_si512(p+k,bit?_mm512_sub_epi32(a,b):_mm512_add_epi32(a,b));
      }
    }
  }
  template<class T>
  void swiftSigns(int bw,int bh,int* co,const uint16_t* order,int count,int x,int y,const int* pred,int sx,int sy){
    static constexpr bool wide=sizeof(T)==8;
    constexpr int lanes=wide?4:8;
    const bool curves=!groupMacro && x>=0 && y>=0 && x+bw<=w && y+bh<=h;
    const int *hy,*unused;
    txMats(bh,0,&unused,&hy);
    static const auto transpose=[] {
      std::array<std::array<int,1024>,3> result{};
      for(int n:{8,16,32}){
        const int *f,*h;
        txMats(n,0,&f,&h);
        for(int j=0;j<n;++j)for(int i=0;i<n;++i)
          result[n/16][i*n+j]=h[j*n+i];
      }
      return result;
    }();
    const auto& cols=transpose[bw/16];
    // Two left slots keep horizontal differences within each row. The
    // first row can also reference the decoded top edge. All sums stay Q14.
    const int pitch=bw+2;
    T p[33*34],b[33*34];
    if(y)for(int s=0;s<bw;++s){
      p[2+s]=T(16384)*ref(x+s*sx+sx/2,y-1);
      b[2+s]=0;
    }
    for(int r=0;r<bh;++r){
      const int k=(r+1)*pitch+2;
      p[k-2]=b[k-2]=b[k-1]=0;
      if(x)p[k-1]=T(16384)*ref(x-1,y+r*sy+sy/2);
      const int* row=pred+(r*sy+sy/2)*(bw*sx);
      for(int s=0;s<bw;++s)p[k+s]=T(16384)*row[s*sx+sx/2];
    }
    auto load=[](const T* v){return _mm256_loadu_si256((const __m256i*)v);};
    auto add=[](__m256i a,__m256i b){return wide?_mm256_add_epi64(a,b):_mm256_add_epi32(a,b);};
    auto sub=[](__m256i a,__m256i b){return wide?_mm256_sub_epi64(a,b):_mm256_sub_epi32(a,b);};
    auto mag=[](__m256i v){
      if(!wide)return _mm256_abs_epi32(v);
      const auto sign=_mm256_cmpgt_epi64(_mm256_setzero_si256(),v);
      return _mm256_sub_epi64(_mm256_xor_si256(v,sign),sign);
    };
    auto total=[](__m256i v){
      if(!wide)v=_mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)),
                                 _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v,1)));
      auto t=_mm_add_epi64(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
      return _mm_cvtsi128_si64(t)+_mm_extract_epi64(t,1);
    };
    for(int j=0;j<count;++j){
      int i=order[j],m=abs(co[i]),u=i%bw,v=i/bw;
      auto cost=_mm256_setzero_si256(),mass=cost,bend=cost,norm=cost;
      const int* col=cols.data()+u*bw;
      for(int r=0;r<bh;++r){
        const int row=(r+1)*pitch+2;
        // 23-bit magnitude times one matrix entry fits in int32.
        const auto scale=_mm256_set1_epi32(m*hy[r*bh+v]);
        for(int s=0;s<bw;s+=lanes){
          const int k=row+s;
          const auto h4=wide?_mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(col+s)))
                            :_mm256_loadu_si256((const __m256i*)(col+s));
          const auto z=wide?_mm256_mul_epi32(h4,scale):_mm256_mullo_epi32(h4,scale);
          _mm256_storeu_si256((__m256i*)(b+k),z);
        }
      }
      for(int r=0;r<bh;++r){
        for(int s=0;s<bw;s+=lanes){
          const int k=(r+1)*pitch+2+s;
          const auto a=load(p+k),z=load(b+k);
          if(!s && !x){p[k-1]=p[k];b[k-1]=b[k];}
          auto score=[&](int t,bool second){
            const auto ap=load(p+k-t),zp=load(b+k-t);
            auto d=sub(a,ap),e=sub(z,zp);
            auto diff=[&](){return sub(mag(sub(d,e)),mag(add(d,e)));};
            cost=add(cost,diff());mass=add(mass,mag(e));
            if(second){
              d=add(d,sub(load(p+k-2*t),ap));
              e=add(e,sub(load(b+k-2*t),zp));
              if(t==1 && !s)e=_mm256_blend_epi32(e,_mm256_setzero_si256(),wide?15:3);
              bend=add(bend,diff());norm=add(norm,mag(e));
            }
          };
          score(1,curves);
          if(r || y)score(pitch,curves && r>=2);
        }
      }
      int a=12+int(clamp<I>(total(cost)*(bw+bh)/(total(mass)+1),-12,12));
      int d=total(norm)?7+int(clamp<I>(total(bend)*(bw+bh)/(total(norm)+1),-7,7)):15;
      int flat=u==0||v==0;
      const int key=a+25*(d+16*flat);
      int bit=io.bitCore(cxSign(i),0,io.swift.signContext(key,bw,-1));
      io.swift.addSign(key,bw,bit);
      co[i]=bit?-m:m;
      if(j+1<count)for(int r=0;r<bh;++r)for(int s=0;s<bw;s+=lanes){
        int k=(r+1)*pitch+2+s;
        auto a=load(p+k),z=load(b+k);
        _mm256_storeu_si256((__m256i*)(p+k),bit?sub(a,z):add(a,z));
      }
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
