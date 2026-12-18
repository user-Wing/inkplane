template<size_t classes,size_t K>
static void solvePatch(const I (&sums)[classes][K][K+1],array<array<int,K>,classes>& coeff) {
  for (int c=0;c<int(classes);++c) {
    double a[K][K+1]{};
    for (int i=0;i<int(K);++i) {
      for (int j=0;j<int(K);++j) a[i][j]=double(sums[c][max(i,j)][min(i,j)]);
      a[i][i]+=max(250000.,a[i][i]*.0005);
      a[i][K]=double(sums[c][i][K]);
    }
    for (int i=0;i<int(K);++i) {
      for (int j=i+1;j<=int(K);++j) a[i][j]/=a[i][i];
      for (int z=i+1;z<int(K);++z)
        for (int j=i+1;j<=int(K);++j) a[z][j]-=a[z][i]*a[i][j];
    }
    for (int i=int(K)-1;i>=0;--i) {
      for (int j=i+1;j<int(K);++j) a[i][K]-=a[i][j]*a[j][K];
      coeff[c][i]=clamp(int(nearbyint(a[i][K]*128)),-127,127);
    }
    // Quantisation or a saturated tap can spoil the cancellation
    // between highly correlated features. Refit on the Q7 lattice.
    for (int it=0;it<12;++it) {
      bool changed=false;
      for (int i=0;i<int(K);++i) {
        const auto& m=sums[c];
        I b=m[i][K]*128;
        for (int j=0;j<int(K);++j) if (i!=j) b-=m[max(i,j)][min(i,j)]*coeff[c][j];
        const I div=m[i][i]+max<I>(250000,m[i][i]/2000);
        const int v=int(clamp<I>((b+(b>=0?div/2:-div/2))/div,-127,127));
        changed|=v!=coeff[c][i];
        coeff[c][i]=v;
      }
      if (!changed) break;
    }
  }
}

static int patchStripes(int w,int h,int workers) {
  return min({h,max(1,workers),(w*h+65535)/65536});
}

template<class Work>
static void patchRows(int h,int n,Work work) {
  if (n<=1) { work(0,0,h); return; }
  vector<Job> jobs(n);
  runJobs(jobs,n,[&](Job& job) {
    const int i=int(&job-jobs.data());
    work(i,h*i/n,h*(i+1)/n);
  },0,n);
}

// Each stripe accumulates integer products privately. Merge before the
// floating-point solve so the coefficients do not depend on task order.
template<size_t classes,size_t K,class Work>
static void fitPatchRows(int w,int h,array<array<int,K>,classes>& coeff,Work work) {
  static_assert(K%4==0);
  struct Stats { I sums[classes][K][K+1]{}; };
  const int n=patchStripes(w,h,Pic::envOn("INK_P2_PATCH")?4:32);
  vector<Stats> partial(n);
  patchRows(h,n,[&](int id,int first,int last) {
    work(first,last,[&](int c,const int* f,int d,int wt) {
      // A zero feature vector contributes neither a product nor an error term.
      if constexpr (K==20) {
        auto both=_mm256_or_si256(_mm256_loadu_si256((const __m256i*)f),
                                  _mm256_loadu_si256((const __m256i*)(f+8)));
        auto tail=_mm_loadu_si128((const __m128i*)(f+16));
        if (_mm256_testz_si256(both,both) && _mm_testz_si128(tail,tail)) return;
      }
      auto& sums=partial[id].sums[c];
      for (int j=0;j<int(K);++j) {
        const int a=wt*f[j];
        sums[j][K]+=I(a)*d;
        const auto scale=_mm256_set1_epi32(a);
        // The unused upper triangle can absorb the remainder of each vector.
        for (int i=0;i<=j;i+=4) {
          const auto x=_mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*)(f+i)));
          auto* p=(__m256i*)(sums[j]+i);
          _mm256_storeu_si256(p,_mm256_add_epi64(_mm256_loadu_si256(p),_mm256_mul_epi32(scale,x)));
        }
      }
    });
  });
  auto& sums=partial[0].sums;
  for (int i=1;i<n;++i) for (size_t c=0;c<classes;++c)
    for (size_t j=0;j<K;++j) for (size_t k=0;k<=K;++k) sums[c][j][k]+=partial[i].sums[c][j][k];
  solvePatch(sums,coeff);
}

// Aligned 2x2 luma means use the same centred grid as the 4:2:0 samples.
struct ChromaFilter {
  static constexpr int K=16,classes=4;
  array<array<int,K>,classes> coeff{};
  static V down(const V& raw,int w,int h) {
    const int cw=(w+1)/2,ch=(h+1)/2;
    V y2(size_t(2)*cw*ch);
    for (int j=0;j<ch;++j) {
      const auto* a=raw.data()+4*j*w;
      const auto* b=2*j+1<h ? a+2*w : a;
      auto* dst=y2.data()+2*j*cw;
      int i=0;
      for (;2*i+16<=w;i+=8) {
        const auto v=_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(a+4*i)),
                                      _mm256_loadu_si256((const __m256i*)(b+4*i)));
        const auto pairs=_mm256_madd_epi16(v,_mm256_set1_epi16(1));
        const auto avg=_mm256_srli_epi32(_mm256_add_epi32(pairs,_mm256_set1_epi32(2)),2);
        _mm_storeu_si128((__m128i*)(dst+2*i),_mm_packus_epi32(_mm256_castsi256_si128(avg),_mm256_extracti128_si256(avg,1)));
      }
      for (;i<cw;++i) {
        const int x=2*i,r=min(x+1,w-1);
        const int v=readSample(a,x)+readSample(a,r)+readSample(b,x)+readSample(b,r)+2;
        dst[2*i]=uint8_t(v>>2); dst[2*i+1]=uint8_t(v>>10);
      }
    }
    return y2;
  }
  static int taps(const uint8_t* uv,const uint8_t* luma,int w,int h,int x,int y,int* f) {
    const int k=y*w+x,c=readSample(uv,k),p=readSample(luma,k);
    const auto pos=[&](int i,int j){return clamp(y+j,0,h-1)*w+clamp(x+i,0,w-1);};
    int sum=0,ys=0,yy=0,cy=0,close=0,nearby=0;
    const int left=x?-1:0,right=x+1<w?1:0,up=y?-w:0,down=y+1<h?w:0;
    const int delta[]={left,right,up,down,left+up,right+down,left+down,right+up};
    int range=0;
    for (int d=0;d<4;++d) {
      f[d]=f[d+4]=f[d+8]=0;
      for (int s=0;s<2;++s) {
        const int a=k+delta[2*d+s];
        const int z=readSample(uv,a)-c,l=readSample(luma,a)-p;
        range=max(range,abs(z));
        f[d]+=z;f[d+4]+=clamp(z,-12,12);
        f[d+8]+=clamp(z,-42,42);
        sum+=z;ys+=l;yy+=l*l;cy+=z*l;
        close+=clamp(z,-24,24)*max(0,32-abs(l));
        nearby+=clamp(z,-64,64)*max(0,96-abs(l));
      }
    }
    // The local linear intercept predicts chroma at the central luma.
    const I den=9*yy-ys*ys+4096;
    f[12]=rnd(I(sum)*(yy+455)-I(cy)*ys,den);
    f[13]=rnd(close,32);
    f[14]=rnd(nearby,96);
    f[15]=readSample(uv,pos(-2,0))+readSample(uv,pos(2,0))+
          readSample(uv,pos(0,-2))+readSample(uv,pos(0,2))-4*c;
    return int(range>6)+int(range>20)+int(range>64);
  }
  void fit(const uint8_t* uv,const uint8_t* luma,const uint8_t* src,int w,int h) {
    fitPatchRows(w,h,coeff,[&](int first,int last,auto add) {
      for (int y=first;y<last;++y) for (int x=(5-y*w%5)%5;x<w;x+=5) {
        int f[K];
        const int c=taps(uv,luma,w,h,x,y,f);
        const int k=y*w+x,s=readSample(src,k),d=s-readSample(uv,k);
        const int edge=max(x?abs(s-readSample(src,k-1)):0,y?abs(s-readSample(src,k-w)):0);
        add(c,f,d,edge>=24?48:32);
      }
    });
  }
  void apply(const uint8_t* uv,const uint8_t* luma,uint8_t* dst,int w,int h,int workers) const {
    patchRows(h,patchStripes(w,h,workers),[&](int,int first,int last) {
      for (int y=first;y<last;++y) for (int x=0;x<w;++x) {
        int f[K];
        const auto& a=coeff[taps(uv,luma,w,h,x,y,f)];
        const int sum=dotDct10(a.data(),f,K);
        const int k=y*w+x,v=clamp(readSample(uv,k)+rnd(sum,128),0,1023);
        dst[2*k]=uint8_t(v);dst[2*k+1]=uint8_t(v>>8);
      }
    });
  }
};

// Per-frame luma restoration. Fold a 5x5 patch onto a common edge normal
// so transposes and reflections can share a single fixed-point filter.
struct PatchFilter {
  bool cross=false;
  ChromaFilter cc[2];
  static constexpr int K=20, classes=16;
  array<array<int,K>,classes> coeff{};
  static int taps(const V& raw,int w,int h,int x,int y,int* f,int& lo,int& hi) {
    int t[25];
    const int p=readSample(raw.data(),y*w+x);
    const int xs[]={max(x-2,0),max(x-1,0),x,min(x+1,w-1),min(x+2,w-1)};
    lo=hi=0;
    for (int j=-2;j<=2;++j) {
      const auto* row=raw.data()+size_t(2)*w*clamp(y+j,0,h-1);
      for (int i=0;i<5;++i) t[5*(2+j)+i]=readSample(row,xs[i])-p;
    }
    int xx=0,xy=0,yy=0;
    for (int j=1;j<=3;++j) for (int i=1;i<=3;++i) {
      const int k=j*5+i,dx=t[k+1]-t[k-1],dy=t[k+5]-t[k-5];
      lo=min(lo,t[k]);hi=max(hi,t[k]);
      xx+=dx*dx;xy+=dx*dy;yy+=dy*dy;
    }
    const int sx=xx>=yy?1:5,sy=(xx>=yy?5:1)*(xy<0?-1:1);
    const auto at=[&](int i,int j) {return t[12+i*sx+j*sy];};
    const auto clip=[](int v,int n){return clamp(v,-n,n);};
    const int dx[]={1,0,1,1,2,0,2,1,2,1},dy[]={0,1,1,-1,0,2,-1,-2,1,2};
    for (int k=0;k<10;++k) {
      const int a=at(dx[k],dy[k]),b=at(-dx[k],-dy[k]);
      f[k]=a+b;
      if (k<4) f[k+10]=clip(a,18)+clip(b,18);
      if (k<2) f[k+14]=clip(a,64)+clip(b,64);
    }
    const int range=hi-lo;
    {
      // Interpolate along the estimated tangent. Each opposite pair
      // uses the same fractional phase and a fixed, symmetric limiter.
      const int slope=min(16,(16*abs(xy)+max(xx,yy)/2)/max(1,max(xx,yy)));
      for (int r=1;r<=2;++r) {
        const int u=r*slope/16,v=r*slope%16;
        const auto line=[&](int sign) {
          return rnd((16-v)*at(-u*sign,r*sign)+v*at(-min(u+1,2)*sign,r*sign),16);
        };
        const int a=line(1),b=line(-1);
        f[14+r*2]=a+b;
        f[15+r*2]=clip(a,24)+clip(b,24);
      }
    }
    const int coherent=2*abs(xy)+abs(xx-yy)>xx+yy-(xx+yy)/4;
    const int peak=min(hi,-lo)*5<range;
    return (range<=18?0:range<=48?1:range<=128?2:3)+4*coherent+8*peak;
  }
  void fit(const V& raw,const uint8_t* src,int w,int h,int weight,bool fine) {
    fitPatchRows(w,h,coeff,[&](int first,int last,auto accumulate) {
      const auto add=[&](int x,int y,int wt) {
        int f[K],lo,hi;
        const int c=taps(raw,w,h,x,y,f,lo,hi);
        const int k=y*w+x,d=readSample(src,k)-readSample(raw.data(),k);
        accumulate(c,f,d,wt);
      };
      for (int y=first;y<last;++y) for (int x=(13-y*w%13)%13;x<w;x+=13) {
        const int k=y*w+x,s=readSample(src,k);
        const int edge=max(x?abs(s-readSample(src,k-1)):0,y?abs(s-readSample(src,k-w)):0);
        add(x,y,32+(edge>=48 ? weight : 0));
      }
      // Include both flanks of an opposed pair so the fitted correction
      // also accounts for ringing outside the putative stroke.
      if (fine) for (int y=max(first,1);y<min(last,h-4);++y) for (int x=1;x+4<w;++x) {
        const int k=y*w+x;
        const int s=readSample(src,k);
        for (int step:{1,w}) {
          const int a=readSample(src,k+step)-s;
          if (abs(a)<48) continue;
          for (int length=1;length<=3;++length) {
            const int b=readSample(src,k+(length+1)*step);
            const int z=readSample(src,k+length*step)-b;
            if ((z<0)!=(a<0) || abs(z)<48 || 2*abs(s-b)>min(abs(a),abs(z))) continue;
            for (int j=0;j<=length+1;++j) {
              add(x+(step==1?j:0),y+(step==1?0:j),(j>0 && j<=length)?8:4);
            }
            break;
          }
        }
      }
    });
  }
  // Same luma, identical table lengths. All rate and luma terms cancel.
  // Keep the original table if either chroma plane or its edges regress.
  void chooseChroma(const V& raw,const V& src,V& out,int w,int h,const FilterTable& table) {
    const V legacy=applyFilter(raw,w,h,table,8,1);
    const int cw=(w+1)/2,ch=(h+1)/2;
    for (int p=0;p<2;++p) {
      const int off=w*h+p*cw*ch;
      atomic<I> pixels{0},edges{0};
      patchRows(ch,patchStripes(cw,ch,32),[&](int,int first,int last) {
        I pixelDiff=0,edgeDiff=0;
        for (int y=first;y<last;++y) for (int x=0;x<cw;++x) {
          const int k=off+y*cw+x;
          const int s=readSample(src.data(),k);
          const int a=readSample(out.data(),k)-s,b=readSample(legacy.data(),k)-s;
          pixelDiff+=a*a-b*b;
          const auto delta=[&](int j) {
            const int t=readSample(src.data(),j);
            if (abs(s-t)<24) return 0;
            const int u=a+t-readSample(out.data(),j),v=b+t-readSample(legacy.data(),j);
            return u*u-v*v;
          };
          if (x) edgeDiff+=delta(k-1);
          if (y) edgeDiff+=delta(k-cw);
        }
        pixels+=pixelDiff;
        edges+=edgeDiff;
      });
      if (pixels>0 || edges>0) {
        cross=false;
        copy(legacy.begin()+2*w*h,legacy.end(),out.begin()+2*w*h);
        return;
      }
    }
  }
  V apply(const V& raw,int w,int h,const FilterTable& uv,int workers) const {
    V out=cross ? V(raw.size()) : applyFilter(raw,w,h,uv,workers,1);
    if (cross) {
      const auto luma=ChromaFilter::down(raw,w,h);
      const int cw=(w+1)/2,ch=(h+1)/2;
      for (int p=0;p<2;++p) {
        const size_t off=size_t(2)*(w*h+p*cw*ch);
        cc[p].apply(raw.data()+off,luma.data(),out.data()+off,cw,ch,workers);
      }
    }
    patchRows(h,patchStripes(w,h,workers),[&](int,int first,int last) {
      for (int y=first;y<last;++y) for (int x=0;x<w;++x) {
        int f[K],lo,hi;
        const auto& a=coeff[taps(raw,w,h,x,y,f,lo,hi)];
        const int sum=dotDct10(a.data(),f,16)+dotDct10(a.data()+16,f+16,4);
        const int extra=min(8,(hi-lo)/10),k=y*w+x;
        const int v=clamp(readSample(raw.data(),k)+clamp(rnd(sum,128),lo-extra,hi+extra),0,1023);
        out[2*k]=uint8_t(v);
        out[2*k+1]=uint8_t(v>>8);
      }
    });
    return out;
  }
};
