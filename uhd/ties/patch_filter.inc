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

// Aligned 2x2 luma means use the same centred grid as the 4:2:0 samples.
struct ChromaFilter {
  static constexpr int K=16,classes=4;
  array<array<int,K>,classes> coeff{};
  static V down(const V& raw,int w,int h) {
    const int cw=(w+1)/2,ch=(h+1)/2;
    V y2(size_t(2)*cw*ch);
    for (int j=0;j<ch;++j) for (int i=0;i<cw;++i) {
      const int k=2*(j*cw+i);
      int v=2;
      for (int y=2*j;y<=2*j+1;++y) for (int x=2*i;x<=2*i+1;++x)
        v+=readSample(raw.data(),min(y,h-1)*w+min(x,w-1));
      y2[k]=uint8_t(v>>2); y2[k+1]=uint8_t(v>>10);
    }
    return y2;
  }
  static int taps(const uint8_t* uv,const uint8_t* luma,int w,int h,int x,int y,int* f) {
    const int k=y*w+x,c=readSample(uv,k),p=readSample(luma,k);
    const auto pos=[&](int i,int j){return clamp(y+j,0,h-1)*w+clamp(x+i,0,w-1);};
    int sum=0,ys=0,yy=0,cy=0,close=0,nearby=0;
    const int dx[]={1,0,1,1},dy[]={0,1,1,-1};
    int range=0;
    for (int d=0;d<4;++d) {
      f[d]=f[d+4]=f[d+8]=0;
      for (int s:{-1,1}) {
        const int a=pos(s*dx[d],s*dy[d]);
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
    I sums[classes][K][K+1]{};
    for (int y=0;y<h;++y) for (int x=(5-y*w%5)%5;x<w;x+=5) {
      int f[K];
      const int c=taps(uv,luma,w,h,x,y,f);
      const int k=y*w+x,s=readSample(src,k),d=s-readSample(uv,k);
      const int edge=max(x?abs(s-readSample(src,k-1)):0,y?abs(s-readSample(src,k-w)):0);
      for (int j=0;j<K;++j) {
        const I a=I(edge>=24?48:32)*f[j];
        sums[c][j][K]+=a*d;
        for (int i=0;i<=j;++i) sums[c][j][i]+=a*f[i];
      }
    }
    solvePatch(sums,coeff);
  }
  void apply(const uint8_t* uv,const uint8_t* luma,uint8_t* dst,int w,int h,int workers) const {
    restoreRows(h,workers,[&](int first,int last) {
      for (int y=first;y<last;++y) for (int x=0;x<w;++x) {
        int f[K],sum=0;
        const auto& a=coeff[taps(uv,luma,w,h,x,y,f)];
        for (int j=0;j<K;++j) sum+=a[j]*f[j];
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
    int t[5][5];
    const int p=readSample(raw.data(),y*w+x);
    lo=hi=0;
    for (int j=-2;j<=2;++j) {
      const auto* row=raw.data()+size_t(2)*w*clamp(y+j,0,h-1);
      for (int i=-2;i<=2;++i) {
        const int z=readSample(row,clamp(x+i,0,w-1))-p;
        t[2+j][2+i]=z;
        if (abs(i)<=1 && abs(j)<=1) {lo=min(lo,z);hi=max(hi,z);}
      }
    }
    int xx=0,xy=0,yy=0;
    for (int j=1;j<=3;++j) for (int i=1;i<=3;++i) {
      const int dx=t[j][i+1]-t[j][i-1],dy=t[j+1][i]-t[j-1][i];
      xx+=dx*dx;xy+=dx*dy;yy+=dy*dy;
    }
    const auto at=[&](int i,int j) {
      if (xy<0) j=-j;
      return xx>=yy ? t[2+j][2+i] : t[2+i][2+j];
    };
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
    I sums[classes][K][K+1]{};
    const auto add=[&](int x,int y,int wt) {
      int f[K],lo,hi;
      const int c=taps(raw,w,h,x,y,f,lo,hi);
      const int k=y*w+x,d=readSample(src,k)-readSample(raw.data(),k);
      for (int j=0;j<K;++j) {
        const I a=I(wt)*f[j];
        sums[c][j][K]+=a*d;
        for (int i=0;i<=j;++i) sums[c][j][i]+=a*f[i];
      }
    };
    for (int y=0;y<h;++y) for (int x=(13-y*w%13)%13;x<w;x+=13) {
      const int k=y*w+x,s=readSample(src,k);
      const int edge=max(x?abs(s-readSample(src,k-1)):0,y?abs(s-readSample(src,k-w)):0);
      add(x,y,32+(edge>=48 ? weight : 0));
    }
    // Include both flanks of an opposed pair so the fitted correction
    // also accounts for ringing outside the putative stroke.
    if (fine) for (int y=1;y+4<h;++y) for (int x=1;x+4<w;++x) {
      const int k=y*w+x;
      for (int step:{1,w}) {
        const int s=readSample(src,k),a=readSample(src,k+step)-s;
        if (abs(a)<48) continue;
        for (int length=1;length<=3;++length) {
          const int b=readSample(src,k+(length+1)*step);
          const int z=readSample(src,k+length*step)-b;
          if ((z<0)!=(a<0) || abs(z)<48 || 2*abs(s-b)>min(abs(a),abs(z))) continue;
          for (int j=0;j<=length+1;++j) {
            const int pos=k+j*step;
            add(pos%w,pos/w,(j>0 && j<=length)?8:4);
          }
          break;
        }
      }
    }
    solvePatch(sums,coeff);
  }
  // Same luma, identical table lengths. All rate and luma terms cancel.
  // Keep the original table if either chroma plane or its edges regress.
  void chooseChroma(const V& raw,const V& src,V& out,int w,int h,const FilterTable& table) {
    const V legacy=applyFilter(raw,w,h,table,1,1);
    const int cw=(w+1)/2,ch=(h+1)/2;
    for (int p=0;p<2;++p) {
      const int off=w*h+p*cw*ch;
      I pixels=0,edges=0;
      for (int y=0;y<ch;++y) for (int x=0;x<cw;++x) {
        const int k=off+y*cw+x;
        const int s=readSample(src.data(),k);
        const int a=readSample(out.data(),k)-s,b=readSample(legacy.data(),k)-s;
        pixels+=a*a-b*b;
        const auto delta=[&](int j) {
          const int t=readSample(src.data(),j);
          if (abs(s-t)<24) return 0;
          const int u=a+t-readSample(out.data(),j),v=b+t-readSample(legacy.data(),j);
          return u*u-v*v;
        };
        if (x) edges+=delta(k-1);
        if (y) edges+=delta(k-cw);
      }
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
    restoreRows(h,workers,[&](int first,int last) {
      for (int y=first;y<last;++y) for (int x=0;x<w;++x) {
        int f[K],lo,hi,sum=0;
        const auto& a=coeff[taps(raw,w,h,x,y,f,lo,hi)];
        for (int j=0;j<K;++j) sum+=a[j]*f[j];
        const int extra=min(8,(hi-lo)/10),k=y*w+x;
        const int v=clamp(readSample(raw.data(),k)+clamp(rnd(sum,128),lo-extra,hi+extra),0,1023);
        out[2*k]=uint8_t(v);
        out[2*k+1]=uint8_t(v>>8);
      }
    });
    return out;
  }
};
