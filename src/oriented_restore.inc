// Classical fixed-support, direction-adaptive restoration. In an opted-in
// frame ICR1's Y table uses these eight tap features, not the legacy ones.
// U/V keep exactly the legacy taps. No externally fitted model, no source
// access in the decoder. The estimator fits each frame's 32 legal Y integers.
struct OrientedRow {
  FilterRow row;
  explicit OrientedRow(const uint8_t* raw,int w,int h,int y):row(raw,w,h,y) {}
  int tap(int x,int* f,int& lo,int& hi) const {
    const int n=row.width,p=readSample(row.c,x);
    const auto at=[&](const uint8_t* r,int dx) {return readSample(r,clamp(x+dx,0,n-1))-p;};
    const int l=at(row.c,-1),r=at(row.c,1),t=at(row.b,0),b=at(row.d,0);
    const int tl=at(row.b,-1),tr=at(row.b,1),bl=at(row.d,-1),br=at(row.d,1);
    const int a[]={l,t,tl,tr},z[]={r,b,br,bl};
    lo=p+min({0,l,r,t,b,tl,tr,bl,br}); hi=p+max({0,l,r,t,b,tl,tr,bl,br});
    const int cross[]={1,0,3,2};
    const int grad[]={6*abs(l-r)+2*abs(tl-tr)+2*abs(bl-br),
                      6*abs(t-b)+2*abs(tl-bl)+2*abs(tr-br),
                      5*abs(tl-br)+3*abs(l-b)+3*abs(t-r),
                      5*abs(tr-bl)+3*abs(r-b)+3*abs(t-l)};
    int m=0;
    for (int k=1;k<4;++k) if (grad[k]<grad[m]) m=k;
    const int u=cross[m];
    const int second[]={at(row.c,-2)+at(row.c,2),at(row.a,0)+at(row.e,0),
                        at(row.a,-2)+at(row.e,2),at(row.a,2)+at(row.e,-2)};
    const auto sat=[](int v,int s) {return clamp(v,-s,s);};
    f[0]=a[m]+z[m]; f[1]=a[u]+z[u];
    f[2]=second[m]; f[3]=second[u];
    f[4]=sat(a[m],16)+sat(z[m],16);
    f[5]=sat(a[u],24)+sat(z[u],24);
    f[6]=sat(tl,32)+sat(tr,32)+sat(bl,32)+sat(br,32);
    f[7]=std::clamp(0,min(a[u],z[u]),max(a[u],z[u]));
    const int range=hi-lo, imbalance=abs(a[u]+z[u]);
    if (range<=22) return 0;
    if (range<=70) return 1;
    if (grad[m]*3<grad[u] && imbalance*4<range*3) return 2;
    return 3;
  }
};
static void accumulateOrientedY(const V& raw,const uint8_t* source,int w,int h,OrientedSums& sums,int gradWeight,const vector<uint8_t>* unit,int group) {
  constexpr int K=32;
  const auto add=[&](int k,const int* a,int m,const int* b,int v,int weight) {
    if (!weight) return;
    k*=8; m*=8;
    for (int j=0;j<8;++j) {
      const I a0=I(a[j])*weight,b0=I(b[j])*weight;
      sums[k+j][K]+=a0*v; sums[m+j][K]+=b0*v;
      for (int i=0;i<8;++i) {
        sums[k+j][k+i]+=a0*a[i]; sums[m+j][m+i]+=b0*b[i];
        sums[k+j][m+i]+=a0*b[i]; sums[m+j][k+i]+=b0*a[i];
      }
    }
  };
  for (int y=0;y<h;++y) {
    const auto* row=source+2*size_t(w)*y;
    const OrientedRow here(raw.data(),w,h,y), up(raw.data(),w,h,max(0,y-1));
    for (int x=(17-(size_t(y)*w)%17)%17;x<w;x+=17) {
      if (unit && (*unit)[(y/128)*((w+127)/128)+x/128]!=group) continue;
      int a[8],b[8]{},lo,hi; const int k=here.tap(x,a,lo,hi);
      const int orig=readSample(row,x), err=orig-readSample(here.row.c,x);
      add(k,a,0,b,err,32);
      if (!gradWeight) continue;
      for (int axis=0;axis<2;++axis) {
        if ((!axis && !x) || (axis && !y)) continue;
        const auto& prev=axis?up:here;
        const int pos=x-int(!axis);
        const int op=readSample(row-(axis?2*size_t(w):0),pos);
        const int dg=orig-op;
        if (abs(dg)<40) continue;
        const int m=prev.tap(pos,b,lo,hi);
        for (int i=0;i<8;++i) b[i]=-b[i];
        add(k,a,m,b,err-(op-readSample(prev.row.c,pos)),gradWeight);
      }
    }
  }
}
static void fitOrientedY(const V& raw,const uint8_t* source,int w,int h,FilterTable& table,int gradWeight,const vector<uint8_t>* unit=nullptr,int group=0,FrontTimes* front=nullptr) {
  constexpr int K=32;
  OrientedSums sums{};
  if (!front || unit || !orientedSums12(*front,raw.data(),w,h,gradWeight,sums))
    accumulateOrientedY(raw,source,w,h,sums,gradWeight,unit,group);
  double a[K][K+1]{};
  for (int i=0;i<K;++i) {
    for (int j=0;j<=K;++j) a[i][j]=double(sums[i][j]);
    a[i][i]+=std::max(100000.,a[i][i]*.001);
  }
  for (int i=0;i<K;++i) {
    const double p=a[i][i];
    for (int j=i+1;j<=K;++j) a[i][j]/=p;
    for (int z=i+1;z<K;++z) for (int j=i+1;j<=K;++j) a[z][j]-=a[z][i]*a[i][j];
  }
  for (int i=K-1;i>=0;--i) {
    for (int j=i+1;j<K;++j) a[i][K]-=a[i][j]*a[j][K];
    table[0][i/8][i%8]=clamp(int(std::nearbyint(a[i][K]*128)),-192,192);
  }
}
static V orientedRestore(const V& raw,int w,int h,const FilterTable& table,int workers=1) {
  V out=applyFilter(raw,w,h,table,workers,1);
  restoreRows(h,workers,[&](int first,int last) {
  for (int y=first;y<last;++y) {
    const OrientedRow row(raw.data(),w,h,y);
    uint8_t* dst=out.data()+2*size_t(w)*y;
    for (int x=0;x<w;++x) {
      int f[8],lo,hi,dot=0;
      const auto& coef=table[0][row.tap(x,f,lo,hi)];
      for (int j=0;j<8;++j) dot+=coef[j]*f[j];
      const int z=clamp(readSample(row.row.c,x)+rnd(dot,128),lo,hi);
      dst[2*x]=uint8_t(z); dst[2*x+1]=uint8_t(z>>8);
    }
  }
  });
  return out;
}
