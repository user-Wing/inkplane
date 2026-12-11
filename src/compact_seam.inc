// One byte per 64px segment, four fixed decoder classes, four selected
// strengths. Compared to a per-pixel ISF4 mask, this represents coherent
// changes in quantization bias along the join with much less side data.
static V compactSeams(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* orig,const V& packed,int span=64) {
  V out;
  size_t at=0;
  static constexpr int taps[6]={1,3,8,-8,-3,-1},str[4]={0,4,6,8};
  for (int axis=0;axis<2;++axis) {
    const V prior=raw;
    const int across=axis?w:1,along=axis?1:w,len=axis?h:w,other=axis?w:h;
    const auto sample=[&](int p) {return readSample(prior.data(),p);};
    for (const auto& job:jobs) if (!job.component && (axis?job.rect.y:job.rect.x)>0) {
      const auto& r=job.rect;
      const int coord=axis?r.y:r.x,lo=axis?r.x:r.y,n=axis?r.w:r.h;
      const int start=coord*across+lo*along;
      for (int seg=0;seg<n;seg+=span) {
        I loss[4][4]{};
        int code=0;
        if (!orig) { ck(at<packed.size()); code=packed[at++]; }
        const auto visit=[&](bool fit) {
          if (coord<3 || coord+2>=len) return;
          for (int j=seg;j<min(n,seg+span);++j) {
            const int p=start+j*along,u=lo+j;
            int a[6]; for (int k=0;k<6;++k) a[k]=sample(p+(k-3)*across);
            const int rawDiff=a[3]-a[2],d=abs(rawDiff),s=rawDiff<0?-1:1;
            const int g0=a[2]-a[1],g1=a[4]-a[3],g2=a[1]-a[0],g3=a[5]-a[4];
            const int gate=clamp(q+20,54,196),edge=max({abs(g0),abs(g1),abs(g2),abs(g3)});
            if (d<3 || d>gate || edge>gate/2) continue;
            const int slope=rnd(2*(g0+g1)+g2+g3,6);
            const int v=s*clamp(d-s*slope,0,d);
            if (!v) continue;
            const auto side=[&](int b){return sample(b)-sample(b-across);};
            const int ag=u?side(p-along):rawDiff,bg=u+1<other?side(p+along):rawDiff;
            const int rough=max(abs(ag-rawDiff),abs(bg-rawDiff));
            const int cls=4*edge<=d && rough<=max(8,d/2) ? 0 : 2*edge<=d && rough<=d+8 ? 1 :
                           2*edge<=d ? 2 : 3;
            const auto shift=[&](int c,int k) {return clamp(a[k]+rnd(v*str[c]*taps[k],128),0,1023)-a[k];};
            if (fit) {
              int src[6]; for (int k=0;k<6;++k) src[k]=readSample(orig,p+(k-3)*across);
              const int g=src[3]-src[2],err=rawDiff-g;
              for (int c=1;c<4;++c) {
                const int t=shift(c,3)-shift(c,2),f=abs(g)<=8?18:6;
                I e=I(t)*(t+2*err)*f;
                for (int k=0;k<6;++k) {const int z=shift(c,k);e+=I(z)*(z+2*(a[k]-src[k]));}
                if (abs(g)>=32 && I(g)*t<0 && abs(rawDiff+t)<abs(g)) e+=I(18)*abs(g)*abs(t);
                loss[cls][c]+=e;
              }
            } else {
              const int c=(code>>(2*cls))&3;
              if (!c) continue;
              for (int k=0;k<6;++k) {
                const int v=a[k]+shift(c,k),at=p+(k-3)*across;
                raw[2*at]=uint8_t(v);raw[2*at+1]=uint8_t(v>>8);
              }
            }
          }
        };
        if (orig) {
          visit(true);
          for (int cls=0;cls<4;++cls) code|=int(min_element(loss[cls],loss[cls]+4)-loss[cls])<<(2*cls);
          out.push_back(uint8_t(code));
        }
        visit(false);
      }
    }
  }
  if (!orig) ck(at==packed.size());
  return out;
}

static V compactFine(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* orig,const V& packed) {
  constexpr int span=16;
  if (orig) {
    const V p=compactSeams(raw,w,h,jobs,q,orig,{},span);
    if (p.empty()) return {};
    uLongf n=compressBound(uLong(p.size())); V out(n);
    ck(compress2(out.data(),&n,p.data(),uLong(p.size()),6)==Z_OK);
    out.resize(n); return out;
  }
  size_t count=0;
  for (const auto& job:jobs) if (!job.component) {
    const auto& r=job.rect;
    count+=(r.x?(r.h+span-1)/span:0)+(r.y?(r.w+span-1)/span:0);
  }
  ck(count>0 && !packed.empty());
  V plain(count); uLongf n=uLongf(count),used=uLongf(packed.size());
  ck(uncompress2(plain.data(),&n,packed.data(),&used)==Z_OK && n==count && used==packed.size());
  compactSeams(raw,w,h,jobs,q,nullptr,plain,span);
  return {};
}
