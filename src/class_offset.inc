// CCSO-inspired self-guided luma offsets; not AV2 syntax. Four luma bands,
// three support-amplitude bins, six unordered ternary edge pairs. Native
// sample and gradient loss choose legal signed 8-bit entries (+/-12 codes).
constexpr int offsetClasses=72;
static int offsetClass(const V& raw,int w,int p,int t,int& lo,int& hi) {
  const int y=readSample(raw.data(),p);
  lo=hi=y;
  int delta[4];
  const int step[4]={1,w,w+1,w-1};
  int merit=-1,d0=0,d1=0;
  for (int a=0;a<4;++a) {
    const int u=readSample(raw.data(),p-step[a])-y,v=readSample(raw.data(),p+step[a])-y;
    const int score=(a<2?4:3)*(max(abs(u),abs(v))+abs(u-v));
    lo=min(lo,y+min(u,v)); hi=max(hi,y+max(u,v));
    if (score>merit) { merit=score; d0=u; d1=v; }
  }
  const int range=hi-lo;
  delta[0]=(d0>t)-(d0<-t)+1; delta[1]=(d1>t)-(d1<-t)+1;
  const int a=min(delta[0],delta[1]),b=max(delta[0],delta[1]);
  const int pair=3*a-a*(a+1)/2+b;
  return 18*(y>>8)+6*(int(range>=56)+int(range>=152))+pair;
}
static V classOffset(V& raw,int w,int h,int q,const uint8_t* ref,const V& control) {
  V table(offsetClasses,12);
  const V prev=raw;
  const int t=clamp(q/11,5,22);
  if (ref) {
    struct Eq { I matrix[offsetClasses][offsetClasses]{}, rhs[offsetClasses]{}; };
    auto e=make_unique<Eq>();
    for (int y=2;y<h-2;++y) for (int x=2+(13-y*w%13)%13;x<w-1;x+=13) {
      const int p=y*w+x;
      int lo,hi; const int c=offsetClass(prev,w,p,t,lo,hi);
      const int source=readSample(ref,p),rec=readSample(prev.data(),p);
      e->matrix[c][c]+=8;
      e->rhs[c]+=8*(source-rec);
      for (int axis=0;axis<2;++axis) {
        const int step=axis?w:1,other=p-step;
        const int g=source-readSample(ref,other),r=rec-readSample(prev.data(),other);
        const int wt=abs(g)>=48 ? 18 : (abs(g)<=8 && !((axis?y:x)&3)) ? 8 : 2;
        const int d=offsetClass(prev,w,other,t,lo,hi);
        if (c==d) continue;
        e->matrix[c][c]+=wt; e->matrix[d][d]+=wt; e->matrix[c][d]-=wt; e->matrix[d][c]-=wt;
        e->rhs[c]+=wt*(g-r); e->rhs[d]-=wt*(g-r);
      }
    }
    int o[offsetClasses]{};
    for (int j=0;j<3;++j) for (int i=0;i<offsetClasses;++i) {
      const int a=j&1 ? offsetClasses-i-1 : i;
      I r=e->rhs[a];
      for (int b=0;b<offsetClasses;++b) if (b!=a) r-=e->matrix[a][b]*o[b];
      o[a]=clamp(rnd(r,e->matrix[a][a]+max<I>(256,e->matrix[a][a]/32)),-12,12);
    }
    for (int a=0;a<offsetClasses;++a) table[a]=uint8_t(12+o[a]);
  } else {
    ck(control.size()==offsetClasses && *max_element(control.begin(),control.end())<=24);
    table=control;
  }
  for (int y=1;y<h-1;++y) for (int x=1;x<w-1;++x) {
    const int p=y*w+x;
    int lo,hi; const int cls=offsetClass(prev,w,p,t,lo,hi);
    const int r=readSample(prev.data(),p),range=hi-lo;
    const int d=clamp(int(table[cls])-12,-max(2,range/4),max(2,range/4));
    const int z=clamp(r+d,max(0,lo-2),min(1023,hi+2));
    raw[2*p]=uint8_t(z); raw[2*p+1]=uint8_t(z>>8);
  }
  return table;
}
