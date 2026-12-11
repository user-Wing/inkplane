// Experimental luma still tile: reversible 5/3 lifting, quantized subbands.
// Signed low-band DPCM and parent-/neighbor-conditioned significance groups.
// The rest of the frame, tile layout, CfL dependency and output format are unchanged.
static int liftFloor(int x,int shift) { return x>=0 ? x>>shift : -((-x+(1<<shift)-1)>>shift); }
static void lift53(int* x,int n,int* t,bool inverse) {
  if (n<2) return;
  const int l=(n+1)/2,k=n/2;
  if (!inverse) {
    for (int i=0;i<k;++i) t[l+i]=x[2*i+1]-liftFloor(x[2*i]+x[2*min(i+1,l-1)],1);
    for (int i=0;i<l;++i) t[i]=x[2*i]+liftFloor(t[l+max(0,i-1)]+t[l+min(i,k-1)]+2,2);
  } else {
    for (int i=0;i<l;++i) t[2*i]=x[i]-liftFloor(x[l+max(0,i-1)]+x[l+min(i,k-1)]+2,2);
    for (int i=0;i<k;++i) t[2*i+1]=x[l+i]+liftFloor(t[2*i]+t[2*min(i+1,l-1)],1);
  }
  copy_n(t,n,x);
}
struct LiftBand { int x,y,w,h,level,kind; };
static array<LiftBand,5> liftSizes(int w,int h) {
  array<LiftBand,5> sizes{};
  int n=0;
  for (;n<5 && min(w,h)>=8;++n) { sizes[n]={0,0,w,h,n,0}; w=(w+1)/2;h=(h+1)/2; }
  return sizes;
}
static void liftTransform(vector<int>& a,int stride,const array<LiftBand,5>& sizes,bool inverse) {
  int n=0;
  while (n<5 && sizes[n].w) ++n;
  if (!n) return;
  vector<int> line(max(sizes[0].w,sizes[0].h)),tmp(line.size());
  for (int j=0;j<n;++j) {
    const auto b=sizes[inverse?n-1-j:j];
    const auto rows=[&]{ for (int y=0;y<b.h;++y) lift53(a.data()+size_t(y)*stride,b.w,tmp.data(),inverse); };
    const auto cols=[&]{ for (int x=0;x<b.w;++x) {
      for (int y=0;y<b.h;++y) line[y]=a[size_t(y)*stride+x];
      lift53(line.data(),b.h,tmp.data(),inverse);
      for (int y=0;y<b.h;++y) a[size_t(y)*stride+x]=line[y];
    }};
    if (inverse) { cols(); rows(); } else { rows(); cols(); }
  }
}
static void liftSymbols(vector<int>& a,int w,int h,int q,AC& ac,const array<LiftBand,5>& sizes) {
  const bool encode=ac.enc;
  int count=0;
  while (count<5 && sizes[count].w) ++count;
  const auto magnitude=[&](int base,int absValue,int negative,int signCtx) {
    int j=0;
    for (;j<4;++j) if (!ac.bit(base+j,absValue>j+1)) break;
    int mag=1+j;
    if (j==4) {
      const int value=max(1,absValue-4);
      int lg=0,top=0;
      if (encode) for (int x=value;x>1;x>>=1) ++lg;
      while (ac.bit(base+4+min(3,top),top<lg)) ck(++top<=11);
      mag=4+(1<<top)+(top?ac.fixed(1312,top,value):0);
    }
    return ac.bit(signCtx,negative) ? -mag : mag;
  };
  const int lw=count?(sizes[count-1].w+1)/2:w,lh=count?(sizes[count-1].h+1)/2:h;
  const int dcStep=max(1,q/28);
  for (int j=0;j<lh;++j) for (int i=0;i<lw;++i) {
    const int at=j*w+i;
    const int x=i?a[at-1]:0,y=j?a[at-w]:0,z=i&&j?a[at-w-1]:0;
    const int p=i&&j?clampi(x+y-z,min(x,y),max(x,y)):i?x:j?y:0;
    const int res=encode?rnd(a[at],dcStep)-p:0,ctx=min(3,abs(x-y));
    a[at]=p+(ac.bit(1344+ctx,res!=0)?magnitude(1360+8*ctx,abs(res),res<0,1400+ctx):0);
    ck(abs(a[at])<2048);
  }
  for (int l=count-1;l>=0;--l) {
    const int cw=sizes[l].w,ch=sizes[l].h,sw=(cw+1)/2,sh=(ch+1)/2;
    for (int b=0;b<3;++b) {
      const bool hx=b!=1,hy=b!=0;
      const int ox=hx?sw:0,oy=hy?sh:0,bw=hx?cw-sw:sw,bh=hy?ch-sh:sh;
      const int scale=1<<l,step=max(1,rnd(I(q)*(b==2?6:5),4*scale));
      LiftBand parent{};
      if (l+1<count) {
        const int px=(sw+1)/2,py=(sh+1)/2;
        parent={hx?px:0,hy?py:0,hx?sw-px:px,hy?sh-py:py,l+1,b};
      }
      const auto coarse=[&](int i,int j) {
        return parent.w && parent.h && a[size_t(parent.y+min(j/2,parent.h-1))*w+parent.x+min(i/2,parent.w-1)]!=0;
      };
      const int klass=3*l+b;
      for (int y0=0;y0<bh;y0+=4) for (int x0=0;x0<bw;x0+=4) {
        const int a0=(oy+y0)*w+ox+x0,nx=min(4,bw-x0),ny=min(4,bh-y0);
        const bool ref=coarse(x0+nx/2,y0+ny/2);
        const int prior=int(x0 && a[a0-1])+int(y0 && a[a0-w]);
        int nz=0;
        if (encode) for (int j=0;j<ny;++j) for (int i=0;i<nx;++i) {
          const int at=a0+j*w+i;
          a[at]=rnd(a[at],step); nz+=a[at]!=0;
        }
        if (!ac.bit(6*klass+3*int(ref)+prior,nz!=0)) {
          for (int j=0;j<ny;++j) fill_n(a.data()+a0+j*w,nx,0);
          continue;
        }
        int any=0;
        for (int j=0;j<ny;++j) for (int i=0;i<nx;++i) {
          const int at=a0+j*w+i,lv=encode?a[at]:0;
          const int left=x0+i?a[at-1]:0,up=y0+j?a[at-w]:0;
          const int near=int(left!=0)+int(up!=0);
          const int c=6*klass+3*int(coarse(x0+i,y0+j))+near;
          if ((j+1==ny && i+1==nx && !any) || ac.bit(96+c,lv!=0)) {
            const int bctx=(3*klass+near)*8;
            const int p=clampi((left>0)-(left<0)+(up>0)-(up<0),-2,2);
            a[at]=magnitude(224+bctx,abs(lv),lv<0,608+klass*5+2+p);
            ++any;
          } else a[at]=0;
        }
      }
    }
  }
  // Only after context decoding: parent values above are the coded magnitudes.
  for (int j=0;j<lh;++j) for (int i=0;i<lw;++i) a[size_t(j)*w+i]*=dcStep;
  for (int l=0;l<count;++l) {
    const int cw=sizes[l].w,ch=sizes[l].h,sw=(cw+1)/2,sh=(ch+1)/2;
    for (int j=0;j<ch;++j) for (int i=0;i<cw;++i) {
      if (i<sw && j<sh) continue;
      const int step=max(1,rnd(I(q)*(i>=sw && j>=sh?6:5),4*(1<<l)));
      a[size_t(j)*w+i]*=step;
    }
  }
}
static bool waveTile(const V& v) { return v.size()>=6 && !memcmp(v.data(),"IWT1",4); }
static int lumaTileQ(const V& v) {return waveTile(v)?int(getLE(v,4,2)):readHeader(v).q;}
static V liftTile(int w,int h,int q,const uint8_t* source,int stride,V& raw,const V& coded={}) {
  ck(q>=1 && q<=512 && min(w,h)>=1);
  const bool encode=source!=nullptr;
  const auto sizes=liftSizes(w,h);
  vector<int> samples(size_t(w)*h);
  if (encode) {
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) samples[size_t(y)*w+x]=readSample(source,y*stride+x)-512;
    liftTransform(samples,w,sizes,false);
  }
  AC rc(encode,encode?V{}:V(coded.begin()+6,coded.end()),1408);
  liftSymbols(samples,w,h,q,rc,sizes);
  liftTransform(samples,w,sizes,true);
  raw.resize(size_t(w)*h*2);
  for (size_t i=0;i<samples.size();++i) {
    const int x=clampi(samples[i]+512,0,1023);
    raw[2*i]=uint8_t(x);raw[2*i+1]=uint8_t(x>>8);
  }
  V packet;
  if (encode) {
    rc.flushEnc();
    packet={'I','W','T','1'}; putLE(packet,q,2); append(packet,rc.b);
  }
  return packet;
}
