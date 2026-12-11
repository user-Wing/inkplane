  // Region delta-Q (analogous to ALT_Q, not an AVM segment map). At most
  // two adaptive bits per 64x64 SB. Only luma; decoder reads no source stats.
  vector<uint8_t> aqMap;
  int aqMode=0, aqChromaStride=0;
  const uint8_t* aqChroma[2]{};
  int aqUvMean(int plane,int x,int y) const {
    const auto* p=aqChroma[plane]+2*(size_t(y)*aqChromaStride+x);
    const auto* b=p+2*aqChromaStride;
    return (p[0]+256*p[1]+p[2]+256*p[3]+b[0]+256*b[1]+b[2]+256*b[3]+2)/4;
  }
  int aqClass(int x,int y,int base) const {
    const int cw=min(w,x+64),ch=min(h,y+64);
    if (aqMode>=4) {
      // Like AVM variance AQ, measure local subblocks before classifying a
      // region. Neighboring 4x4 means distinguish contours from fine noise.
      int mean[16*16]{}, uv[2][16*16]{}, n=0, noise=0, edge=0, colorEdge=0;
      const int cols=(cw-x)/4, rows=(ch-y)/4;
      for (int j=0;j<rows;++j) for (int i=0;i<cols;++i) {
        int s=0, ss=0;
        for (int v=0;v<4;++v) for (int u=0;u<4;++u) {
          const int z=src[size_t(y+4*j+v)*W+x+4*i+u];
          s+=z; ss+=z*z;
        }
        const int k=j*16+i, m=mean[k]=(s+8)/16;
        const int grad=max(i?abs(m-mean[k-1]):0,j?abs(m-mean[k-16]):0);
        int color=0;
        if (aqMode==5) for (int p=0;p<2;++p) {
          const int z=uv[p][k]=aqUvMean(p,x/2+2*i,y/2+2*j);
          color=max({color,i?abs(z-uv[p][k-1]):0,j?abs(z-uv[p][k-16]):0});
        }
        edge+=grad>=40;
        colorEdge+=color>=16 && (grad>=12 || color>=24);
        noise+=grad<=12 && color<=8 && 16*ss-s*s>=16*16*16;
        ++n;
      }
      if (n && (edge*8>=n || colorEdge*12>=n)) return 1;
      if (n && edge*30<n && colorEdge*32<n && noise*3>=n) return 2;
      return 0;
    }
    int n=0,flat=0,texture=0,coherent=0,sharp=0,dark=0;
    I sum=0,sq=0;
    for (int j=y+1;j+1<ch;j+=2) for (int i=x+1;i+1<cw;i+=2) {
      const size_t k=size_t(j)*W+i;
      const int z=src[k],a=src[k+1]-z,b=src[k+W]-z,c=z-src[k-1],d=z-src[k-W];
      const int g=max({abs(a),abs(b),abs(c),abs(d)});
      const int lap=abs(a-c)+abs(b-d);
      flat+=g<max(5,base/18);
      texture+=lap>max(20,base/4) && g>max(13,base/8);
      coherent+=((abs(a)>2*abs(b) && abs(a)>2*abs(d)) || (abs(b)>2*abs(a) && abs(b)>2*abs(c))) && g>=24;
      sharp+=g>=48;
      dark+=z<192;
      sum+=z;sq+=I(z)*z;++n;
    }
    if (!n) return 0;
    if (aqMode==1) {
      const I variance=n*sq-sum*sum;
      if (flat*4>=3*n && dark*2>=n && variance<I(n)*n*36*36) return 1;
      if (texture*3>n && !(coherent*2>n)) return 2;
    } else if (aqMode==2) {
      if ((coherent*8>=n && sharp*11>=n) || (dark*4>=3*n && flat*5>=4*n)) return 1;
      if ((texture*3>=n && coherent*6<n) || (flat*7>=6*n && sharp*36<=n && dark*3<n)) return 2;
    } else if (aqMode==3) {
      // In very smooth regions (small absolute differences), prevent contours
      // and DC steps. Coarsen unaligned residual near texture and keep sharp
      // dominant contours at nominal Q.
      if (flat*3>=2*n && sharp*20<n) return 1;
      if (texture*4>n && coherent*4<n) return 2;
    }
    return 0;
  }
  int aqSignal(int x,int y,int base) {
    const int cols=W/64,pos=(y/64)*cols+x/64;
    const int l=x?aqMap[pos-1]:0,t=y?aqMap[pos-cols]:0;
    const int g=(l!=0)+(t!=0)+3*int(l && l==t), c=enc ? aqClass(x,y,base) : 0;
    const auto cls=ntTagged(io.ntTrace,ntAq,[&]{
      io.bucket=B_MODE;
      if (!io.bit(CX_R10_AQ+g,c!=0)) return 0;
      return 1+io.bit(CX_R10_AQ+6+g,c==2);
    });
    aqMap[pos]=uint8_t(cls);
    return cls;
  }
  void setAq(int x,int y,int base) {
    const int cls=aqSignal(x,y,base);
    const int a=cls==1 ? 82 : cls==2 ? 124 : 100;
    const int deltaQ=max(1,rnd(I(base)*a,100));
    if (deltaQ!=q) {
      q=deltaQ;
      for (auto& s:quantMatrices) s.clear();
    }
  }
