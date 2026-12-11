// Extra restoration banks and two bits per 128x128 unit. Four neighboring
// banks interpolate only in a short transition zone, avoiding unit seams.
using YBank=FilterTable::value_type;
constexpr int ruSize=128,ruBlend=8;
struct RUInfo { YBank soft{},detail{}; V map; };
static V packRU(const V& core,const RUInfo& r) {
  V out{'I','R','U','1'}; putLE(out,uint32_t(128+r.map.size()),4);
  for (const auto* bank:{&r.soft,&r.detail}) for (const auto& row:*bank)
    for (int c:row) putLE(out,uint16_t(c),2);
  append(out,r.map); append(out,core); return out;
}
static V readRU(const V& data,RUInfo& r) {
  ck(data.size()>=8);
  const size_t n=getLE(data,4,4);
  ck(n>=128 && n<=data.size()-8);
  size_t at=8;
  for (auto* bank:{&r.soft,&r.detail}) for (auto& row:*bank) for (int& c:row) {
    const int g=int(getLE(data,at,2)); at+=2;
    c=g<32768?g:g-65536;
    ck(abs(c)<=192);
  }
  r.map.assign(data.begin()+at,data.begin()+8+n);
  return V(data.begin()+8+n,data.end());
}
static int ruDot(const int* f,const YBank& t,int k) {
  int p=0; for (int i=0;i<8;++i) p+=f[i]*t[k][i];
  return p;
}
static int ruDiff(const YBank* const* bank,int ix,const int* taps,int k,int off,int low,int high) {
  return ix==3 ? 0 : clamp(rnd(ruDot(taps,*bank[ix],k),128),low-off,high-off);
}
static RUInfo fitRU(const V& raw,const uint8_t* source,int w,int h,const YBank& base,int q,int fw,const YBank* legacy=nullptr) {
  const int nx=(w+ruSize-1)/ruSize,ny=(h+ruSize-1)/ruSize;
  vector<uint8_t> gate(nx*ny);
  for (int uy=0;uy<ny;++uy) for (int ux=0;ux<nx;++ux) {
    int strong=0,texture=0,n=0;
    for (int y=uy*ruSize+1;y<min(h-1,(uy+1)*ruSize);y+=4) for (int x=ux*ruSize+1;x<min(w-1,(ux+1)*ruSize);x+=4) {
      const auto at=[&](int u,int v) {return readSample(source,(y+v)*w+x+u);};
      const int p=at(0,0),a=at(-1,0)-p,b=at(1,0)-p,c=at(0,-1)-p,d=at(0,1)-p;
      strong+=max({abs(a),abs(b),abs(c),abs(d)})>=48;
      texture+=abs(a+b)+abs(c+d)>28; ++n;
    }
    gate[uy*nx+ux]=!n || (strong*14<n && texture*4<n) ? 0 : 1;
  }
  FilterTable a{},b{};
  fitOrientedY(raw,source,w,h,a,fw,&gate,0);
  fitOrientedY(raw,source,w,h,b,min(128,fw+32),&gate,1);
  RUInfo r{legacy?*legacy:a[0],b[0],V((nx*ny+3)/4,0)};
  const YBank* const banks[]={&base,&r.soft,&r.detail};
  // Held-out phases relative to fitting stride. A true reconstructed sample
  // cost uses both native error and the error of its along-row two-pixel mean.
  for (int uy=0;uy<ny;++uy) for (int ux=0;ux<nx;++ux) {
    const int xe=min(w,(ux+1)*ruSize),ye=min(h,(uy+1)*ruSize);
    I err[4]{0,I(q)*q/64,I(q)*q/64,I(q)*q/64};
    for (int y=uy*ruSize+1;y<ye;y+=3) {
      const auto* s=source+2*size_t(w)*y;
      const OrientedRow row(raw.data(),w,h,y);
      for (int x=ux*ruSize+2;x+1<xe;x+=4) {
        int p[8],qv[8],lo,hi,lo2,hi2;
        const int k=row.tap(x,p,lo,hi), m=row.tap(x+1,qv,lo2,hi2);
        const int a=readSample(row.row.c,x),b=readSample(row.row.c,x+1);
        const int da=a-readSample(s,x),db=b-readSample(s,x+1);
        const int protect=abs((b-a)-(db-da))>=48 ? 2 : 0;
        int lp[8],lq[8],lk=0,lm=0;
        if (legacy) { lk=row.row.taps(x,lp); lm=row.row.taps(x+1,lq); }
        for (int j=0;j<4;++j) {
          const I u=da+ruDiff(banks,j,legacy&&j==1?lp:p,legacy&&j==1?lk:k,a,lo,hi);
          const I v=db+ruDiff(banks,j,legacy&&j==1?lq:qv,legacy&&j==1?lm:m,b,lo2,hi2);
          err[j]+=4*(u*u+v*v)+(u+v)*(u+v)+protect*(v-u)*(v-u);
        }
      }
    }
    const int i=uy*nx+ux,v=int(min_element(err,err+4)-err);
    r.map[i/4]|=uint8_t(v<<(2*(i%4)));
  }
  return r;
}
static V applyRU(const V& raw,int w,int h,const FilterTable& t,const RUInfo& r,bool legacy=false) {
  const int nx=(w+ruSize-1)/ruSize,ny=(h+ruSize-1)/ruSize;
  ck(r.map.size()==size_t((nx*ny+3)/4));
  const YBank* const banks[]={&t[0],&r.soft,&r.detail};
  struct Mix {int i,j,a,b;};
  const auto mix=[](int p,int n) -> Mix {
    const int i=p/ruSize,j=p%ruSize;
    if (j<ruBlend && i>0) return {i-1,i,ruBlend-j,ruBlend+j};
    if (j>=ruSize-ruBlend && i+1<n) return {i,i+1,ruSize+ruBlend-j,j-(ruSize-ruBlend)};
    return {i,i,2*ruBlend,0};
  };
  const auto mode=[&](int x,int y) {const int i=y*nx+x; return (r.map[i/4]>>(2*(i%4)))&3;};
  vector<Mix> xm(w); for (int x=0;x<w;++x) xm[x]=mix(x,nx);
  V out=applyFilter(raw,w,h,t);
  for (int y=0;y<h;++y) {
    const Mix a=mix(y,ny);
    const OrientedRow row(raw.data(),w,h,y);
    auto* z=out.data()+2*size_t(y)*w;
    for (int x=0;x<w;++x) {
      const Mix b=xm[x]; const int u=mode(b.i,a.i),v=mode(b.j,a.i),s=mode(b.i,a.j),m=mode(b.j,a.j);
      int f[8],lo,hi;
      const int cls=row.tap(x,f,lo,hi),p=readSample(row.row.c,x);
      const auto get=[&](int i) {
        if (i==1 && legacy) {
          int a[8]; const int k=row.row.taps(x,a);
          return ruDiff(banks,i,a,k,p,lo,hi);
        }
        return ruDiff(banks,i,f,cls,p,lo,hi);
      };
      const int f0=get(u),f1=v==u?f0:get(v),f2=s==u?f0:s==v?f1:get(s),f3=m==u?f0:m==v?f1:m==s?f2:get(m);
      const int value=p+rnd((f0*b.a+f1*b.b)*a.a+(f2*b.a+f3*b.b)*a.b,4*ruBlend*ruBlend);
      z[2*x]=uint8_t(value); z[2*x+1]=uint8_t(value>>8);
    }
  }
  return out;
}
