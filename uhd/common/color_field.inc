  // One shared surface replaces a complete subtree. Otherwise keep the
  // existing prediction, geometry, transforms and residual syntax.
  struct Field {
    int kind=0,x=0,y=0,n=0;
    array<int,6> c{};
  };
  vector<Field> fields;
  ofstream colorAudit;

  int fieldValue(const Field& f,int x,int y) const {
    const int u=(2*(x-f.x)+1-f.n)*256/f.n,v=(2*(y-f.y)+1-f.n)*256/f.n;
    const auto& c=f.c;
    int t=c[0]*256;
    if (f.kind==5) t+=c[1]*((int((*lumaQ3)[size_t(y)*w+x])+4)/8-512);
    else {
      t+=u*c[1]+v*c[2];
      if (f.kind==3) t+=(c[3]*u*u+c[4]*u*v+c[5]*v*v)/256;
      if (f.kind==4) t+=c[3]*abs(u)+c[4]*abs(v);
    }
    return clampi((t+128)/256,0,1023);
  }
  Field fitField(int x,int y,int n,int tools) const {
    Field a{0,x,y,n},best=a;
    if (x+n>w || y+n>h || !tools) return a;
    // Orthogonal moments on a symmetric sampling grid.
    double z=0,sx=0,sy=0,xx=0,xy=0,yy=0,ax=0,ay=0,m2=0,m4=0,ma=0,l=0,ll=0,lz=0;
    int edge=0; double gx=0,gy=0,variation=0;
    for (int j=2;j<n;j+=4) for (int i=2;i<n;i+=4) {
      const size_t p=size_t(y+j)*W+x+i;
      const double u=(2.*i-n)/n,v=(2.*j-n)/n,b=src[p];
      edge=max(edge,max(abs(int(b)-src[p+1]),abs(int(b)-src[p+W])));
      double dx=src[p+1]-b,dy=src[p+W]-b;
      gx+=dx;gy+=dy;variation+=abs(dx)+abs(dy);
      z+=b;sx+=b*u;sy+=b*v;xx+=b*u*u;xy+=b*u*v;yy+=b*v*v;
      ax+=b*abs(u);ay+=b*abs(v);m2+=u*u;m4+=u*u*u*u;ma+=abs(u);
      if (lumaQ3) {
        double r=(*lumaQ3)[size_t(y+j)*w+x+i]/8.-512;
        l+=r;ll+=r*r;lz+=r*b;
      }
    }
    const int peak=clampi((q+4)/5,2,18);
    if (edge>peak*2 && !lumaQ3) return best;
    const int count=n*n/16;
    const double mean=z/count,rms=min(3.5,0.42+q*.056);
    const bool coherent=abs(gx)+abs(gy)>=variation*.65;
    double cost=rms*rms*n*n;
    for (int k=1;k<=5;++k) {
      if (!(tools&(1<<(k-1)))) continue;
      a.kind=k;a.c={};auto& c=a.c;
      double dc=mean;
      if (k==5) {
        if (!lumaQ3 || ll-l*l/count<count) continue;
        c[1]=int(round(256*(lz-mean*l)/(ll-l*l/count)));
        dc-=l*c[1]/(256.*count);
      } else if (k>=2) {
        c[1]=int(round(sx/m2));c[2]=int(round(sy/m2));
        if (k==3) {
          c[3]=int(round((xx-m2*mean)/(m4-m2*m2/count)));
          c[4]=int(round(xy*count/(m2*m2)));
          c[5]=int(round((yy-m2*mean)/(m4-m2*m2/count)));
          dc-=(c[3]+c[5])*m2/count;
        } else if (k==4) {
          c[3]=int(round((ax-ma*mean)/(m2-ma*ma/count)));
          c[4]=int(round((ay-ma*mean)/(m2-ma*ma/count)));
          dc-=(c[3]+c[4])*ma/count;
        }
      }
      c[0]=int(round(dc));
      if (c[0]<0 || c[0]>1023 || any_of(c.begin()+1,c.end(),[](int r){return abs(r)>511;})) continue;
      const int bits[]={0,10,30,60,50,20};
      double err=bits[k]*rms*rms*(coherent ? 4 : 8);
      for (int j=y;j<y+n && err<cost;++j) for (int i=x;i<x+n;++i) {
        int d=src[size_t(j)*W+i]-fieldValue(a,i,j);
        if (abs(d)>peak) {err=cost;break;}
        err+=d*d;
      }
      if (err<cost) {cost=err;best=a;}
    }
    return best;
  }
  void startField() {
    fields.resize(size_t(W/64)*(H/64));
    int tools=31,limit=256;
    if (enc) {
      if (const char* p=getenv("INK_FIELD_MASK")) tools=atoi(p);
      if (const char* p=getenv("INK_FIELD_LIMIT")) limit=atoi(p);
    }
    const int cx=NCTX_R18+128;
    io.bucket=B_GEOM;
    NtPhaseScope phase(io.ntTrace,ntField);
    Field last;
    auto node=[&](auto&& self,int x,int y,int n)->void {
      if (x>=w || y>=h) return;
      const size_t start=io.pos;
      if (x+n<=w && y+n<=h) {
        Field a=enc && n<=limit ? fitField(x,y,n,tools) : Field{0,x,y,n};
        if (io.bit(cx+n/64,a.kind!=0)) {
          const bool reuse=last.kind && io.bit(cx+5,a.kind==last.kind && a.c==last.c);
          if (reuse) {a.kind=last.kind;a.c=last.c;}
          else {
            a.kind=1+io.fixed(cx+6,3,max(0,a.kind-1));
            ck(a.kind<=5 && (a.kind!=5 || lumaQ3));
            const int count[]={0,1,3,6,5,2};
            int dc=last.kind ? last.c[0] : 512;
            for (int j=0;j<count[a.kind];++j) {
              int pred=j ? 0 : dc;
              int d=a.c[j]-pred;
              int code=1+2*abs(d)-(d<0);
              int depth=0,base=cx+10+11*(j==0?0:j<=2?1:2);
              while (depth<10 && io.bit(base+depth,code>=(2<<depth))) ++depth;
              int v=(1<<depth)+io.fixed(cx+44,depth,code)-1;
              a.c[j]=pred+((v&1)?-(v+1)/2:v/2);
              ck(j ? abs(a.c[j])<=511 : a.c[j]>=0 && a.c[j]<=1023);
            }

          }
          last=a;
          if (colorAudit.is_open()) colorAudit<<x<<','<<y<<','<<n<<','<<a.kind<<','<<io.pos-start<<','<<reuse<<'\n';
          for(int j=y;j<y+n;j+=64) for(int i=x;i<x+n;i+=64) fields[(j/64)*(W/64)+i/64]=a;
          return;
        }
        if (colorAudit.is_open()) colorAudit<<x<<','<<y<<','<<n<<",-1,"<<io.pos-start<<",0\n";
      }
      if (n>64) for (int j=0;j<n;j+=n/2) for(int i=0;i<n;i+=n/2) self(self,x+i,y+j,n/2);
    };
    for(int y=0;y<h;y+=256) for(int x=0;x<w;x+=256) node(node,x,y,256);
  }
  bool emitField(int x,int y) {
    const Field& a=fields[(y/64)*(W/64)+x/64];
    if (!a.kind) return false;
    for(int j=y;j<y+64;++j) for(int i=x;i<x+64;++i) rec[size_t(j)*W+i]=fieldValue(a,i,j);
    leafHistory(x,y,64,64,M_DC);
    return true;
  }
