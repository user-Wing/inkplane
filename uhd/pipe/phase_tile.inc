// IPP2: 4K 4:2:0 only. Store the common phase of a repeating screen pattern.
// Cell dimensions are multiples of the luma period. The two chroma grids have
// half that period. The residual is centred at 512 for the existing codec.
struct PhaseTile {
  int period=0,group=0;
  V fields;
  void detect(const uint8_t* src,int how){
    if(!how)return;
    auto y=reinterpret_cast<const uint16_t*>(src);
    int c[13]{};
    for(int j=0;j<2160-12;j+=13)for(int i=0;i<3840-12;i+=13){
      const auto* a=y+3840*j+i;
      for(int d:{1,2,4,6,8,10,12})c[d]+=abs(a[0]-a[d])+abs(a[0]-a[d*3840]);
    }
    if(c[1]<900000)return;
    int best=1;
    for(int d:{2,4,6,8,10,12})if(c[d]<c[best])best=d;
    if(c[best]*3>=c[1])return;
    period=best;group=how==1?0:how==2?32:how==3?16:8;
  }
  size_t length()const{
    int w=group?period*group:3840,h=group?w:2160;
    return size_t((3840+w-1)/w)*((2160+h-1)/h)*period*period*3;
  }
  void apply(V& pixels,bool inverse){
    ck(pixels.size()==24883200 && period>=2 && period<=12 && !(period&1));
    if(!inverse)fields.resize(length());
    ck(fields.size()==length());
    unsigned at=0;
    auto* p=reinterpret_cast<uint16_t*>(pixels.data());
    for(int plane=0;plane<3;++plane){
      int n=period>>int(plane!=0),w=plane?1920:3840,h=plane?1080:2160;
      int dx=group?group*n:w,dy=group?group*n:h;
      for(int y=0;y<h;y+=dy)for(int x=0;x<w;x+=dx){
        int sy=min(h-y,dy),sx=min(w-x,dx),count=(sx/n)*(sy/n);
        int avg[144]{};
        if(!inverse){
          for(int j=0;j<sy;++j){
            auto* z=p+(y+j)*w+x;auto* m=avg+(j%n)*n;
            for(int i=0;i<sx;i+=n)for(int k=0;k<n;++k){ck(z[i+k]<=1023);m[k]+=z[i+k];}
          }
        }
        for(int i=0;i<n*n;++i){
          if(!inverse){
            int m=(avg[i]+count/2)/count;
            fields[at]=uint8_t(m);fields[at+1]=uint8_t(m>>8);
          }
          int m=fields[at]+256*fields[at+1];ck(m<=1023);at+=2;
          avg[i]=inverse?m-512:512-m;
        }
        for(int j=0;j<sy;++j){
          auto* z=p+(y+j)*w+x;auto* m=avg+(j%n)*n;
          for(int i=0;i<sx;i+=n)for(int k=0;k<n;++k)
            z[i+k]=uint16_t(clamp(z[i+k]+m[k],0,1023));
        }
      }
      p+=w*h;
    }
    ck(at==fields.size());
  }
  void pack(V& body)const{
    V v{'I','P','P','2',uint8_t(period),uint8_t(group)};
    v.insert(v.end(),fields.begin(),fields.end());
    v.insert(v.end(),body.begin(),body.end());
    body.swap(v);
  }
  void read(const V& src,V& out){
    period=src[4];group=src[5];
    ck(!(period&1)&&period>=2&&period<=12&&(!group||group==8||group==16||group==32));
    size_t start=6+length();
    ck(src.size()>start+4&&!memcmp(src.data()+start,"ICR",3)&&
       (src[start+3]=='T'||src[start+3]=='K'||src[start+3]=='J'));
    fields.assign(src.begin()+6,src.begin()+start);
    out.assign(src.begin()+start,src.end());
  }
};
