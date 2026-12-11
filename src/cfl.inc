// ICF1 carries two signed Q3 gains per chroma tile followed by a complete IC3S.
// The high-pass uses only the unfiltered, decoded luma of that IC3S frame.
static int lineOption(const char* name, int initial, int low, int high) {
  const char* text=getenv(name);
  if (!text) return initial;
  int value=stoi(text);
  ck(value>=low && value<=high);
  return value;
}

static int signedRound(int value, int shift) {
  int mag=(abs(value)+(1<<(shift-1)))>>shift;
  return value<0 ? -mag : mag;
}

static void cflPlanes(const uint8_t* yrec, uint8_t* chroma, int w, int h,
                      int side, V& gains, int q, const uint8_t* original=nullptr) {
  const int cw=(w+1)/2, ch=(h+1)/2, nx=(cw+side-1)/side;
  const size_t count=size_t(nx)*((ch+side-1)/side);
  if (original) gains.assign(2*count,0);
  ck(gains.size()==2*count);
  std::vector<int16_t> luma(size_t(cw)*ch);
  for (int j=0; j<ch; ++j) {
    const auto* top=yrec+size_t(4)*j*w;
    const auto* bottom=yrec+size_t(2)*min(2*j+1,h-1)*w;
    for (int i=0; i<cw; ++i) {
      int a=2*i,b=min(a+1,w-1);
      luma[size_t(j)*cw+i]=(readSample(top,a)+readSample(top,b)+readSample(bottom,a)+readSample(bottom,b)+2)/4;
    }
  }
  for (int y=0; y<ch; y+=side) for (int x=0; x<cw; x+=side) {
    const int bw=min(side,cw-x),bh=min(side,ch-y);
    const size_t tile=size_t(y/side)*nx+x/side;
    int detail[32*32];
    for (int j=0; j<bh; ++j) for (int i=0; i<bw; ++i) {
      const int yy=y+j,xx=x+i;
      const auto at=[&](int a,int b){return luma[size_t(b)*cw+a];};
      const int avg=(at(max(0,xx-2),yy)+at(min(cw-1,xx+2),yy)+
                     at(xx,max(0,yy-2))+at(xx,min(ch-1,yy+2))+2)/4;
      detail[j*bw+i]=at(xx,yy)-avg;
    }
    for (int k=0; k<2; ++k) {
      auto* plane=chroma+size_t(2)*cw*ch*k;
      auto& code=gains[2*tile+k];
      if (original) {
        int64_t cov=0,var=0;
        const auto* ref=original+size_t(2)*cw*ch*k;
        for (int j=0; j<bh; ++j) for (int i=0; i<bw; ++i) {
          const int yy=y+j,xx=x+i;
          const auto at=[&](int a,int b){return readSample(ref+size_t(2)*b*cw,a);};
          const int smooth=(at(max(0,xx-2),yy)+at(min(cw-1,xx+2),yy)+
                            at(xx,max(0,yy-2))+at(xx,min(ch-1,yy+2))+2)/4;
          int f=detail[j*bw+i];
          cov+=f*(at(xx,yy)-smooth);
          var+=f*f;
        }
        int a=var ? clamp(int(std::lround(8.*cov/var)),-12,12) : 0;
        if (16*a*cov-int64_t(a)*a*var<64LL*q*q) a=0;
        code=uint8_t(a);
      }
      int alpha=code<128 ? code : int(code)-256;
      ck(abs(alpha)<=12);
      if (!alpha) continue;
      for (int j=0; j<bh; ++j) for (int i=0; i<bw; ++i) {
        uint8_t* p=plane+2*(size_t(y+j)*cw+x+i);
        int delta=signedRound(alpha*detail[j*bw+i],3);
        int v=clamp(readSample(p,0)+(original ? -delta : delta),0,1023);
        p[0]=uint8_t(v); p[1]=uint8_t(v>>8);
      }
    }
  }
}

static V packCfl(const V& inner, const V& gains, int side) {
  V out{'I','C','F','1',uint8_t(side),0,0,0};
  putLE(out,0,4);
  putLE(out,0,4);
  uLongf n=compressBound(uLong(gains.size()));
  out.resize(16+n);
  ck(compress2(out.data()+16,&n,gains.data(),uLong(gains.size()),1)==Z_OK);
  out.resize(16+n);
  for (int i=0; i<4; ++i) out[8+i]=uint8_t(n>>(8*i));
  append(out,inner);
  uint32_t crc=~crc32part(crc32part(~0u,out,0,12),out,16,out.size());
  for (int i=0; i<4; ++i) out[12+i]=uint8_t(crc>>(8*i));
  return out;
}

static V unpackCfl(const V& blob, V& gains, int& side) {
  ck(blob.size()>=16+envelope && !memcmp(blob.data(),"ICF1",4));
  side=blob[4];
  ck((side==16 || side==32) && !blob[5] && !blob[6] && !blob[7]);
  const size_t n=getLE(blob,8,4);
  ck(n && n<=blob.size()-16-envelope &&
     getLE(blob,12,4)==~crc32part(crc32part(~0u,blob,0,12),blob,16,blob.size()));
  const size_t start=16+n;
  ck(!memcmp(blob.data()+start,"IC3S",4));
  const int w=int(getLE(blob,start+8,2)), h=int(getLE(blob,start+10,2));
  pictureSize(w,h);
  uLongf size=2*((((w+1)/2+side-1)/side)*(((h+1)/2+side-1)/side));
  gains.resize(size);
  uLong used=uLong(n);
  ck(uncompress2(gains.data(),&size,blob.data()+16,&used)==Z_OK && size==gains.size() && used==n);
  return V(blob.begin()+start,blob.end());
}
