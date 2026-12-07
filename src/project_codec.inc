// IPF1 uses a fixed 4x4 full-input analysis bank and additive synthesis.
#include "projection.inc"

static int projectRound(int value, int step) {
  return value<0 ? -((-value+step/2)/step) : (value+step/2)/step;
}
static int projectChannels(int q) {
  return q<=24 ? 16 : q<=64 ? 14 : q<=128 ? 10 : 6;
}
static int projectPredict(const std::vector<int>& v, int i, int width) {
  if (i<width) return i ? v[i-1] : 0;
  if (i%width==0) return v[i-width];
  const int a=v[i-1], b=v[i-width], c=v[i-width-1];
  return std::clamp(a+b-c,std::min(a,b),std::max(a,b));
}
static V projectFrame(int w,int h,int q,const V& input,bool encode) {
  const size_t bytes=pictureSize(w,h);
  ck(q>=1 && q<=512);
  const int channels=projectChannels(q);
  V result, coded;
  if (encode) {
    ck(input.size()==bytes);
    result={'I','P','F','1'};
    putLE(result,w,2); putLE(result,h,2); putLE(result,q,2);
    putLE(result,0,4); putLE(result,0,4);
  } else {
    ck(input.size()>18 && getLE(input,14,4)==~crc32part(crc32part(~0u,input,0,14),input,18,input.size()));
    const size_t maxSymbols=size_t(channels)*(((w+3)/4)*((h+3)/4)+2*((w+7)/8)*((h+7)/8));
    uLongf size=getLE(input,10,4);
    ck(size>=maxSymbols && size<=2*maxSymbols);
    coded.resize(size);
    uLong used=uLong(input.size()-18);
    ck(uncompress2(coded.data(),&size,input.data()+18,&used)==Z_OK &&
       size==coded.size() && used==input.size()-18);
    result.resize(bytes);
  }
  size_t offset=0,pos=0;
  for (int p=0;p<3;++p) {
    const int pw=p ? (w+1)/2:w, ph=p ? (h+1)/2:h;
    const int cols=(pw+3)/4, rows=(ph+3)/4, count=cols*rows;
    const auto& bank=projection[int(p!=0)];
    std::vector<short> latents(size_t(channels)*count);
    for (int i=0;encode && i<count;++i) {
      int src[16];
      for(int j=0;j<16;++j) {
        int x=std::min(pw-1,(i%cols)*4+j%4),y=std::min(ph-1,(i/cols)*4+j/4);
        const int v=readSample(input.data()+offset+size_t(y)*pw*2,x);
        ck(v<=1023); src[j]=v-512;
      }
      for(int k=0;k<channels;++k) {
        int sum=0;
        for(int j=0;j<16;++j) sum+=src[j]*bank[0][k][j];
        latents[size_t(k)*count+i]=short(projectRound(sum,4096*q));
      }
    }
    std::vector<int> history(count);
    for(int k=0;k<channels;++k) for(int i=0;i<count;++i) {
      const int pred=projectPredict(history,i,cols);
      auto& v=latents[size_t(k)*count+i];
      if(encode) {
        int d=int(v)-pred;
        unsigned u=d<0 ? unsigned(-2*d-1) : unsigned(2*d);
        ck(u<16384);
        if(u>=128) coded.push_back(uint8_t(128|(u&127)));
        coded.push_back(uint8_t(u>=128 ? u>>7:u));
      } else {
        ck(pos<coded.size()); unsigned u=coded[pos++];
        if(u>=128) {
          ck(pos<coded.size() && coded[pos]>0 && coded[pos]<128);
          u=(u&127)|(unsigned(coded[pos++])<<7);
        }
        const int value=pred+((u&1) ? -int(u/2)-1 : int(u/2));
        ck(std::abs(value)*q<=2500+q/2); v=short(value);
      }
      history[i]=v;
    }
    if(!encode) for(int i=0;i<count;++i) for(int j=0;j<16;++j) {
      const int x=(i%cols)*4+j%4, y=(i/cols)*4+j/4;
      if(x>=pw || y>=ph) continue;
      int sum=0;
      for(int k=0;k<channels;++k) sum+=int(latents[size_t(k)*count+i])*q*bank[1][k][j];
      const int v=std::clamp(512+projectRound(sum,4096),0,1023);
      const size_t off=offset+2*(size_t(y)*pw+x);
      result[off]=uint8_t(v); result[off+1]=uint8_t(v>>8);
    }
    offset+=2*size_t(pw)*ph;
  }
  if(encode) {
    for(int i=0;i<4;++i) result[10+i]=uint8_t(coded.size()>>(8*i));
    uLongf size=compressBound(uLong(coded.size())); result.resize(18+size);
    ck(compress2(result.data()+18,&size,coded.data(),uLong(coded.size()),1)==Z_OK);
    result.resize(18+size);
    const uint32_t crc=~crc32part(crc32part(~0u,result,0,14),result,18,result.size());
    for(int i=0;i<4;++i) result[14+i]=uint8_t(crc>>(8*i));
  } else ck(pos==coded.size());
  return result;
}
