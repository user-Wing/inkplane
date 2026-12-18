#pragma once
#include "pipe_math.hpp"
#ifdef __CUDACC__
#define WB __forceinline__ __device__
#else
#define WB inline
#endif
namespace pipe2 {
constexpr int cells64=60*33,planeWide=1536,vectorWide=72;
struct Matrices {
 int fwd[1344],inv[1344];
 unsigned char weights[planeWide];
};
struct Meta {
 int sum[4],axis[vectorWide];
 unsigned rd[4];
};
struct WideBank {
 Meta meta[cells64];
 short ac[cells64*512];
 int partial[cells64*512];
 short big[cells64*1024];
 int rows[cells64*1024];
 WB int index(int b,int off)const{return b*512+(off?off-1024:0);}
 WB const short* quantized(int b,int off)const{
   return off==256?big+1024*b:ac+index(b,off);
 }
 WB const int* inverse(int b,int off)const{
   return off==256?rows+1024*b:partial+index(b,off);
 }
 WB void writeAC(int b,int off,int i,short value){
   if(off==256)big[1024*b+i]=value;else ac[index(b,off)+i]=value;
 }
 WB void writeInverse(int b,int off,int i,int value){
   if(off==256)rows[1024*b+i]=value;else partial[index(b,off)+i]=value;
 }
};
struct Shape {
 int m,x,y,w,h,sx,sy,n,off,vec,den;
 const int *f,*g,*u,*v;
 const unsigned char* weight;
 WB Shape(const Matrices& t,int i,int b):
  m(i),x((b%60)*64),y((b/60)*64),w(i==1?32:i==2?8:16),h(i==1?32:i==3?8:16),
  sx(64/w),sy(64/h),n(w*h),off(i==0?0:i==1?256:i==2?1280:1408),vec(i==0?0:i==1?16:i==2?48:64),
  den(i>=2?5792:i==0?4096:2048) {
   int a=w==32?320:w==16?64:0,c=h==32?320:h==16?64:0;
   f=t.fwd+a;g=t.fwd+c;u=t.inv+a;v=t.inv+c;weight=t.weights+off;
  }
 WB int step(int id,int q)const{
  int a=large(1,(q*int(weight[id])+16)>>5);
  return large(1,(a*1280+den/2)/den);
 }
 WB int average(const Pixel* tile,int i)const{
  const Pixel* a=tile+i%w*sx+(i/w)*sy*W;
  int s=0;
  for(int j=0;j<sy;++j)for(int k=0;k<sx;++k)s+=a[j*W+k];
  return (s+sx*sy/2)/(sx*sy);
 }
 WB int row(const int* a,int id)const{
  const auto p=f+(id%w)*w,r=a+(id/w)*w;int z=0;
  for(int i=0;i<w;++i)z+=p[i]*r[i];return z;
 }
 WB int col(const int* a,int id)const{
  auto p=g+(id/w)*h;int z=0;
  for(int i=0;i<h;++i)z+=p[i]*a[i*w+id%w];return z;
 }
 WB int inverseV(const int* a,int id)const{
  auto p=v+(id/w)*h;int z=0;
  for(int i=0;i<h;++i)z+=p[i]*a[i*w+id%w];return z;
 }
 WB int inverseH(const int* a,int id)const{
  const auto p=u+(id%w)*w,r=a+(id/w)*w;int z=0;
  for(int i=1;i<w;++i)z+=p[i]*r[i];return z;
 }
 WB int plane(int z,int fact,int dc)const{
  int val=roundS(z+v[0]*dc,128);
  return roundS(fact+u[0]*val,128);
 }
 WB int sample(const int* a,int x0,int y0)const{
  int xx=x0*2+1-sx,yy=y0*2+1-sy,dx=2*sx,dy=2*sy;
  int i=xx<0?-1:xx/dx,j=yy<0?-1:yy/dy;
  int p=xx-i*dx,q=yy-j*dy;
  int l=large(i,0),r=minI(i+1,w-1),s=large(j,0)*w,t=minI(j+1,h-1)*w;
  return roundS((dy-q)*((dx-p)*a[s+l]+p*a[s+r])+q*((dx-p)*a[t+l]+p*a[t+r]),dx*dy);
 }
};
WB int rateBits(int z){
 int a=mag(z);
 return a?3+(a>1)+(a>2)+(a>4)*2+(a>8)*2+(a>16)*2+(a>32)*2+(a>64)*2:0;
}
WB int estimateDC(const Pixel* raw,int x,int y){
 int s=0;
 if(y)for(int i=0;i<64;++i)s+=raw[i-W];
 if(x)for(int j=0;j<64;++j)s+=raw[j*W-1];
 return x||y?roundS(s,x&&y?128:64):512;
}
WB unsigned rdCost(unsigned sse,unsigned rate,int q){
 return (sse>>4)+unsigned((Wide(rate)*q*q*3)>>8);
}
}
#undef WB
