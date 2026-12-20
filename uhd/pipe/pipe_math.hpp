#pragma once
// Source-only proposal bank. No entropy state or uncommitted reconstruction leaves a tile.
#ifdef __CUDACC__
#define IPL_FN __device__ __forceinline__
#else
#define IPL_FN inline
#endif
namespace pipe2 {
using Pixel=unsigned short;
using Wide=long long;
constexpr int W=3840,H=2160,C=W/8,R=H/8,N=C*R,Modes=24;
constexpr int records=N+N/4+C/4*(R/4)+C/8*(R/8);
struct Stats { int lo,hi,sharp,ridge,xx,yy,xy,hf; };
struct EdgeSeed {short a;signed char slope;unsigned char span;unsigned short low,highAxis;};
struct Pick {
 unsigned char first,second,copy;
 unsigned char cls:3,nearTie:1,win:1,certain:1,split:2;
 unsigned char angle,runner;
 unsigned short span;
};
IPL_FN int offset(int n) { return n==8?0:n==16?N:n==32?N+N/4:N+N/4+C/4*(R/4); }
IPL_FN int slot(int x,int y,int n){return offset(n)+(y/n)*(W/n)+x/n;}
IPL_FN int minI(int a,int b){return a<b?a:b;}
IPL_FN int large(int a,int b){return a>b?a:b;}
IPL_FN int mag(int a){return a<0?-a:a;}
IPL_FN int clip(int a,int n){return a>n?n:a<-n?-n:a;}
IPL_FN int roundS(int a,int n){return a<0?-((-a+n/2)/n):(a+n/2)/n;}
IPL_FN int slope(int d){const int t[9]={0,-3,3,-6,6,-10,10,-16,16};return t[d%9];}
IPL_FN int dist(int id){return id<2?8:id<4?12:24;}
IPL_FN void walsh(int& a,int& b,int& c,int& d){
 int x=a+b,y=a-b,z=c+d,w=c-d;
 a=x+z;b=y+w;c=x-z;d=y-w;
}
IPL_FN void tx(int* t){
 for(int j=0;j<16;j+=4)walsh(t[j],t[j+1],t[j+2],t[j+3]);
 for(int j=0;j<4;++j)walsh(t[j],t[j+4],t[j+8],t[j+12]);
}
IPL_FN int pred(const Pixel* a,int x,int y,int i,int j,int m){
 if(m>=18){
  int id=m-18,d=dist(id);
  return ((id&1)?y:x)>=d?a[j*W+i-((id&1)?W:1)*d]:512;
 }
 if(!x||!y)return 512;
 bool ax=m>=9;
 int u=ax?j:i,v=ax?i:j,z=8*u-slope(m)*(v+1);
 if(z<-8){z=8*v-roundS(64*(u+1),slope(m));ax=!ax;}
 int k=z>>3,t=z&7,stride=ax?W:1;
 const Pixel* e=a-(ax?1:W);
 int len=minI(24,ax?H-y:W-x);
 int l=e[large(-1,minI(len-1,k))*stride],r=e[large(-1,minI(len-1,k+1))*stride];
 return ((8-t)*l+t*r+4)>>3;
}
// Integer 4x4 Walsh trial, quantised inverse and true clipped reconstruction SSE.
// The bit estimate is only for ranking. Final syntax is paid by the causal coder.
IPL_FN unsigned part(const Pixel* a,int x,int y,int m,int k,int q){
 int t[16];int pix[16],pr[16];
 for(int j=0;j<16;++j){
  int u=(j&3)+(k&1)*4,v=(j>>2)+(k>>1)*4;
  pix[j]=a[v*W+u];pr[j]=pred(a,x,y,u,v,m);t[j]=pix[j]-pr[j];
 }
 tx(t);int bits=0,last=0;
 for(int j=0;j<16;++j){
  int b=roundS(t[j],4*q);t[j]=b*(4*q);
  if(b){last=j;bits+=2+(mag(b)>1)+(mag(b)>3)*2+(mag(b)>15)*3;}
 }
 tx(t);int err=0;
 for(int j=0;j<16;++j){
  int d=pix[j]-minI(1023,large(0,pr[j]+roundS(t[j],16)));err+=d*d;
 }
 return unsigned(err)+unsigned(q*q)*(bits+last/2)/6;
}
IPL_FN Stats feature(const Pixel* a,int first=0,int step=1){
 Stats z{1023};
 for(int k=first;k<64;k+=step){
  int v=(k>>3)*W+(k&7),c=a[v];z.lo=minI(z.lo,c);z.hi=large(z.hi,c);
  if(!(k&7)||k<8)continue;
  int u=c-a[v-1],w=c-a[v-W];
  z.xx+=u*u;z.yy+=w*w;z.xy+=u*w;
  z.sharp+=large(mag(u),mag(w))>=20;
  z.ridge+=((k&7)<7&&mag(u)>=15&&u*(c-a[v+1])>=225)||(k<56&&mag(w)>=15&&w*(c-a[v+W])>=225);
  z.hf+=mag(u-a[v-W]+a[v-W-1])>=6;
 }
 return z;
}
IPL_FN unsigned gather(const unsigned* a,int b,int m,int n){
 unsigned z=0;
 for(int j=0;j<n;++j)for(int i=0;i<n;++i)z+=a[(b+j*C+i)*Modes+m];
 return z;
}
// Source-only lower bound on the cost of letting each 8x8 pick
// its direction. Compare with forcing the best parent direction.
IPL_FN unsigned localMinimum(const unsigned* a,int b,int n,int lane) {
 unsigned v=0;
 for (int t=lane;t<n*n;t+=32) {
  const unsigned* cost=a+(b+t/n*C+t%n)*Modes;
  unsigned best=cost[0];
  for (int j=1;j<18;++j) if (cost[j]<best) best=cost[j];
  v+=best;
 }
 return v;
}
IPL_FN void plan(Pick& z,unsigned parent,unsigned child,int active,int n,int q) {
 unsigned bias=n*n*q*q;
 z.angle=(unsigned char)(255ull*(parent-child)/(parent+bias));
 z.runner=(unsigned char)((255*active+n*n/2)/(n*n));
 z.certain=z.angle<24 || z.angle>70;
 z.split=z.angle<24?1:z.angle>70?2:0;
}
IPL_FN Pick rank(const Stats* s,const unsigned* scores,int b,int n){
 int lo=1023,hi=0,sharp=0,ridge=0,hf=0;Wide xx=0,yy=0,xy=0;
 for(int j=0;j<n;++j)for(int i=0;i<n;++i){
  auto z=s[b+j*C+i];lo=minI(lo,z.lo);hi=large(hi,z.hi);sharp+=z.sharp;ridge+=z.ridge;hf+=z.hf;
  xx+=z.xx;yy+=z.yy;xy+=z.xy;
 }
 // Scale before squaring to bound arithmetic even on a 10-bit checkerboard.
 xx>>=9;yy>>=9;xy>>=9;
 bool directional=(xx-yy)*(xx-yy)+4*xy*xy>9*(xx+yy)*(xx+yy)/25;
 int a=0,c=9,f=18;
 for(int j=1;j<9;++j){
  if(scores[j]<scores[a])a=j;
  if(scores[9+j]<scores[c])c=9+j;
  if(j<6&&scores[18+j]<scores[f])f=18+j;
 }
 if(scores[c]<scores[a]){int k=a;a=c;c=k;}
 Pick p{};p.first=a;p.second=c;p.copy=f-18;p.win=Wide(scores[f])*16<Wide(scores[a])*13;
 p.span=hi-lo;p.nearTie=Wide(scores[c])*16<=Wide(scores[a])*17;
 p.cls=p.span<7?0:sharp*16<n*n&&hf*32<n*n*49?1:ridge*16>=n*n?3:directional?2:4;
 return p;
}
// Candidate only. Both axes and 11 directions use the original reference
// lines. The accepted angular code is evaluated with reconstructed edges.
IPL_FN int project(const Pixel* a,int x,int y,int n,int ax,int sl,int u,int v){
 int z=8*u-sl*(v+1);
 if(z<-8){ax^=1;z=8*v-roundS(64*(u+1),sl);}
 int k=z>>3,f=z&7;
 const auto* line=a-(ax?1:W);int d=ax?W:1,lim=minI(n,ax?H-y:W-x)-1;
 return ((8-f)*line[d*large(-1,minI(k,lim))]+f*line[d*large(-1,minI(k+1,lim))]+4)>>3;
}
IPL_FN unsigned mixSse(const Pixel* src,int b,int n,int m){
 int x=b%C*8,y=b/C*8;
 if(!x||!y)return ~0u;
 const Pixel* a=src+y*W+x;
 const int slopes[]={-16,-12,-8,-5,-2,0,2,5,8,12,16};
 int axis=m/11,sl=slopes[m%11],step=n>=16?4:2;
 unsigned error=0;
 for(int j=0;j<n;j+=step)for(int i=0;i<n;i+=step){
  int u=axis?j:i,v=axis?i:j;
  int main=project(a,x,y,n,axis,sl,u,v);
  int second=project(a,x,y,n,axis^1,minI(sl,0),v,u);
  int w=minI(18,large(2,roundS(24*(v+1),u+v+2)));
  int z=((32-w)*main+w*second+16)>>5;
  int delta=int(a[j*W+i])-z;
  error+=delta*delta;
 }
 return error;
}
IPL_FN void chooseMix(Pick& p,const unsigned* score){
 int a=0,b=1;
 if(score[a]>score[b]){a=1;b=0;}
 for(int k=2;k<22;++k){
  if(score[k]<score[a]){b=a;a=k;}
  else if(score[k]<score[b])b=k;
 }
 if(score[a]!=~0u){
  p.angle=1+a;
  p.runner=1+b;
  p.certain=Wide(score[a])*16<Wide(score[b])*15;
 }
}

// One warp compares a whole block and four child blocks. Each lane evaluates
// one 4x4 quarter with its own reference origin and the same sample grid.
// The AC cost and inverse clipping apply only to partition proposals.
IPL_FN unsigned quadCost(const Pixel* a,int b,int n,int q,Pick p,int lane){
 int x=(b%C)*8,y=(b/C)*8;
 int k=lane&3,m=(lane>>2)&3;
 bool child=lane>=16;
 int step=n/8,dx=(k&1)*4*step,dy=(k>>1)*4*step;
 if(child){x+=dx;y+=dy;dx=dy=0;}
 a+=y*W+x;
 int t[16],v[16],r[16];
 int dir=m==0?p.first:m==1?p.second:m==2?0:9;
 for(int j=0;j<16;++j){
  int u=dx+(j&3)*step+step/2,w=dy+(j>>2)*step+step/2;
  v[j]=a[w*W+u];r[j]=pred(a,x,y,u,w,dir);t[j]=v[j]-r[j];
 }
 tx(t);
 int rate=0,last=0;
 for(int j=0;j<16;++j){
  int c=roundS(t[j],4*q);t[j]=c*4*q;
  if(c){last=j;rate+=2+(mag(c)>1)+2*(mag(c)>3)+3*(mag(c)>15);}
 }
 tx(t);
 unsigned d=0;
 for(int j=0;j<16;++j){
  int z=v[j]-minI(1023,large(0,r[j]+roundS(t[j],16)));
  d+=z*z;
 }
 return d+q*q*(rate+last/2)/6;
}
IPL_FN int quadChoice(const unsigned* s,int q){
 unsigned a=~0u,d=0;
 for(int i=0;i<4;++i){
  unsigned v=s[4*i]+s[4*i+1]+s[4*i+2]+s[4*i+3];
  unsigned best=s[16+i];
  for(int m=1;m<4;++m)if(s[16+4*m+i]<best)best=s[16+4*m+i];
  d+=best;
  if(v<a)a=v;
 }
 // Extra split flag, three extra mode / CBP sets.
 d+=2*q*q;
 return 10*a<=9*d?1:10*d<8*a?2:a<=d?3:0;
}

constexpr int K=20,Classes=16,Sz=K*(K+1)*Classes;
}
#undef IPL_FN
