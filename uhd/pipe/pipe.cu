#include "pipe_math.hpp"
using namespace pipe2;
#include "wide.cuh"
extern "C" __global__ void cost8(const Pixel* a,int q,unsigned* cost,Stats* stats){
 int b=blockIdx.x,x=(b%C)*8,y=(b/C)*8,m=threadIdx.x/4,k=threadIdx.x%4;
 a+=y*W+x;
 __shared__ int idle;
 if(threadIdx.x<32){
  Stats s=feature(a,threadIdx.x,32);
  for(int j=16;j;j>>=1){
   s.lo=min(s.lo,__shfl_xor_sync(0xffffffff,s.lo,j));s.hi=max(s.hi,__shfl_xor_sync(0xffffffff,s.hi,j));
   s.sharp+=__shfl_xor_sync(0xffffffff,s.sharp,j);s.ridge+=__shfl_xor_sync(0xffffffff,s.ridge,j);
   s.xx+=__shfl_xor_sync(0xffffffff,s.xx,j);s.yy+=__shfl_xor_sync(0xffffffff,s.yy,j);
   s.xy+=__shfl_xor_sync(0xffffffff,s.xy,j);s.hf+=__shfl_xor_sync(0xffffffff,s.hf,j);
  }
  if(!threadIdx.x){stats[b]=s;idle=s.hi-s.lo<max(7,q/2);}
 }
 __syncthreads();
 if(m>=Modes)return;
 if(idle){if(!k)cost[b*Modes+m]=0;return;}
 unsigned e=part(a,x,y,m,k,q);
 e+=__shfl_xor_sync(0xffffffff,e,1);e+=__shfl_xor_sync(0xffffffff,e,2);
 if(!k)cost[b*Modes+m]=(e+2)/4;
}
extern "C" __global__ void reducePicks(const unsigned* cost,const Stats* stats,Pick* p,int n,const Pixel* src,int blend,int q){
 int block=blockIdx.x*4+threadIdx.x/32,m=threadIdx.x%32;
 if(block>=(C/n)*(R/n))return;
 int b=block/(C/n)*n*C+block%(C/n)*n;
 __shared__ unsigned s[128];
 if(m<Modes)s[threadIdx.x]=gather(cost,b,m,n);
 __syncwarp();
 auto& pick=p[offset(n*8)+block];
 if(!m)pick=rank(stats,s+threadIdx.x,b,n);
 if (blend&524288) {
  unsigned low=localMinimum(cost,b,n,m);
  int active=0;
  for(int k=m;k<n*n;k+=32){
   const auto& z=stats[b+k/n*C+k%n];
   active+=z.hi-z.lo>=max(7,q/2);
  }
  for (int stride=16;stride;stride>>=1) {
   low+=__shfl_down_sync(0xffffffff,low,stride);
   active+=__shfl_down_sync(0xffffffff,active,stride);
  }
  if(!m)plan(pick,s[threadIdx.x+pick.first],low,active,n,q);
 }
 if((blend&49152)&&n<8){
  __syncwarp();
  if(m<22)s[threadIdx.x]=mixSse(src,b,n*8,m);
  __syncwarp();
  if(!m)chooseMix(pick,s+threadIdx.x);
 }
 if((blend&458752)&&(n==2||n==4)){
  __syncwarp();
  s[threadIdx.x]=quadCost(src,b,n*8,q,pick,m);
  __syncwarp();
  if(!m)pick.split=quadChoice(s+threadIdx.x,q);
 }
}
__device__ int taps(const Pixel* rec,int x,int y,int* f){
 int t[25];int p=rec[y*W+x],lo=0,hi=0;
 for(int j=-2;j<=2;++j)for(int i=-2;i<=2;++i)
  t[12+j*5+i]=rec[min(H-1,max(y+j,0))*W+min(W-1,max(x+i,0))]-p;
 int xx=0,xy=0,yy=0;
 for(int j=1;j<=3;++j)for(int i=1;i<=3;++i){
  int k=j*5+i,u=t[k+1]-t[k-1],v=t[k+5]-t[k-5];
  xx+=u*u;xy+=u*v;yy+=v*v;lo=min(lo,t[k]);hi=max(hi,t[k]);
 }
 int sx=xx>=yy?1:5,sy=(xx>=yy?5:1)*(xy<0?-1:1);
 const int dx[]={1,0,1,1,2,0,2,1,2,1},dy[]={0,1,1,-1,0,2,-1,-2,1,2};
 #pragma unroll
 for(int j=0;j<10;++j){
  int off=dx[j]*sx+dy[j]*sy;
  int a=t[12+off],b=t[12-off];f[j]=a+b;
  if(j<4)f[j+10]=clip(a,18)+clip(b,18);
  if(j<2)f[j+14]=clip(a,64)+clip(b,64);
 }
 int sl=min(16,(16*abs(xy)+max(xx,yy)/2)/max(1,max(xx,yy)));
 #pragma unroll
 for(int r=1;r<=2;++r){
  int u=r*sl/16,v=r*sl%16,k=r*sy-u*sx,l=r*sy-min(u+1,2)*sx;
  int a=roundS((16-v)*t[12+k]+v*t[12+l],16);
  int b=roundS((16-v)*t[12-k]+v*t[12-l],16);
  f[14+2*r]=a+b;f[15+2*r]=clip(a,24)+clip(b,24);
 }
 int range=hi-lo;
 return (range<=18?0:range<=48?1:range<=128?2:3)+4*(2*abs(xy)+abs(xx-yy)>xx+yy-(xx+yy)/4)+8*(min(hi,-lo)*5<range);
}
// Unsigned modular accumulation is exact for bounded signed totals. Shard the
// covariance matrix so a flat picture never serialises on one global address.
extern "C" __global__ void covariance(const Pixel* src,const Pixel* rec,int weight,unsigned long long* sums){
 int k=(blockIdx.x*blockDim.x+threadIdx.x)*13;
 if(k>=W*H)return;
 int x=k%W,y=k/W,s=src[k],f[K];
 int c=taps(rec,x,y,f);
 int edge=max(x?abs(s-int(src[k-1])):0,y?abs(s-int(src[k-W])):0);
 int wt=32+(edge>=48?weight:0),d=s-int(rec[k]);
 auto out=sums+(threadIdx.x%64)*Sz+c*K*(K+1);
 #pragma unroll
 for(int j=0;j<K;++j)if(f[j]){
  int a=wt*f[j];
  atomicAdd(out+j*(K+1)+K,(unsigned long long)(a*d));
  #pragma unroll
  for(int i=0;i<=j;++i)atomicAdd(out+j*(K+1)+i,(unsigned long long)(a*f[i]));
 }
}
extern "C" __global__ void collect(const Wide* sums,Wide* dst){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=Sz)return;Wide v=0;
 for(int j=0;j<64;++j)v+=sums[j*Sz+i];
 dst[i]=v;
}

// The encoder already knows every sign after RD. Each block follows
// its own magnitude order, consulting only the preceding signed prefix.
using LL=long long;
__device__ __forceinline__ LL amp(LL a){return a<0?-a:a;}
__device__ __forceinline__ void addVote(LL d,LL z,LL& cost,LL& mass){
 cost+=amp(d-z)-amp(d+z);
 mass+=amp(z);
}
__device__ __forceinline__ LL sumVote(LL v){
 #pragma unroll
 for(int n=16;n;n>>=1)v+=__shfl_down_sync(0xffffffff,v,n);
 return v;
}
extern "C" __global__ void prefixVote(const int* offsets,const int* inputs,const Matrices* t,unsigned short* out){
 const int* a=inputs+offsets[blockIdx.x];
 const int w=a[0],h=a[1],start=a[2],count=a[3],side=a[4],n=w*h;
 const auto* pix=reinterpret_cast<const short*>(a+5);
 const auto* left=pix+n;
 const auto* top=left+h;
 const auto* coef=reinterpret_cast<const int*>(top+w);
 const int* hx=t->inv+(w==32?320:w==16?64:0);
 const int* hy=t->inv+(h==32?320:h==16?64:0);
 const int tid=threadIdx.x,lane=tid&31;
 __shared__ LL p[1024],b[1024],s[4][4];
 for(int k=tid;k<n;k+=128)p[k]=16384LL*pix[k];
 // Magnitude order with the same diagonal tie break as scanOf().
 __shared__ int order[1024];
 for(int j=tid;j<count;j+=128){
  int i=coef[2*j],m=abs(coef[2*j+1]),r=i/w,d=i%w+r,rank=0;
  for(int k=0;k<count;++k){
   int u=coef[2*k],v=abs(coef[2*k+1]);
   int y=u/w,e=u%w+y;
   rank+=v>m || (v==m && (e<d || (e==d && (d&1?y>r:y<r))));
  }
  order[rank]=j;
 }
 __syncthreads();
 for(int j=0;j<count;++j){
  int off=2*order[j];
  const int idx=coef[off],val=coef[off+1],u=idx%w,v=idx/w;
  for(int k=tid;k<n;k+=128)b[k]=LL(abs(val))*hx[(k%w)*w+u]*hy[(k/w)*h+v];
  __syncthreads();
  LL cost=0,mass=0,bend=0,norm=0;
  for(int k=tid;k<n;k+=128){
   int x=k%w,y=k/w;
   if(x)addVote(p[k]-p[k-1],b[k]-b[k-1],cost,mass);
   else if(side&1)addVote(p[k]-16384LL*left[y],b[k],cost,mass);
   if(y)addVote(p[k]-p[k-w],b[k]-b[k-w],cost,mass);
   else if(side&2)addVote(p[k]-16384LL*top[x],b[k],cost,mass);
   if(side&4){
    if(x>=2)addVote(p[k]-2*p[k-1]+p[k-2],b[k]-2*b[k-1]+b[k-2],bend,norm);
    if(y>=2)addVote(p[k]-2*p[k-w]+p[k-2*w],b[k]-2*b[k-w]+b[k-2*w],bend,norm);
   }
  }
  cost=sumVote(cost);mass=sumVote(mass);bend=sumVote(bend);norm=sumVote(norm);
  if(!lane){s[0][tid/32]=cost;s[1][tid/32]=mass;s[2][tid/32]=bend;s[3][tid/32]=norm;}
  __syncthreads();
  if(!tid){
   for(int k=1;k<4;k++){cost+=s[0][k];mass+=s[1][k];bend+=s[2][k];norm+=s[3][k];}
   LL a=cost*(w+h)/(mass+1),c=bend*(w+h)/(norm+1);
   int level=12+int(max(-12LL,min(12LL,a)));
   int shape=norm?7+int(max(-7LL,min(7LL,c))):15;
   out[start+j]=(level+25*(shape+16*int(!u||!v))) | (int(val<0)<<10);
  }
  for(int k=tid;k<n;k+=128)p[k]+=val<0?-b[k]:b[k];
 }
}

#include "candidate.cuh"

#include "screen.cuh"

#include "context.cuh"

#include "lines.cuh"
