#include "wide_bank.hpp"
// All AC basis vectors sum to zero. Centre the box averages before subtracting
// the causal DC. Only the DC term needs to be completed in tile order.
template<int m>
__device__ __forceinline__ void macroShape(const Pixel* src,const Matrices* mat,int q,WideBank* dst){
 int b=blockIdx.x/4,k=threadIdx.x;
 Shape s(*mat,m,b);
 const Pixel* tile=src+s.y*W+s.x;
 __shared__ int a[1024],t[1024],dc,estimate;
 __shared__ unsigned cost[256];
 if(k==0)estimate=estimateDC(tile,s.x,s.y);
 for(int i=k;i<s.n;i+=256)a[i]=s.average(tile,i);
 __syncthreads();
 for(int i=k;i<s.n;i+=256)t[i]=s.row(a,i);
 __syncthreads();
 int bits=0;
 for(int i=k;i<s.n;i+=256){
  int v=s.col(t,i),step=s.step(i,q);
  int z=i?roundS(v,16384*step):0;
  if(!i){
   dst->meta[b].sum[m]=v;
   int coeff=roundS(v-s.f[0]*s.g[0]*s.n*estimate,16384*step);
   dc=coeff*step;
   bits+=rateBits(coeff);
  }
  dst->writeAC(b,s.off,i,short(z));a[i]=z*step;bits+=rateBits(z);
 }
 __syncthreads();
 for(int i=k;i<s.n;i+=256){
  int val=s.inverseV(a,i);
  if(i%s.w==0)dst->meta[b].axis[s.vec+i/s.w]=val;
  t[i]=i%s.w?roundS(val,128):val;
 }
 __syncthreads();
 for(int i=k;i<s.n;i+=256){
  int val=s.inverseH(t,i);
  dst->writeInverse(b,s.off,i,val);
  a[i]=s.plane(t[i/s.w*s.w],val,dc);
 }
 __syncthreads();
 unsigned se=0;
 for(int i=k;i<4096;i+=256){
  int x=i&63,y=i>>6;
  int d=int(tile[y*W+x])-min(1023,max(0,estimate+s.sample(a,x,y)));
  se+=d*d;
 }
 cost[k]=se;
 __syncthreads();
 for(int d=128;d;d>>=1){
  if(k<d)cost[k]+=cost[k+d];
  __syncthreads();
 }
 unsigned total=cost[0];
 __syncthreads();
 cost[k]=bits;
 __syncthreads();
 for(int d=128;d;d>>=1){
  if(k<d)cost[k]+=cost[k+d];
  __syncthreads();
 }
 if(!k)dst->meta[b].rd[m]=rdCost(total,cost[0]+6,q);
}

extern "C" __global__ void macroDct(const Pixel* src,const Matrices* mat,int q,WideBank* dst){
 switch(blockIdx.x%4){
  case 0:macroShape<0>(src,mat,q,dst);break;
  case 1:macroShape<1>(src,mat,q,dst);break;
  case 2:macroShape<2>(src,mat,q,dst);break;
  default:macroShape<3>(src,mat,q,dst);
 }
}
