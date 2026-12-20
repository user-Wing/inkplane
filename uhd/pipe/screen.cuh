// Compare two prediction sizes and the four resident wide DCT shapes.
// One thread owns a 4x4 transform. All costs include clipped reconstruction.
__device__ __forceinline__ unsigned probe4(const Pixel* src,int x,int y,int u,int v,int dir,int q){
 const Pixel* a=src+y*W+x;
 int t[16],p[16],raw[16];
 #pragma unroll
 for(int j=0;j<16;++j){
  int i=u+(j&3),k=v+(j>>2);
  p[j]=pred(a,x,y,i,k,dir);
  raw[j]=a[k*W+i];
  t[j]=raw[j]-p[j];
 }
 tx(t);
 // Reverse sequency scan. Higher-frequency neighbours supply the local
 // significance context. A zero suffix costs nothing before the EOB.
 const int order[]={0,2,8,12,10,3,1,11,14,4,6,15,9,13,7,5};
 const int pos[]={0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
 unsigned nz=0,rate=0;
 #pragma unroll
 for(int j=15;j>=0;--j){
  int b=pos[j],k=order[j],c=roundS(t[k],4*q);
  t[k]=c*4*q;
  int ctx=((b%4!=3)?(nz>>(b+1))&1:0)+((b<12)?(nz>>(b+4))&1:0);
  if(c){
   rate+=3+(!ctx)+2*(31-__clz(mag(c)))+(!nz?31-__clz(j+1):0);
   nz|=1u<<b;
  }else rate+=ctx!=0;
 }
 tx(t);
 unsigned sse=0;
 #pragma unroll
 for(int j=0;j<16;++j){
  int d=raw[j]-max(0,min(1023,p[j]+roundS(t[j],16)));
  sse+=d*d;
 }
 return sse+q*q*rate/6;
}

extern "C" __global__ void screenWide(const Pixel* src,Pick* hints,const WideBank* bank,int q){
 int b=blockIdx.x,k=threadIdx.x,part=k/16,t=k&15;
 int x=b%60*64+16*(part%4),y=b/60*64+16*(part/4);
 int u=(t%4)*4,v=(t/4)*4;
 auto& h=hints[slot(x,y,16)];
 const auto& f=hints[slot(x+u,y+v,8)];
 unsigned leaf=probe4(src,x,y,u,v,h.first,q);
 unsigned child=probe4(src,x+(u&8),y+(v&8),u&4,v&4,f.first,q);
 #pragma unroll
 for(int s=8;s;s>>=1){
  leaf+=__shfl_down_sync(0xffffffff,leaf,s,16);
  child+=__shfl_down_sync(0xffffffff,child,s,16);
 }
 __shared__ unsigned small[16];
 if(!t){
  child+=2*q*q;
  h.copy=(unsigned char)min(255ull,64ull*leaf/child);
  small[part]=min(leaf,child);
 }
 __syncthreads();
 if(!k){
  unsigned tree=0;
  for(int i=0;i<16;++i)tree+=small[i];
  auto cost=bank->meta[b].rd;
  unsigned best=min(min(cost[0],cost[1]),min(cost[2],cost[3]));
  // Copy prediction is only read for 8x8. Reuse the byte for larger blocks.
  hints[offset(64)+b].copy=(unsigned char)min(255ull,1024ull*best/(tree+q*q));
 }
}
