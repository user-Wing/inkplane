// The encoder knows committed symbols. Derive the causal prefix and evaluate
// all eight IPW2 embeddings in parallel without changing the decoder model.
__device__ __forceinline__ unsigned ctxHash(unsigned v){return (v*2654435761u)>>19;}
extern "C" __global__ void contextBins(const uint2* bins,const int4* model,
                                      unsigned short* out,int n,unsigned plane){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 uint2 cur=bins[i];
 unsigned code=cur.x&65535,pr=(cur.x>>16)&4095,bin=cur.x>>28;
 unsigned prev=i?(bins[i-1].x&65535):0,older=i>1?(bins[i-2].x&65535):0;
 unsigned history=0;
 #pragma unroll
 for(int j=1;j<=12;++j)if(i>=j)history|=(bins[i-j].y&1)<<(j-1);
 unsigned key[]={code&8191,ctxHash(prev*2+(history&1)),history,ctxHash(code*16+(history&15)),
                 ctxHash(older*313+prev*23+code),(pr>>6)*10+bin+640*plane,
                 ctxHash(code*16+(cur.y>>1)),ctxHash(code*97+prev*2+(history&1))};
 int sum[16]={};
 #pragma unroll
 for(int k=0;k<8;++k){
  int4 row=model[k*8192+key[k]];
  auto p=reinterpret_cast<const signed char*>(&row);
  #pragma unroll
  for(int j=0;j<16;++j)sum[j]+=p[j];
 }
 auto logit=reinterpret_cast<const short*>(model+65536);
 int v=logit[pr];
 #pragma unroll
 for(int j=0;j<8;++j)v+=max(0,sum[j])-max(0,sum[j+8]);
 out[i]=logit[4096+1024+max(-1024,min(1023,v))];
}
