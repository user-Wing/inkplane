#define PORTABLE_ATTN 1
#include "vector.hlsl"

// One window per group. Four threads share each query and retain the original reduction tree.
groupshared float2 kv[64][21];
groupshared float prob[64][64],partial[4][64];

// DXC's SPIR-V loop unroller drops NoContraction from cloned softmax steps.
#ifdef __spirv__
#define ATTN_EACH(op) op(0) op(1) op(2) op(3) op(4) op(5) op(6) op(7) op(8) op(9) op(10) op(11) op(12) op(13) op(14) op(15)
#else
#define ATTN_EACH(op) [unroll]for(uint t=0;t<16;++t) { op(t) }
#endif

[numthreads(256,1,1)]
void windowed(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint w=p0,n=w*w,pixels=width*height;
    uint part=lane/64,q=lane%64;
    uint p=(group.x/(width/w)*w+(q%n)/w)*width+group.x%(width/w)*w+q%w;
    uint a=group.y*20*pixels+p;
    [unroll]for(uint j=0;j<5;++j) {
        uint at=4*(a+(5*part+j)*pixels);
        kv[q][5*part+j]=q<n ? float2(asfloat(aux.Load(at)),asfloat(prior.Load(at))) : float2(0,0);
    }
    GroupMemoryBarrierWithGroupSync();
    float logits[16];
    [unroll]for(uint t=0;t<16;++t) logits[t]=0;
    [unroll]for(uint d=0;d<20;++d){
        float query=q<n ? asfloat(input.Load(4*(a+d*pixels))) : 0;
        [unroll]for(uint t=0;t<16;++t)logits[t]=mad(query,kv[t*4+part][d].x,logits[t]);
    }
    float hi=-3.402823466e38f;
    [unroll]for(uint t=0;t<16;++t) {
        logits[t]=bf16(bf16(logits[t])*0.22360679774997896);
        if(4*t<n)hi=max(hi,logits[t]);
    }
    partial[part][q]=hi;
    GroupMemoryBarrierWithGroupSync();
    hi=max(max(partial[0][q],partial[1][q]),max(partial[2][q],partial[3][q]));
    // First reduce offsets 32,16,8,4 within a thread, then 2,1 across the four parts.
    precise float sum[16];
#define EXP_TERM(t) logits[t]=4*t<n ? exp_negative(logits[t]-hi):0; sum[t]=logits[t];
    ATTN_EACH(EXP_TERM)
#undef EXP_TERM
    [unroll]for(uint step=8;step>0;step>>=1)
        [unroll]for(uint j=0;j<step;++j)sum[j]+=sum[j+step];
    GroupMemoryBarrierWithGroupSync();
    partial[part][q]=sum[0];
    GroupMemoryBarrierWithGroupSync();
    precise float total=(partial[0][q]+partial[2][q])+(partial[1][q]+partial[3][q]);
#define NORMALIZE(t) prob[4*t+part][q]=normalize_weight(logits[t],total);
    ATTN_EACH(NORMALIZE)
#undef NORMALIZE
#undef ATTN_EACH
    GroupMemoryBarrierWithGroupSync();
    if(q>=n)return;
    float res[5]={0,0,0,0,0};
    [unroll]for(uint k=0;k<64;++k){
        [unroll]for(uint j=0;j<5;++j)
            res[j]=mad(prob[k][q],kv[k][5*part+j].y,res[j]);
    }
    [unroll]for(uint j=0;j<5;++j){
        uint dst=4*(a+(5*part+j)*pixels);
        output.Store(dst,asuint(bf16(bf16(res[j])+asfloat(residual.Load(dst)))));
    }
}
