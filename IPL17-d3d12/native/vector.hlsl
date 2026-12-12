#include "context.hlsl"

#ifdef IPL_LINALG
// The full-resolution 96-channel tensors are already rounded to BF16.
float4 packed4(ByteAddressBuffer buf,uint at) {
    uint2 b=buf.Load2(at*2);
    return asfloat(uint4(b.x<<16,b.x&0xffff0000,b.y<<16,b.y&0xffff0000));
}
float packed1(ByteAddressBuffer buf,uint at) {
    return asfloat(uint(buf.Load<uint16_t>(at*2))<<16);
}
void store4(uint at,float4 v) {
    uint4 u=asuint(v);
    output.Store2(2*at,(u.xz>>16)|u.yw);
}
#endif

#ifndef IPL_VK_ADDRESS
ByteAddressBuffer residual : register(t4);
#endif

#ifndef BLOCK_P
#define BLOCK_P 64
#endif
#ifndef BLOCK_C
#define BLOCK_C 64
#endif
#ifndef BLOCK_K
#define BLOCK_K 32
#endif

#define NP (BLOCK_P/4)
#define NC (BLOCK_C/4)
#define NT (NP*NC)
groupshared float4 va[BLOCK_K][NP+1];
groupshared float4 vw[BLOCK_K][NC+1];

float4 get4(IPL_INPUT source, uint element, uint valid) {
    if (valid>=4) return asfloat(source.Load4(4*element));
    float4 answer=0;
    [unroll] for (uint t=0;t<4;++t)
        if (t<valid) answer[t]=asfloat(source.Load((element+t)*4));
    return answer;
}

float4 bf4(float4 v) {
    uint4 u=asuint(v);
    return asfloat((u+0x7fff+((u>>16)&1)) & 0xffff0000);
}

float4 point_inputs(uint channel,uint p,uint valid) {
    uint pixels=width*height;
#ifdef PACKED_TILE
    if (flags & TILE_IN) {
        uint2 pair=input.Load2(2*(channel*count+p-offset));
        return asfloat(uint4(pair.x<<16,pair.x&0xffff0000,pair.y<<16,pair.y&0xffff0000));
    }
#endif
    if ((flags & SPLIT) && channel>=split) {
        uint c=(flags & CONCAT) ? channel-split : channel;
        return get4(aux,c*pixels+p,valid);
    }
    return get4(input,(flags & TILE_IN) ? channel*count+p-offset : channel*pixels+p,valid);
}

float4 point_weights(uint k,uint c) {
    uint2 both=constants.Load2(base+(k*cout+c)*2);
    return asfloat(uint4(both.x<<16,both.x&0xffff0000,both.y<<16,both.y&0xffff0000));
}

// Each lane retains four positions × four output channels in registers.
// Loads use integer addresses and four values. The K order matches matmul.
[numthreads(NP,NC,1)]
void projection(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    float4 acc[4]={(float4)0,(float4)0,(float4)0,(float4)0};
    for (uint first=0; first<cin; first+=BLOCK_K) {
        [unroll] for (uint i=0;i<BLOCK_K*NP/NT;++i) {
            uint j=lane+i*NT,k=j/NP,x=j%NP;
            uint p=g.x*BLOCK_P+4*x;
            float4 a=0;
            if (p<count && first+k<cin)
                a=point_inputs(first+k,p+offset,min(count-p,4));
            va[k][x]=(flags&ROUND_IN) ? bf4(a) : a;
        }
        [unroll] for (uint i=0;i<BLOCK_K*NC/NT;++i) {
            uint j=lane+i*NT,k=j/NC,y=j%NC;
            uint c=g.y*BLOCK_C+4*y;
            vw[k][y]=c<cout && first+k<cin ? point_weights(first+k,c) : 0;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint k=0;k<BLOCK_K;++k) {
            float4 a=va[k][t.x],w=vw[k][t.y];
            [unroll] for (uint c=0;c<4;++c) acc[c]=mad(a,w[c],acc[c]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint p=g.x*BLOCK_P+t.x*4, c0=g.y*BLOCK_C+t.y*4;
    uint pixels=width*height;
    if (p>=count || c0>=cout) return;
    uint n=min(count-p,4);
    float4 biases=point_weights(cin,c0);
    [unroll] for (uint j=0;j<4;++j) {
        uint c=c0+j;
        float4 s=(flags & ROUND_BEFORE_BIAS) ? bf4(acc[j]) : acc[j];
        float4 v=bf4(s+biases[j]);
        if (flags & LEAKY) {
            [unroll] for (uint i=0;i<4;++i) v[i]=bf16(v[i]<0 ? v[i]*.01 : v[i]);
        }
        uint dst=c*pixels+p+offset;
        if (flags & (ADD_BF|ADD_F32)) {
            precise float4 sum=v+get4(prior,dst,n);
            v=(flags & ADD_BF) ? bf4(sum) : sum;
        }
        if (flags & TILE_OUT) dst=c*count+p;
#ifdef PACKED_TILE
        // The producer has already rounded all four values to BF16.
        if (flags & TILE_OUT) {
            uint4 bits=asuint(v);
            output.Store2(2*dst,(bits.xz>>16)|bits.yw);
            continue;
        }
#endif
        if (n==4) output.Store4(4*dst,asuint(v));
        else {
            [unroll] for (uint i=0;i<4;++i)
                if (i<n) output.Store(4*(dst+i),asuint(v[i]));
        }
    }
}

// The final transpose convolution has only three outputs per phase.
// Compute all three together instead of allocating a 32-channel tile.
[numthreads(128,1,1)]
void last_rgb(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint local=group.x*128+lane;
    if (local>=count) return;
    uint p=local+offset, phase=group.z, pixels=width*height;
    int x=int(p%width)+int(phase&1), y=int(p/width)+int(phase>>1);
    uint bank=phase*(4*cin+1)*4;
    float3 acc=0;
    for (uint c=0;c<cin;++c) {
        [unroll] for (uint tap=0;tap<4;++tap) {
            int u=x-int(tap&1), v=y-int(tap>>1);
            float a=0;
            if (uint(u)<width && uint(v)<height)
#ifdef IPL_LINALG
                a=packed1(input,c*pixels+uint(v)*width+uint(u));
#else
                a=asfloat(input.Load(4*(c*pixels+uint(v)*width+uint(u))));
#endif
            acc=mad(a,point_weights(bank/4+4*c+tap,0).xyz,acc);
        }
    }
    float3 result=bf4(float4(acc+point_weights(bank/4+4*cin,0).xyz,0)).xyz;
    uint dst=(p/width*2+phase/2)*(width*2)+p%width*2+phase%2;
    [unroll] for (uint j=0;j<3;++j) output.Store(4*(dst+4*pixels*j),asuint(result[j]));
}

groupshared float ready_weights[64];

#ifdef PORTABLE_ATTN
// Hardware exp and reciprocal need not round identically across vendors.
// All terms here are non-positive and at least one term is exactly zero.
float exp_negative(float x) {
    precise float y=max(x,-84.0)*1.4426950408889634;
    precise float n=round(y);
    precise float r=(y-n)*0.6931471805599453;
    precise float p=1.0/5040.0;
    p=p*r+1.0/720.0;
    p=p*r+1.0/120.0;
    p=p*r+1.0/24.0;
    p=p*r+1.0/6.0;
    p=p*r+0.5;
    p=p*r+1.0;
    p=p*r+1.0;
    return p*asfloat(uint(int(n)+127)<<23);
}
float normalize_weight(float e,float sum) {
    precise float r=asfloat(0x7ef311c3u-asuint(sum));
    // DXC's SPIR-V unroller can drop NoContraction on cloned operations.
    // Keep every Newton step explicit so BF16 ties agree with DXIL and DXBC.
    r=r*(2.0-sum*r);
    r=r*(2.0-sum*r);
    r=r*(2.0-sum*r);
    r=r*(2.0-sum*r);
    precise float v=e*r;
    return bf16(v);
}
#endif

// Same QK, softmax order and AV K order as the reference, with scores kept in LDS.
[numthreads(64,1,1)]
void fused_attention(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint p=group.x,head=group.y,window=p0,n=window*window,pixels=width*height;
    float dot=0;
    if (lane<n) {
        uint key=window_location(p,lane,window);
        [unroll] for (uint d=0;d<20;++d) {
            uint c=(head*20+d)*pixels;
            dot=mad(asfloat(input.Load((c+p)*4)),asfloat(aux.Load((c+key)*4)),dot);
        }
    }
    float value=lane<n ? bf16(bf16(dot)*0.22360679774997896) : -3.402823466e38f;
    scores[lane]=value;
    reduction[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint k=32;k>0;k>>=1) {
        if (lane<k) reduction[lane]=max(reduction[lane],reduction[lane+k]);
        GroupMemoryBarrierWithGroupSync();
    }
#ifdef PORTABLE_ATTN
    float e=lane<n ? exp_negative(scores[lane]-reduction[0]) : 0;
#else
    float e=lane<n ? exp(scores[lane]-reduction[0]) : 0;
#endif
    GroupMemoryBarrierWithGroupSync();
    reduction[lane]=e;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint k=32;k>0;k>>=1) {
        if (lane<k) reduction[lane]+=reduction[lane+k];
        GroupMemoryBarrierWithGroupSync();
    }
#ifdef PORTABLE_ATTN
    ready_weights[lane]=lane<n ? normalize_weight(e,reduction[0]) : 0;
#else
    ready_weights[lane]=lane<n ? bf16(e/reduction[0]) : 0;
#endif
    GroupMemoryBarrierWithGroupSync();
    if (lane<20) {
        uint c=head*20+lane;
        float result=0;
        for (uint k=0;k<n;++k) {
            uint pos=window_location(p,k,window);
            result=mad(ready_weights[k],asfloat(prior.Load((c*pixels+pos)*4)),result);
        }
        uint dst=(c*pixels+p)*4;
        output.Store(dst,asuint(bf16(bf16(result)+asfloat(residual.Load(dst)))));
    }
}
