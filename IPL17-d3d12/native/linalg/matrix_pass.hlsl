#define PACKED_TILE 1
#include "../vector.hlsl"
#include <dx/linalg.h>
using namespace dx::linalg;

[numthreads(128,1,1)]
void repack(uint3 t:SV_DispatchThreadID) {
    uint p=4*t.x;
    if(p>=count) return;
    uint dst=2*((p/64)*64*cin+t.y*64+p%64);
    if(cin==96 && t.y>=split) {
        output.Store2(dst,aux.Load2(2*(t.y*width*height+p+offset)));
        return;
    }
    uint4 bits=asuint(bf4(point_inputs(t.y,p+offset,4)));
    output.Store2(dst,(bits.xz>>16)|bits.yw);
}

using A=Matrix<ComponentType::BFloat16,16,16,MatrixUse::A,MatrixScope::Wave>;
using B=Matrix<ComponentType::BFloat16,16,16,MatrixUse::B,MatrixScope::Wave>;
using D=Matrix<ComponentType::F32,16,16,MatrixUse::Accumulator,MatrixScope::Wave>;

// 16 channels x 64 positions. Transpose packed pairs in shared memory so
// neighbouring lanes store consecutive channels for the first projection.
groupshared uint planes[16][33];
[numthreads(16,16,1)]
void context_dw(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    if(!(flags&1024)) {
        if(lane<128) depthwise(uint3(g.x*128+lane,g.y,0));
        return;
    }
    uint pixels=width*height,p=g.x*64+t.x*4,c=g.y*16+t.y;
    uint x=p%width;
    float4 acc=weight(cin*9+c);
    [unroll]for(int dy=-1;dy<=1;dy++) {
        if(uint(int(p/width)+dy)>=height)continue;
        uint at=c*pixels+p+dy*width;
        float4 v=bf4(asfloat(input.Load4(at*4)));
        float l=x?bf16(asfloat(input.Load(at*4-4))):0;
        float r=x+4<width?bf16(asfloat(input.Load(at*4+16))):0;
        uint k=c*9+3*(dy+1);
        acc=mad(float4(l,v.xyz),weight(k),acc);
        acc=mad(v,weight(k+1),acc);
        acc=mad(float4(v.yzw,r),weight(k+2),acc);
    }
    uint4 bits=asuint(bf4(acc));
    uint2 pair=(bits.xz>>16)|bits.yw;
    planes[t.y][2*t.x]=pair.x;
    planes[t.y][2*t.x+1]=pair.y;
    GroupMemoryBarrierWithGroupSync();
    uint cc=(lane%4)*4,pos=lane/4;
    uint4 val;
    [unroll]for(uint i=0;i<4;++i)val[i]=planes[cc+i][pos/2]>>((pos%2)*16);
    output.Store2(2*(g.x*64*cin+g.y*1024+pos*16+cc),(val.xz&65535)|(val.yw<<16));
}

[WaveSize(32)]
[numthreads(32,1,1)]
void project(uint3 id:SV_GroupID) {
#ifdef FIXED_FLAGS
    const uint mode=FIXED_FLAGS;
#if FIXED_FLAGS==1796 || FIXED_FLAGS==784
    const uint depth=FIXED_FLAGS==1796?960:1920,channels=FIXED_FLAGS==1796?1920:960;
#else
    uint depth=cin,channels=cout;
#endif
#else
    uint mode=flags,depth=cin,channels=cout;
#endif
    uint c=id.x*64,p=id.y*64;
    uint tile=(p+((mode&512)?offset:0))*depth;
    D acc[4][4];
    [unroll]for(uint i=0;i<4;i++)[unroll]for(uint j=0;j<4;j++)acc[i][j]=D::Splat(0.0);
    [loop]for(uint k=0;k<depth;k+=16){
        A a[4];
        B b[4];
        [unroll]for(uint i=0;i<4;i++){
#if defined(FIXED_FLAGS) && FIXED_FLAGS==1796
            // Transpose both operands. The K loop and the on-disk weights are unchanged.
            a[i]=A::Load(input,2*(tile+k*64+i*256),32,MatrixLayout::RowMajor);
            b[i]=B::Load(constants,base+2*(c*depth+k*64+i*256),32,MatrixLayout::ColMajor);
#else
            a[i]=A::Load(constants,base+2*(c*depth+k*64+i*256),32,MatrixLayout::RowMajor);
#if defined(FIXED_FLAGS) && FIXED_FLAGS==784
            b[i]=B::Load(input,2*(tile+k*64+i*256),32,MatrixLayout::ColMajor);
#else
            b[i]=B::Load(input,2*(tile+k*64+i*16),128,MatrixLayout::RowMajor);
#endif
#endif
        }
        [unroll]for(uint i=0;i<4;i++)[unroll]for(uint j=0;j<4;j++)
#if defined(FIXED_FLAGS) && FIXED_FLAGS==1796
            acc[i][j].MultiplyAccumulate(a[j],b[i]);
#else
            acc[i][j].MultiplyAccumulate(a[i],b[j]);
#endif
    }
#if defined(FIXED_FLAGS) && FIXED_FLAGS==784
    uint biases=constants.Load(base+2*(depth*channels+c)+4*WaveGetLaneIndex());
#endif
    // Wave32 distributes the 16 x 16 accumulator over 32 lanes.
    [unroll]for(uint i=0;i<4;i++)[unroll]for(uint j=0;j<4;j++) {
        [unroll]for(uint t=0;t<8;t++) {
            uint2 rc=acc[i][j].GetCoordinate(t);
#if defined(FIXED_FLAGS) && FIXED_FLAGS==1796
            uint ch=c+i*16+rc.y;
            float v=bf16(bf16(acc[i][j].Get(t))+weight(depth*channels+ch));
            float value=select(v<0,bf16(v*.01),v);
            uint at=(p+offset)*channels+(c+i*16)*64+j*256+rc.x*16+rc.y;
            output.Store<uint16_t>(2*at,uint16_t(asuint(value)>>16));
#elif defined(FIXED_FLAGS) && FIXED_FLAGS==784
            uint pair=WaveReadLaneAt(biases,i*8+(rc.x>>1));
            float bias=asfloat((pair>>((rc.x&1)*16))<<16);
            float v=bf16(bf16(acc[i][j].Get(t))+bias);
            uint addr=4*((c+i*16+rc.x)*width*height+p+offset+j*16+rc.y);
            output.Store(addr,asuint(v+asfloat(prior.Load(addr))));
#else
            uint ch=c+i*16+rc.x,pos=p+j*16+rc.y;
            uint dst=ch*width*height+pos+offset;
            float v=acc[i][j].Get(t);
            v=bf16(((mode&ROUND_BEFORE_BIAS)?bf16(v):v)+weight(depth*channels+ch));
            if((mode&LEAKY) && v<0) v=bf16(v*.01);
            if(mode&ADD_F32) v+=asfloat(prior.Load(4*dst));
            if(mode&ADD_BF) v=bf16(v+asfloat(prior.Load(4*dst)));
            if(mode&(TILE_OUT|1024)) {
                // p0 marks a planar consumer (the 384 -> 96 FP32 fallback).
                uint at=(p+((mode&1024)?offset:0))*channels+ch*64+(pos-p);
                output.Store<uint16_t>(2*(p0?ch*count+pos:at),uint16_t(asuint(v)>>16));
            } else output.Store(4*dst,asuint(v));
#endif
        }
    }
}
