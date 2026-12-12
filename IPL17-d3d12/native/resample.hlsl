#include "neural.hlsl"

#ifdef IPL_LINALG
float4 read4(uint addr) {
    if(cin==96) return packed4(input,addr/4);
    return asfloat(input.Load4(addr));
}
void write4(uint addr,float4 v) {
    if(cout==96) { store4(addr/4,v); return; }
    output.Store4(addr,asuint(v));
}
#else
// Preserve the original raw load/store expressions in portable shader binaries.
#define read4(addr) asfloat(input.Load4(addr))
#define write4(addr,v) output.Store4(addr,asuint(v))
#endif

// Each thread owns 8 positions x 8 channels. Keep the original FP32 FMA order.
[numthreads(16,16,1)]
void resample(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
#ifdef UPSAMPLE
    uint dim=cin,stride=cout*4;
#else
    uint dim=cin*kind*kind,stride=cout;
#endif
    uint pixels=width*height;
    float4 l[8],r[8];
    [unroll] for(uint i=0;i<8;++i) { l[i]=0; r[i]=0; }
    for(uint k0=0;k0<dim;k0+=16) {
        [unroll] for(uint i=0;i<2;++i) {
            uint j=lane%32,k=lane/32+i*8,tap=k0+k;
            uint p=g.x*128+4*j,c=g.y*128+4*j;
            float4 v=0;
            if(p<count) {
#ifdef UPSAMPLE
                v=read4(4*(tap*pixels+p+offset));
                if(flags&ROUND_IN) v=bf4(v);
#else
                if(kind==4) {
                    [unroll]for(uint m=0;m<4;++m) v[m]=sample_down(tap,p+m);
                } else {
                    uint at=(tap/4)*pixels*4+((p/width)*2+((tap>>1)&1))*width*2+(p%width)*2;
                    float4 a=read4(4*at),b=read4(4*at+16);
                    v=(tap&1)?float4(a.yw,b.yw):float4(a.xz,b.xz);
                }
#endif
            }
            xs[k][j]=v;
            uint2 bits=c<stride?constants.Load2(base+2*(tap*stride+c)):0;
            ws[k][j]=asfloat(uint4(bits.x<<16,bits.x&0xffff0000,bits.y<<16,bits.y&0xffff0000));
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint k=0;k<16;++k) {
            float4 a=xs[k][t.x],b=xs[k][t.x+16];
            [unroll] for(uint i=0;i<2;++i) {
                float4 w=ws[k][t.y+16*i];
                [unroll] for(uint j=0;j<4;++j) {
                    l[4*i+j]=mad(a,w[j],l[4*i+j]);
                    r[4*i+j]=mad(b,w[j],r[4*i+j]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]for(uint i=0;i<2;++i) {
        uint c=g.y*128+4*t.y+64*i;
        if(c>=stride) continue;
        uint2 bits=constants.Load2(base+2*(dim*stride+c));
        float4 bias=asfloat(uint4(bits.x<<16,bits.x&0xffff0000,bits.y<<16,bits.y&0xffff0000));
        [unroll]for(uint h=0;h<2;++h) {
            uint pos=g.x*128+4*t.x+64*h;
            if(pos>=count) continue;
#ifdef UPSAMPLE
            uint p=pos+offset;
            uint at=c*pixels+(p/width)*4*width+(p%width)*2;
            [unroll]for(uint row=0;row<2;++row) {
                uint j=4*i+row*2;
                float4 a=h?r[j]:l[j],b=h?r[j+1]:l[j+1];
                a=bf4(((flags&ROUND_BEFORE_BIAS)?bf4(a):a)+bias[row*2]);
                b=bf4(((flags&ROUND_BEFORE_BIAS)?bf4(b):b)+bias[row*2+1]);
                uint dst=4*(at+row*2*width);
                write4(dst,float4(a.x,b.x,a.y,b.y));
                write4(dst+16,float4(a.z,b.z,a.w,b.w));
            }
#else
            [unroll]for(uint j=0;j<4;++j) {
                float4 v=h?r[4*i+j]:l[4*i+j];
                write4(4*((c+j)*count+pos),bf4(bf4(v)+bias[j]));
            }
#endif
        }
    }
}
