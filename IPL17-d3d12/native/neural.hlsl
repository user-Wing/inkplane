#define PACKED_TILE 1
#include "vector.hlsl"

// First layer reads the user's RGB16 HWC buffer, with 72 black rows on each side.
float sample_down(uint k,uint p) {
    uint x=(p%width)*2, y=(p/width)*2;
    if (kind==4) {
        if(p0) {
            int sx=int(x+(k&3))-1, sy=int(y+((k>>2)&3))-1;
            if(uint(sx)>=2*width || uint(sy)>=2*height) return 0;
            uint u=uint(clamp(sx-int((2*width-p0)/2),0,int(p0)-1));
            uint v=uint(clamp(sy-int((2*height-p1)/2),0,int(p1)-1));
            uint index=(v*p0+u)*p2+(p2==3?k/16:0);
            return bf16(float((input.Load((index>>1)*4)>>((index&1)*16))&65535)/65535.0);
        }
        int u=int(x+(k&3))-1, v=int(y+((k>>2)&3))-73;
        if (uint(u)>=3840 || uint(v)>=2160) return 0;
        uint i=(v*3840+u)*3+k/16;
        return bf16(float((input.Load((i>>1)*4)>>((i&1)*16))&65535)/65535.0);
    }
    uint at=(k/4)*width*height*4+(y+((k>>1)&1))*width*2+x+(k&1);
    return asfloat(input.Load(at*4));
}

[numthreads(16,16,1)]
void down(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    uint dim=cin*kind*kind;
    float4 sum[4]={(float4)0,(float4)0,(float4)0,(float4)0};
    for(uint k0=0;k0<dim;k0+=16) {
        uint k=k0+lane/16, j=lane%16;
        uint p=g.x*64+4*j, c=g.y*64+4*j;
        float4 a=0;
        [unroll] for(uint i=0;i<4;++i) if(p+i<count) a[i]=sample_down(k,p+i);
        va[lane/16][j]=a;
        vw[lane/16][j]=c<cout?point_weights(k,c):0;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint r=0;r<16;++r) {
            float4 f=va[r][t.x], w=vw[r][t.y];
            [unroll] for(uint q=0;q<4;++q) sum[q]=mad(f,w[q],sum[q]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint p=g.x*64+4*t.x,c=g.y*64+4*t.y;
    if(p>=count || c>=cout) return;
    float4 b=point_weights(dim,c);
    [unroll] for(uint j=0;j<4;++j)
        output.Store4(4*((c+j)*count+p),asuint(bf4(bf4(sum[j])+b[j])));
}

[numthreads(128,1,1)]
void quant_z(uint3 t:SV_DispatchThreadID) {
    if(t.x>=width*height) return;
    uint i=t.y*width*height+t.x;
    float v=asfloat(input.Load(i*4))-asfloat(constants.Load(base+t.y*4));
    output.Store(i*4,asuint(int(round(v))));
}

[numthreads(128,1,1)]
void quant_y(uint3 t:SV_DispatchThreadID) {
    uint pixels=width*height,p=t.x,c=t.y;
    if(p>=pixels) return;
    uint slot=constants.Load(base+4*mask_address(c/40,p));
    uint src=(slot*cin+c)*pixels+p;
    float gain=p2 ? asfloat(p2) : 1.0;
    float scale=asfloat(input.Load(src*4))*gain;
    uint lo=0,hi=59;
    while(lo<hi) {
        uint mid=(lo+hi)/2;
        if(scale>asfloat(constants.Load(p0+4*mid))) lo=mid+1;
        else hi=mid;
    }
    float mu=asfloat(input.Load((320*pixels+src)*4));
    uint dst=c*pixels+p;
    output.Store(dst*4,lo);
    precise float residual=asfloat(aux.Load(src*4))-mu;
    output.Store((count+dst)*4,asuint(int(round(residual*gain))));
}

// Reuse each group-shared operand for eight FMAs per lane.
groupshared float4 xs[16][33], ws[16][33];
[numthreads(16,16,1)]
void wide(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    float4 l[8],r[8];
    [unroll] for(uint i=0;i<8;++i) { l[i]=0; r[i]=0; }
    uint pixels=width*height;
    for(uint k0=0;k0<cin;k0+=16) {
        [unroll] for(uint i=0;i<2;++i) {
            uint j=lane%32, k=lane/32+i*8;
            uint p=g.x*128+4*j,c=g.y*128+4*j;
            float4 v=0;
            if(p<count) v=point_inputs(k0+k,p+offset,4);
            xs[k][j]=(flags&ROUND_IN)?bf4(v):v;
            ws[k][j]=c<cout?point_weights(k0+k,c):0;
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
    [unroll] for(uint i=0;i<2;++i) {
        uint c=g.y*128+4*t.y+i*64;
        if(c>=cout) continue;
        float4 bias=point_weights(cin,c);
        [unroll] for(uint j=0;j<4;++j) {
            [unroll] for(uint h=0;h<2;++h) {
                uint p=g.x*128+4*t.x+64*h;
                if(p>=count) continue;
                uint dst=(c+j)*pixels+p+offset;
                float4 v=h?r[4*i+j]:l[4*i+j];
                v=bf4(((flags&ROUND_BEFORE_BIAS)?bf4(v):v)+bias[j]);
                if(flags&LEAKY) {
                    [unroll] for(uint b=0;b<4;++b) v[b]=bf16(v[b]<0?v[b]*.01:v[b]);
                }
                if(flags&ADD_F32) v+=asfloat(prior.Load4(4*dst));
#ifdef IPL_LINALG
                if(cout==96) {
                    if(flags&ADD_BF) v=bf4(v+packed4(prior,dst));
                    store4(dst,v);
                    continue;
                }
#endif
                if(flags&ADD_BF) v=bf4(v+asfloat(prior.Load4(4*dst)));
                if(flags&TILE_OUT) {
                    uint4 bits=asuint(v);
                    output.Store2(2*((c+j)*count+p),(bits.xz>>16)|bits.yw);
                } else output.Store4(4*dst,asuint(v));
            }
        }
    }
}

// 128 contiguous positions x 32 channels. A partial 3x3 uses the same K order
// as the scalar kernel. A 2x2 transpose stores four phases per output channel.
[numthreads(32,8,1)]
void spatial(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    uint dim=kind==1?cin*9:cin, stride=kind==1?cout:cout*4;
    uint pixels=width*height;
    float4 acc[4]={(float4)0,(float4)0,(float4)0,(float4)0};
    for(uint k0=0;k0<dim;k0+=16) {
        [unroll] for(uint i=0;i<2;++i) {
            uint j=lane%32,k=lane/32+i*8;
            uint pos=g.x*128+j*4;
            float4 a=0;
            if(pos<count && k0+k<dim) {
                uint p=pos+offset;
                if(kind==2) a=asfloat(input.Load4(4*((k0+k)*pixels+p)));
                else {
                    uint tap=(k0+k)%9;
                    int u=int(p%width)+int(tap%3)-1, v=int(p/width)+int(tap/3)-1;
                    if(uint(v)<height) {
                        uint at=((k0+k)/9*pixels+uint(v)*width);
                        if(u>=0 && uint(u+3)<width) a=asfloat(input.Load4(4*(at+u)));
                        else {
                            [unroll] for(uint m=0;m<4;++m)
                                if(uint(u+int(m))<width) a[m]=asfloat(input.Load(4*(at+u+m)));
                        }
                    }
                }
            }
            xs[k][j]=(flags&ROUND_IN)?bf4(a):a;
        }
        if(lane<128) {
            uint c=g.y*32+(lane%8)*4,k=lane/8;
            float4 w=0;
            if(c<stride && k0+k<dim) {
                uint2 b=constants.Load2(base+2*((k0+k)*stride+c));
                w=asfloat(uint4(b.x<<16,b.x&0xffff0000,b.y<<16,b.y&0xffff0000));
            }
            ws[k][lane%8]=w;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for(uint k=0;k<16;++k) {
            float4 v=xs[k][t.x],w=ws[k][t.y];
            [unroll] for(uint j=0;j<4;++j) acc[j]=mad(v,w[j],acc[j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint local=g.x*128+t.x*4,c=g.y*32+t.y*4;
    if(local>=count || c>=stride) return;
    uint2 b=constants.Load2(base+2*(dim*stride+c));
    float4 bias=asfloat(uint4(b.x<<16,b.x&0xffff0000,b.y<<16,b.y&0xffff0000));
    uint p=local+offset;
    [unroll] for(uint i=0;i<4;++i) {
        acc[i]=bf4(((flags&ROUND_BEFORE_BIAS)?bf4(acc[i]):acc[i])+bias[i]);
        if(kind==1) output.Store4(4*((c+i)*pixels+p),asuint(acc[i]));
    }
    if(kind==2) {
        uint at=c*pixels+(p/width)*4*width+(p%width)*2;
        [unroll] for(uint row=0;row<2;++row) {
            float4 a=acc[row*2],z=acc[row*2+1];
            uint pos=4*(at+row*2*width);
            output.Store4(pos,asuint(float4(a.x,z.x,a.y,z.y)));
            output.Store4(pos+16,asuint(float4(a.z,z.z,a.w,z.w)));
        }
    }
}
