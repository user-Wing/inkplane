#include "../vector.hlsl"

// Stage two input channels with a one-pixel halo. Keep all 18 FMAs in tap order.
groupshared float4 patchX[18][33],patchW[18][13];

[numthreads(32,6,1)]
void partial3(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    uint pixels=width*height;
    uint p=g.x*128+4*t.x+offset;
    bool valid=p<offset+count;
    uint x=p%width;
    int dy=int(t.y%3)-1;
    int y=int(p/width)+dy;
    float4 l[4],r[4];
    [unroll] for(uint j=0;j<4;++j) {l[j]=0; r[j]=0;}
    for(uint k=0;k<cin;k+=2) {
        uint c=k+t.y/3;
        uint at=c*pixels+p+dy*width;
        float4 v=0;
        float a=0,b=0;
        if(valid && uint(y)<height) {
            v=cin==24?packed4(input,at):asfloat(input.Load4(4*at));
            if(x) a=cin==24?packed1(input,at-1):asfloat(input.Load(4*(at-1)));
            if(x+4<width) b=cin==24?packed1(input,at+4):asfloat(input.Load(4*(at+4)));
        }
        patchX[3*t.y][t.x]=float4(a,v.xyz);
        patchX[3*t.y+1][t.x]=v;
        patchX[3*t.y+2][t.x]=float4(v.yzw,b);
        [unroll] for(uint i=0;i<2;++i) {
            uint idx=lane+i*192;
            uint oc=g.y*48+4*(idx%12);
            if (idx<216)patchW[idx/12][idx%12]=oc<cout ? point_weights(k*9+idx/12,oc):0;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]for(uint a0=0;a0<18;++a0) {
            float4 v0=patchX[a0][t.x],w=patchW[a0][t.y],z=patchW[a0][t.y+6];
            [unroll]for(uint j=0;j<4;++j){
                l[j]=mad(v0,w[j],l[j]);
                r[j]=mad(v0,z[j],r[j]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(!valid)return;
    [unroll]for(uint i=0;i<2;++i){
        uint oc=g.y*48+4*t.y+i*24;
        if(oc>=cout)continue;
        float4 bias=point_weights(cin*9,oc);
        [unroll]for(uint j=0;j<4;++j) {
            float4 v=i?r[j]:l[j];
            output.Store4(((oc+j)*pixels+p)*4,asuint(bf4(((flags&256)?bf4(v):v)+bias[j])));
        }
    }
}
