// Open-loop MRL screening. Rows are candidate angles, columns are samples of
// a 4x4 decimation of one 8x8 Y cell. Reconstructed edges are used only by RD.
#include <dx/linalg.h>
using namespace dx::linalg;
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer cells : register(u0);
cbuffer Plane : register(b0) { uint width, height, firstSample, firstCell; };
using A=Matrix<ComponentType::F16,16,16,MatrixUse::A,MatrixScope::Wave>;
using B=Matrix<ComponentType::F16,16,16,MatrixUse::B,MatrixScope::Wave>;
using C=Matrix<ComponentType::F32,16,16,MatrixUse::Accumulator,MatrixScope::Wave>;
groupshared float16_t residual[256], basis[256];
groupshared float coeff[256];

int pixel(int2 xy) {
    xy=clamp(xy,int2(0,0),int2(width,height)-1);
    uint index=uint(xy.y)*width+uint(xy.x)+firstSample;
    return int((source.Load((index>>1)*4) >> (16*(index&1))) & 1023);
}
int edge(int2 origin,bool left,int x) {
    return pixel(origin + (left ? int2(-1,x) : int2(x,-1)));
}

[WaveSize(32)]
[numthreads(32,1,1)]
void main(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    int2 origin=int2(g.xy*8);
    uint offset=8*(firstCell+g.y*((width+7)/8)+g.x);
    uint bounds=cells.Load(offset);
    if ((bounds>>16)-(bounds&65535)<4) return;
    static const int slopes[8]={-8,-5,-2,0,2,5,8,12};
    int p=lane%16;
    int2 xy=2*int2(p%4,p/4)+1;
    int value=pixel(origin+xy);
    for (uint k=lane;k<256;k+=32) {
        uint mode=k/16;
        bool left=mode>=8;
        int2 uv=left ? xy.yx : xy;
        int z=max(-8,8*uv.x-slopes[mode%8]*(uv.y+1));
        int lo=z>>3;
        int a=edge(origin,left,lo), b=edge(origin,left,lo+1);
        residual[k]=float16_t(value-a-(((b-a)*(z&7)+4)>>3));
        basis[k]=float16_t((countbits(mode & uint(p)) & 1) ? -1 : 1);
    }
    GroupMemoryBarrierWithGroupSync();
    C satd=C::Splat(0);
    // Groupshared strides count elements, unlike ByteAddressBuffer strides.
    satd.MultiplyAccumulate(A::Load(residual,0,16,MatrixLayout::RowMajor),
                            B::Load(basis,0,16,MatrixLayout::RowMajor));
    satd.Store(coeff,0,16,MatrixLayout::RowMajor);
    GroupMemoryBarrierWithGroupSync();
    uint score=0;
    [unroll] for(uint j=0;j<16;++j) score+=uint(abs(coeff[p*16+j]));
    uint key=(score<<4)|uint(p);
    uint best=WaveActiveMin(key);
    uint next=WaveActiveMin(key==best ? 0xffffffffu : key);
    // The line-gain and high-pass values use only 10 bits per half word.
    if (!lane) cells.Store(offset+4,cells.Load(offset+4)|(((best&15)+1)<<10)|(((next&15)+1)<<26));
}
