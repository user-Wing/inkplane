// X' W X = (sqrt(W) X)' (sqrt(W) X). Only fitting uses half precision.
// Each wave owns a 32 x 32 tile and accumulates in FP32.
#include <dx/linalg.h>
#define TILE 2
using namespace dx::linalg;
ByteAddressBuffer src : register(t0);
ByteAddressBuffer aux : register(t1);
RWByteAddressBuffer dst : register(u0);
cbuffer Params : register(b0) {
  uint W, H, band, cap, iteration, chunks, rows, stride;
};
using A = Matrix<ComponentType::F16,16,16,MatrixUse::A,MatrixScope::Wave>;
using B = Matrix<ComponentType::F16,16,16,MatrixUse::B,MatrixScope::Wave>;
using D = Matrix<ComponentType::F32,16,16,MatrixUse::Accumulator,MatrixScope::Wave>;
[WaveSize(32)]
[numthreads(32,1,1)]
void gramMatrix(uint3 g:SV_GroupID) {
  uint bx=g.x*16*TILE, by=g.y*16*TILE;
  if (bx>by || by>=rows) return;
  uint first=g.z*(cap/chunks);
  D acc[TILE][TILE];
  [unroll] for(uint i=0;i<TILE;++i) [unroll] for(uint j=0;j<TILE;++j)
    acc[i][j]=D::Splat(0.0);
  [loop] for(uint k=0;k<cap/chunks;k+=16) {
    uint p=first+k;
    if(!aux.Load(4*p)) break;
    A a[TILE]; B b[TILE];
    [unroll] for(uint i=0;i<TILE;++i) {
      a[i]=A::Load(src,2*(p*stride+bx+16*i),2*stride,MatrixLayout::ColMajor);
      b[i]=B::Load(src,2*(p*stride+by+16*i),2*stride,MatrixLayout::RowMajor);
      [unroll] for(uint t=0;t<8;++t) {
        float wa=sqrt(asfloat(aux.Load(4*(p+a[i].GetCoordinate(t).y))));
        float wb=sqrt(asfloat(aux.Load(4*(p+b[i].GetCoordinate(t).x))));
        a[i].Set(t,float16_t(float(a[i].Get(t))*wa));
        b[i].Set(t,float16_t(float(b[i].Get(t))*wb));
      }
    }
    [unroll] for(uint i=0;i<TILE;++i) [unroll] for(uint j=0;j<TILE;++j)
      acc[i][j].MultiplyAccumulate(a[i],b[j]);
  }
  [unroll] for(uint i=0;i<TILE;++i) [unroll] for(uint j=0;j<TILE;++j)
    acc[i][j].Store(dst,4*((g.z*stride+bx+16*i)*stride+by+16*j),4*stride,MatrixLayout::RowMajor);
}

// Each class stores only its upper triangle, rounded to float4 lanes.
[numthreads(256,1,1)]
void reducePacked(uint i:SV_DispatchThreadID) {
  uint q = stride / 4, cls = i / (stride * q);
  uint r = (i / q) % stride, c = i % q;
  uint rowGroup = r / 4;
  if (c < rowGroup) return;
  uint addr = (cls * chunks * stride + r) * q + c;
  float4 total = 0;
  for(uint k=0;k<chunks;k++) total += asfloat(src.Load4(16*(addr+k*stride*q)));
  uint skip = 2*rowGroup*(rowGroup-1) + (r%4+1)*rowGroup;
  uint packed = cls * stride * (q + 1) / 2 + r*q + c - skip;
  dst.Store4(16*packed,asuint(total));
}
