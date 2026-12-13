// ILB1 and ILB2 RGB8/10/16. All pitches/counts below are in half-resolution samples.
// Fitting is approximate; emission always uses the quantized integer coefficients.
#ifdef DIRECT_UPLOAD_11
Buffer<uint> streamIn : register(t2);
#endif
ByteAddressBuffer src : register(t0);
ByteAddressBuffer aux : register(t1);
RWByteAddressBuffer dst : register(u0);
cbuffer Params : register(b0) {
  uint W, H, band, cap, iteration, chunks, rows, stride;
};
// Before and after fitting, iteration holds the original sample precision.
// During emission rows and stride carry the ILB1 region grid.
#include "lossless_context.h"
int mag(uint a) {
  uint v=a+(iteration==16 ? 8 : 1);
  int b=firstbithigh(v);
  return b*8+(((v*8)>>b)&7);
}
int wrap(int x) { uint s=32-iteration; return (x << s) >> s; }
uint3 pairRGB(uint off, out int3 b) {
#ifdef DIRECT_UPLOAD_11
  uint i=off/4;
  uint3 v=uint3(streamIn[i],streamIn[i+1],streamIn[i+2]);
#else
  uint3 v=src.Load3(off);
#endif
  b=int3(v.z&65535,v.y>>16,v.z>>16);
  return uint3(v.x>>16,v.x&65535,v.y&65535);
}
void storePlane(uint offset,int3 v) {
  dst.Store(offset, v.x);
  dst.Store(offset+4*W*H, v.y-v.x);
  dst.Store(offset+8*W*H, v.z-v.x);
}
int3 fold(int3 x) {uint s=32-iteration; return (x<<s)>>s;}
[numthreads(256,1,1)]
void lift(uint i:SV_DispatchThreadID) {
  if(i>=W*H) return;
  uint off=12*(i+i/W*W);
  int3 b,e;
  int3 a=pairRGB(off,b),d=pairRGB(off+12*W,e);
  int mask=(1<<iteration)-1;
  b=fold(b-a); a=(a+(b>>1))&mask;
  e=fold(e-d); d=(d+(e>>1))&mask;
  d=fold(d-a); a=(a+(d>>1))&mask;
  e=fold(e-b); b=fold(b+(e>>1));
  storePlane(i*4,a); storePlane(i*4+12*W*H,b);
  storePlane(i*4+24*W*H,d); storePlane(i*4+36*W*H,e);
}
int px(uint i) {return asint(src.Load(4*i));}
uint groupId(uint i,bool detail) {
  int dx=0,dy=0,green=0;
  [unroll] for(uint c=0;c<3;c++) {
    int a=px(i),l=px(i-1),t=px(i-W),tl=px(i-W-1);
    dx+=detail ? abs(a-l)+abs(a-px(i+1)) : abs(t-tl)+abs(t-px(i-W+1));
    dy+=detail ? abs(a-t)+abs(a-px(i+W)) : abs(l-tl)+abs(l-t);
    if(!c) green=dx+dy;
    i+=W*H;
  }
  int level=clamp((int)firstbithigh(1+((dx+dy)>>(iteration==16 ? 6 : 0)))-2,0,7);
  return 4*level+2*(2*green<dx+dy)+(dx>dy);
}
[numthreads(256,1,1)]
void classify(uint i:SV_DispatchThreadID) {
  if(i>=W*H) return;
  uint x=i%W,y=i/W;
  if(x<2||x>=W-2||y<2||y>=H-2) dst.Store(4*i,0xffffffff);
  else dst.Store(4*i,groupId(i,false)|(groupId(i,true)<<8));
}

#if defined(gather_ENTRY) || defined(emit_ENTRY)
struct State {
  uint n,offset;
  int3 hi,lo;
  uint pending;
};
void tap(inout State s,int value) {
#ifdef gather_ENTRY
  uint h=f32tof16(clamp((float)value*(1u<<(16-iteration)),-65504.,65504.));
  if(s.n&1) dst.Store(s.offset+2*(s.n-1),s.pending|(h<<16));
  else s.pending=h;
#else
  int3 a=asint(aux.Load3(s.offset+12*s.n));
  // Split before multiplication to keep both sums exact in signed 32 bits.
  s.hi+=a*(value>>9);
  s.lo+=a*(value&511);
#endif
  s.n++;
}
void stencil(uint i,inout State s) {
  [loop] for(uint j=0;j<=band;++j) {
    int r=j && j!=band?1:2;
    [loop] for(uint c=0;c<3;c++) {
      uint p=i+(3*j+c)*W*H;
      int ref=j?0:px(band?p:p-1);
      [loop] for(int y=-r;y<=(j==band?0:r);y++)
        [loop] for(int x=-r;x<=(j==band && y==0?-1:r);x++) tap(s,px(p+y*W+x)-ref);
      if(j==0) {
        int l=px(p-1),t=px(p-W),tl=px(p-W-1);
        tap(s,clamp(l+t-tl,min(l,t),max(l,t))-ref);
        if(band) {
          int dx=px(p+1)-ref,dy=px(p+W)-ref;
          tap(s,clamp(ref-l,min(0,dx),max(0,dx)));
          tap(s,clamp(ref-t,min(0,dy),max(0,dy)));
        }
      }
    }
  }
  [unroll] for(uint k=0;k<3;k++) {
    uint p=i+(3*band+k)*W*H;
    tap(s,px(p)-(band?0:px(p-1)));
  }
}
#ifdef gather_ENTRY
[numthreads(128,1,1)]
void gather(uint i:SV_DispatchThreadID) {
#ifdef DIRECT_UPLOAD_11
  uint p=streamIn[i+(band?32*cap:0)];
#else
  uint p=aux.Load(4*(i+(band?32*cap:0)));
#endif
  // A class is a dense prefix followed by padding. Mark padding in the last
  // unused word so the matrix kernel can stop at the first empty 16-row tile.
  if(!p) { for(uint t=0;t<stride;t+=4) dst.Store2((i*stride+t)*2,uint2(0,0));return;}
  dst.Store((i+1)*stride*2-4,p);
  State s=(State)0;
  s.offset=i*stride*2;
  stencil(p,s);
  if(s.n&1) dst.Store(s.offset+2*(s.n-1),s.pending);
}
#else

[numthreads(128,1,1)]
void emit(uint i:SV_DispatchThreadID) {
  if(i>=W*H) return;
  uint x=i%(W/rows),y=(i/W)%(H/stride);
  bool inner=x>=2&&x<W/rows-2&&y>=2&&y<H/stride-2;
  int3 correction=0;
  if(inner) {
    State s=(State)0;
    s.offset=(32*band+groupId(i,band!=0))*192*12;
    stencil(i,s);
    correction=(s.hi+((s.lo+1024)>>9))>>2;
  }
  [unroll] for(uint c=0;c<3;c++) {
    uint p=i+(3*band+c)*W*H;
    int pred,grad=0;
    if(inner) {
      pred=correction[c]+(band?0:px(p-1));
      uint z=i+c*W*H;
      grad=band ? abs(2*px(z)-px(z-1)-px(z+1))+abs(2*px(z)-px(z-W)-px(z+W))
         : abs(px(z-1)-px(z-W))+abs(px(z-W-1)-px(z-1))+abs(px(z-W)-px(z+1-W));
    } else {
      int l=x?px(max(p,1u)-1):0, t=y?px(max(p,W)-W):l, tl=x&&y?px(max(p,W+1)-W-1):0;
      pred=clamp(l+t-tl,min(l,t),max(l,t));
    }
    uint context=inner?(mag(abs(correction[c])) | (mag(grad)<<8)):0;
    dst.Store(4*(3*(band*W*H+i)+c), (context<<16)|((px(p)-pred)&65535));
  }
}
#endif
#endif

float4 unpack4(uint2 v) {return f16tof32(uint4(v.x,v.x>>16,v.y,v.y>>16)&65535);}
[numthreads(128,1,1)]
void reweight(uint i:SV_DispatchThreadID) {
  uint first=i*stride*2, model=(i/cap+32*band)*192*12;
  if(!src.Load(first+stride*2-4)) {dst.Store(4*i,0); return;}
  float3 e=0;
  [loop] for(uint j=0;j<rows;j+=2) {
    uint v=src.Load(first+2*j);
    e+=f16tof32(v&65535)*asfloat(aux.Load3(model+12*j));
    e+=f16tof32(v>>16)*asfloat(aux.Load3(model+12*j+12));
  }
  float size=32+dot(abs(e),float3(1,1,1));
  dst.Store(4*i,asuint(iteration?1024/(size*size):1/size));
}

// Upper-triangular X' W X. Each lane accumulates a 4x4 block.
// Padded shared rows avoid bank conflicts on column fetches.
groupshared float4 A[16][17], B[16][17];
[numthreads(16,16,1)]
void gram(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID) {
  uint bx=g.x*64, by=g.y*64;
  if(bx>by||by>=rows) return;
  uint part=g.z;
  uint first=part*(cap/chunks);
  float4 acc[4]; [unroll] for(uint v=0;v<4;v++) acc[v]=0;
  for(uint k=0;k<cap/chunks;k+=16) {
    if(!aux.Load(4*(first+k))) break;
    uint r=first+k+t.y;
    float wt=asfloat(aux.Load(4*r));
    uint base=r*stride*2+t.x*8;
    A[t.y][t.x]=unpack4(src.Load2(base+2*bx))*wt;
    B[t.y][t.x]=unpack4(src.Load2(base+2*by));
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint z=0;z<16;z++){
      float4 a=A[z][t.y], b=B[z][t.x];
      [unroll] for(uint v=0;v<4;v++) acc[v]=mad(b,a[v],acc[v]);
    }
    GroupMemoryBarrierWithGroupSync();
  }
  uint start=(part*stride+bx+4*t.y)*stride+by+4*t.x;
  [unroll] for(uint l=0;l<4;l++) dst.Store4(4*(start+l*stride),asuint(acc[l]));
}
[numthreads(256,1,1)]
void reduceGram(uint i:SV_DispatchThreadID) {
  uint block=stride*stride;
  uint addr=((i*4/block)*chunks)*block+(i*4)%block;
  float4 total=0;
  for(uint k=0;k<chunks;k++) total+=asfloat(src.Load4(4*(addr+k*block)));
  dst.Store4(16*i,asuint(total));
}

// For rank x+2y the three causal neighbours are on ranks r-1 and r-2.
// Each channel, band and rectangle has its own independent wavefront.
groupshared uint hist[3][540];
[numthreads(288,1,1)]
void waveAvg(uint id:SV_GroupID,uint tid:SV_GroupIndex) {
  uint w=W/rows,h=H/stride,tile=id/12;
  uint start=(tile%rows)*w+(tile/rows)*h*W+(id%12/3)*W*H;
  for(uint d=0;d<w+2*(h-1);d++) {
    [unroll] for(uint k=0;k<2;k++){
      uint y=k*288+tid,x=d-2*y;
      if(y<h && x<w) {
        uint prev=(d+2)%3,older=(d+1)%3,top=max(y,1u)-1;
        uint l=x?hist[prev][y]:0,t=y?hist[older][top]:0,tr=y && x+1<w?hist[prev][top]:0;
        uint avg=(3*l+3*t+2*tr+4)>>3;
        uint addr=4*(3*(start+y*W+x)+id%3);
        int e=wrap(asint(src.Load(addr)));
        hist[d%3][y]=(avg+abs(e))>>1;
        dst.Store(addr,avg);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }
}
[numthreads(256,1,1)]
void activityMap(uint i:SV_DispatchThreadID) {
  if(i>=3*W*H) return;
  uint a=0;
  [unroll] for(uint b=0;b<4;b++){
    uint offset=4*(i+b*W*H*3);
    uint avg=aux.Load(offset), e=abs(wrap(asint(src.Load(offset))));
    a=b ? (a+2*e)/3 : (avg+e)/4;
    dst.Store(offset,avg|(a<<16));
  }
}

uint activityAt(uint i) {return aux.Load(4*i)>>16;}
[numthreads(128,1,1)]
void tokens(uint i:SV_DispatchThreadID) {
  if(i>=3*W*H) return;
  uint N=W*H,w=W/rows,h=H/stride,planeSize=3*N;
  uint p=i/3,c=i%3,x=p%W,y=p/W,tile=(y/h)*rows+x/w;
  x%=w; y%=h;
  uint pos=3*(x+y*w)+c+tile*12*w*h;
  [unroll] for(uint b=0;b<4;b++) {
    uint j=i+planeSize*b;
    uint info=src.Load(4*j),avg=aux.Load(4*j)&65535;
    int e=wrap(asint(info));
    uint green=abs(wrap(asint(src.Load(4*(j-c)))));
    int ctx,legacy;
    int bias=iteration==8 ? 0 : 2*(int(iteration)-12);
    if(x>=2&&x<w-2&&y>=2&&y<h-2) {
      int guide=0;
      if(b) {
        uint a=max(j,planeSize)-planeSize;
        guide=mag((4*activityAt(a)+activityAt(a+3)+activityAt(max(j,3u)-3)+activityAt(a+3*W)+activityAt(max(j,3*W)-3*W))/8);
      }
      uint red=abs(wrap(asint(src.Load(4*(j-c+1)))));
      uint greenAvg=aux.Load(4*(j-c))&65535;
      int local=mag(avg),correction=(info>>16)&255,edge=info>>24;
      ctx=ilbLevel(3*b+c,local,guide,correction,edge,mag(green),mag(red),mag(greenAvg));
      uint prev=max(j,3u)-3;
      uint last=((aux.Load(4*prev)&65535)+abs(wrap(asint(src.Load(4*prev)))))>>1;
      int v=(b?6:10)*local+5*guide+2*mag(c?green:last)+2*correction+edge;
      legacy=clamp(((v+32)>>6)-bias,0,15);
    } else {
      uint a=activityAt(max(j,planeSize)-planeSize);
      uint level=b?(2*avg+a+1)/3:avg;
      if(c) level=(3*level+green+2)/4;
      uint v=level+1; int lg=firstbithigh(v);
      int m=min(23,2*lg+int(((v*2)>>lg)&1));
      legacy=ctx=clamp(m-bias,0,15);
    }
    if(iteration!=16) ctx=legacy;
    uint u=(e<<1)^(e>>31),shift=firstbithigh(u|15)-3;
    uint s=shift*8+(u>>shift);
    dst.Store(4*(pos+b*3*w*h),((16*(3*b+c)+ctx)<<24)|(s<<16)|(legacy<<12)|(u&4095));
  }
}
