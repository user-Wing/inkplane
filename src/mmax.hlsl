// Four 192 -> 64 -> 64 -> 11 residual predictors, one per wavelet band.
// Only the quantized fitted weights enter the stream. All offsets below are floats.
ByteAddressBuffer samples : register(t0);
RWByteAddressBuffer state : register(u0);
cbuffer Params : register(b0) {
  uint count, first, layer;
  float rate;
};
static const uint B=512, W=272*64, H=12*W;
uint base(uint g) { return H+g*B*272; }
float4 unpack(uint a) {
  uint2 x=samples.Load2(a*2);
  return float4(f16tof32(x.x),f16tof32(x.x>>16),f16tof32(x.y),f16tof32(x.y>>16));
}
float4 load4(uint a) { return asfloat(state.Load4(4*a)); }
void save4(uint a,float4 x) { state.Store4(4*a,asuint(x)); }
float4 slope(float4 x) {
  float4 d=saturate(1-x*x);
  return d*sqrt(d);
}

groupshared float4 leftTile[16][17], rightTile[16][17];
void hidden(uint3 group,uint2 t,bool back) {
  uint g=group.z, r=group.y*64+t.y*4, c=t.x*4;
  uint k0=g*W+(layer?192*64:0), h=base(g);
  float4 v[4];
  v[0]=v[1]=v[2]=v[3]=0;
  for(uint k=0;k<(layer?64:192);k+=16) {
    uint i=r+t.x/4, off=k+(t.x%4)*4;
    leftTile[t.y][t.x]=layer ? load4(h+(back?128*B:0)+i*64+off) : unpack((g*count+first+i)*196+off);
    if(back) {
      [unroll] for(uint l=0;l<4;l++)
        rightTile[t.y][t.x][l]=asfloat(state.Load(4*(k0+(c+l)*64+k+t.y)));
    } else rightTile[t.y][t.x]=load4(k0+(k+t.y)*64+c);
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint a=0;a<16;a++){
      [unroll] for(uint j=0;j<4;j++)v[j]=mad(leftTile[t.y][4*j+a/4][a%4],rightTile[a][t.x],v[j]);
    }
    GroupMemoryBarrierWithGroupSync();
  }
  [unroll] for(uint j=0;j<4;j++){
    uint a=h+(r+j)*64+c;
    if(back) save4(a+192*B,(v[j]+load4(a+128*B))*slope(load4(a)));
    else {
      float4 x=v[j]+(layer?load4(a):0);
      save4(a+layer*64*B,x*rsqrt(1+x*x));
    }
  }
}
[numthreads(16,16,1)]
void mmForward(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID) { hidden(g,t.xy,false); }
[numthreads(16,16,1)]
void mmBackward(uint3 g:SV_GroupID,uint3 t:SV_GroupThreadID) { hidden(g,t.xy,true); }

groupshared float4 head[11][16];
[numthreads(64,1,1)]
void mmLoss(uint3 group:SV_GroupID,uint t:SV_GroupIndex) {
  uint g=group.z, i=group.x*64+t, h=base(g);
  for(uint q=t;q<11*16;q+=64)head[q/16][q%16]=load4(g*W+256*64+4*q);
  GroupMemoryBarrierWithGroupSync();
  float4 y[16];
  [unroll] for(uint u=0;u<16;u++) y[u]=load4(h+64*(B+i)+4*u);
  float z[11],d[12];
  [unroll] for(uint o=0;o<11;o++){
    z[o]=0;
    [unroll] for(uint k=0;k<16;k++)z[o]+=dot(y[k],head[o][k]);
  }
  float3 target=unpack((g*count+first+i)*196+192).xyz;
  float3 lead=0;
  [unroll] for(uint c=0;c<3;c++){
    float spread=abs(lead.x)-.65;
    float mu=z[c]+(c?z[5+c]*lead.x:0)+(c==2?z[8]*lead.y:0);
    float inv=exp2(-clamp(z[3+c]+(c?z[8+c]*spread:0),-4,4));
    float e=(target[c]-mu)*inv;
    float w=5/(3+e*e);
    d[c]=clamp(w*e*inv,-3,3);
    d[3+c]=(w*e*e-1)*.7;
    if(c) { d[5+c]=d[c]*lead.x; d[8+c]=d[3+c]*spread; }
    if(c==2)d[8]=d[c]*lead.y;
    lead[c]=clamp(e,-3,3);
  }
  d[11]=0;
  [unroll] for(uint k=0;k<16;k++){
    float4 e=0;
    [unroll] for(uint j=0;j<11;j++) e=mad(d[j],head[j][k],e);
    save4(h+64*(2*B+i)+k*4,e*slope(y[k]));
  }
  uint pos=h+B*256+i*16;
  [unroll] for(uint j=0;j<3;j++)save4(pos+4*j,float4(d[4*j],d[4*j+1],d[4*j+2],d[4*j+3]));
  save4(pos+12,0);
}

// Each group owns a disjoint 32x32 tile of X' dY. The last group updates
// the transposed head, using its padded 16-wide gradient rows.
[numthreads(8,8,1)]
void mmAdam(uint3 group:SV_GroupID,uint3 t:SV_GroupThreadID) {
  uint g=group.z,r=group.y*32,c=group.x*32+t.x*4,h=base(g);
  float4 sum[4];
  sum[0]=sum[1]=sum[2]=sum[3]=0;
  [loop] for(uint k=0;k<B;k+=16) {
    [unroll] for(uint l=0;l<2;l++){
      uint i=t.y+l*8, a=k+i;
      if(r<192)leftTile[i][t.x]=unpack((g*count+first+a)*196+r+4*t.x);
      else if(r<256)leftTile[i][t.x]=load4(h+a*64+r-192+4*t.x);
      else leftTile[i][t.x]=load4(h+256*B+a*16+4*(t.x%4));
      rightTile[i][t.x]=load4(h+(r<192?192:r<256?128:64)*B+a*64+c);
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint a=0;a<16;a++){
      float4 x=leftTile[a][t.y],y=rightTile[a][t.x];
      [unroll] for(uint j=0;j<4;j++)sum[j]=mad(x[j],y,sum[j]);
    }
    GroupMemoryBarrierWithGroupSync();
  }
  if(r==256 && t.y>=4)return;
  [unroll] for(uint j=0;j<4;j++){
    uint a=g*W+(r+t.y*4+j)*64+c;
    float4 d=sum[j]/B;
    float4 m=lerp(load4(a+4*W),d,.1);
    float4 v=lerp(load4(a+8*W),d*d,.01);
    save4(a+4*W,m);
    save4(a+8*W,v);
    save4(a,clamp(load4(a)+rate*m*rsqrt(v+1e-12),-2,2));
  }
}
