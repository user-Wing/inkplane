  // Encoder only. Never classify a coloured contour as flat noise.
  bool regional=false;
  int regionLambda(int x,int y,int base,int* spotCount=nullptr) const {
    int textured=0,flatNoise=0,stroke=0,spots=0,coloured=0,count=0;
    for (int j=y;j+16<=min(h,y+64);j+=16) for (int i=x;i+16<=min(w,x+64);i+=16) {
      I xx=0,xy=0,yy=0,hf=0;
      int lo=1023,hi=0,strong=0,white=0,cRange=0,cEdges=0;
      int uv[2][64],tile[16]{};
      for (int p=0;p<2;++p) {
        int a=1023,b=0;
        for (int t=0;t<64;++t) {
          auto ptr=aqChroma[p]+2*(size_t(j/2+t/8)*aqChromaStride+i/2+t%8);
          const int z=uv[p][t]=ptr[0]+ptr[1]*256;
          a=min(a,z);b=max(b,z);
          cEdges+=int(t%8 && abs(z-uv[p][t-1])>=24)+int(t>=8 && abs(z-uv[p][t-8])>=24);
        }
        cRange=max(cRange,b-a);
      }
      for (int v=0;v<16;++v) for (int u=0;u<16;++u) {
        const size_t k=size_t(j+v)*W+i+u;
        const int z=src[k],t=v/2*8+u/2;
        lo=min(lo,z);hi=max(hi,z);
        tile[v/4*4+u/4]+=z;
        white+=z>=940 && max(abs(uv[0][t]-512),abs(uv[1][t]-512))<=48;
        if (!u || !v) continue;
        const int dx=z-src[k-1],dy=z-src[k-W],dxy=dx-src[k-W]+src[k-W-1];
        xx+=dx*dx;yy+=dy*dy;xy+=dx*dy;hf+=dxy*dxy;
        strong+=(abs(dx)>=48)+(abs(dy)>=48);
      }
      // Tensor coherence >= 0.55. Both sides of each gradient are in the block.
      const bool directed=xx+yy && (double(xx-yy)*(xx-yy)+4.*xy*xy)>=.3025*(xx+yy)*(xx+yy);
      if (!directed && hi-lo<=128 && strong<5 && hf>=8100 && cRange<=28 && cEdges<3) {
        ++flatNoise;
        I variation=0;
        for (int t=0;t<16;++t) {
          if (t%4) variation+=I(tile[t]-tile[t-1])*(tile[t]-tile[t-1]);
          if (t>=4) variation+=I(tile[t]-tile[t-4])*(tile[t]-tile[t-4]);
        }
        textured+=variation>24*hf;
      }
      stroke+=directed && strong>=5 && hi-lo>=128;
      spots+=!directed && white>=4 && white<=166 && hi-lo>=140 && strong>=9;
      coloured+=cEdges>=3;
      ++count;
    }
    if (!count) return base;
    if (spotCount) *spotCount+=spots;
    if (flatNoise*4>=3*count && !stroke && !spots && !coloured)
      return textured*2>=flatNoise ? base*5/4 : base;
    if (max(stroke+spots,coloured)*4>=count) return base*7/8;
    return base;
  }
