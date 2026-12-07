// Process one frequency sublattice at a time. Only earlier stages and already
// visited positions contribute levels. The zigzag EOB remains explicit.
void progressiveCoeff(int bw,int bh,int s,const uint16_t* zz,int last,int* co,const int* qs) {
  uint8_t level[1024]{};
  for(int phase=0;phase<3;++phase) for(int k=last;k>=0;--k) {
    const int idx=zz[k], x=idx%bw, y=idx/bw;
    const int layer=(x&1)+(y&1);
    if(layer!=phase) continue;
    const auto at=[&](int u,int v){return unsigned(u)<unsigned(bw) && unsigned(v)<unsigned(bh) ? int(level[v*bw+u]):0;};
    int energy;
    if(layer==0) energy=at(x+2,y)+at(x,y+2)+at(x+2,y+2);
    else if(layer==1) energy=(x&1) ? at(x-1,y)+at(x+1,y) : at(x,y-1)+at(x,y+1);
    else energy=at(x-1,y)+at(x+1,y)+at(x,y-1)+at(x,y+1);
    const int d=x+y, band=d<=1 ? 0:d<=4 ? 1:d<=9 ? 2:3;
    // Reuse the fixed 16 x 5 x 3 probability-bank capacity in this syntax.
    const int ctx=CX_REV_BASE+((layer*4+band)*5+min(4,energy))*3;
    const int a=enc ? abs(co[idx]):0;
    io.bucket=B_SIG;
    if(k!=last && !io.bit(ctx,a!=0)) continue;
    io.bucket=B_LEVEL;
    int m=1;
    if(io.bit(ctx+1,a>1)) {
      m=2;
      if(io.bit(ctx+2,a>2)) m+=codeMagnitude(a-2,min(5,d));
    }
    io.bucket=B_SIGN;
    const int sign=io.bit(cxSign(idx),enc && co[idx]<0);
    co[idx]=signedLevel(m,sign,qs[idx]);
    level[idx]=uint8_t(min(3,m));
  }
}
