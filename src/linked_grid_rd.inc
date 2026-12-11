  // Causal decoded neighbors across tile boundaries when the frame flag is
  // set. The entropy states and partitions remain per tile. This option
  // introduces a spatial dependency; tiles are not standalone access units.
  const uint8_t* linkedFrame=nullptr;
  const uint8_t* linkedSource=nullptr;
  int linkedStride=0, linkedX=0, linkedY=0, gridRd=0;
  bool leftReady(int x) const { return x>0 || (linkedFrame && linkedX>0); }
  bool topReady(int y) const { return y>0 || (linkedFrame && linkedY>0); }
  inline int linkedSample(const uint8_t* raw,int x,int y) const {
    const int gx=linkedX+min(x,w-1),gy=linkedY+min(y,h-1);
    if (!raw || gx<0 || gy<0) return (mx+1)/2;
    const auto* p=raw+2*(size_t(gy)*linkedStride+gx);
    return p[0]+256*p[1];
  }
  template<class Err> I causalGridLoss(int x,int y,int cw,int ch,Err diff) const {
    I loss=0;
    // Every pair belongs to its right/bottom sample, also across partition
    // trials; evaluating a split does not lose the edges newly created by it.
    for (int axis=0;axis<2;++axis) {
      const int end=axis?ch:cw,len=axis?cw:ch,lo=axis?y:x;
      for (int a=0;a<end;a+=4) {
        if (!lo && !a && !(linkedSource && (axis?linkedY:linkedX))) continue;
        for (int b=0;b<len;++b) {
          const int i=axis?b:a,j=axis?a:b;
          const int ix=x+i,iy=y+j,px=ix-int(!axis),py=iy-int(axis);
          const size_t idx=size_t(iy)*W+ix;
          const int prior=px<0 || py<0 ? linkedSample(linkedSource,px,py):src[size_t(py)*W+px];
          const int g=src[idx]-prior;
          const int wt=abs(g)<=8?2:abs(g)>=48?3:0;
          if (!wt) continue;
          const I ed=a ? diff(i-int(!axis),j-int(axis)):I(ref(px,py)-prior);
          const I d=diff(i,j)-ed;
          loss+=(d*d*gridRd*wt+128)/256;
        }
      }
    }
    return loss;
  }
