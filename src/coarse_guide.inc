// Cross-tile coarse luma field used only as a signalled macro predictor.
// The field is carried in the packet; no padding or source access on decode.
struct CoarseGuide {
  int cell=0, width=0, height=0, step=0;
  vector<uint16_t> levels;
  int prediction(int x,int y) const {
    const int span=2*cell, ax=2*x+1-cell, ay=2*y+1-cell;
    const int u=ax<0?-1:ax/span, v=ay<0?-1:ay/span;
    const int a=ax-u*span,b=ay-v*span;
    const auto c=[&](int xx,int yy) {
      return levels[size_t(clampi(yy,0,height-1))*width+clampi(xx,0,width-1)];
    };
    return min(1023,rnd(I(step)*(I(span-b)*((span-a)*c(u,v)+a*c(u+1,v))+
                         I(b)*((span-a)*c(u,v+1)+a*c(u+1,v+1))),I(span)*span));
  }
  int diffPred(int p) const {
    if (!p) return 0;
    if (p<width) return levels[p-1];
    if (!(p%width)) return levels[p-width];
    const int x=levels[p-1],y=levels[p-width],z=levels[p-width-1];
    return clampi(x+y-z,min(x,y),max(x,y));
  }
};
