// Color-field finish. The support and its edge gate come entirely from
// decoded luma. Preserve uniform areas and never extrapolate onto flat sides.
static void finishDetail(V& recon,int w,int h,int gain,int radius,int limit,int variant) {
  const int pitch=w+1;
  vector<I> sum(size_t(pitch)*(h+1)),sq(sum.size());
  for (int y=0;y<h;++y) {
    I row=0,row2=0;
    for (int x=0;x<w;++x) {
      int v=getLE(recon,2*(size_t(y)*w+x),2);
      row+=v;row2+=v*v;
      size_t p=size_t(y+1)*pitch+x+1;
      sum[p]=sum[p-pitch]+row;sq[p]=sq[p-pitch]+row2;
    }
  }
  uint32_t rng=0x61c88647u;
  for (int y=2;y<h-2;++y) for (int x=2;x<w-2;++x) {
    auto window=[&](const vector<I>& a,int r) {
      size_t p=size_t(y-r)*pitch+x-r,t=p+size_t(2*r+1)*pitch;
      return int(a[t+2*r+1]-a[t]-a[p+2*r+1]+a[p]);
    };
    size_t p=2*(size_t(y)*w+x);
    int v=getLE(recon,p,2),m=window(sum,2),d=0;
    const int variance=25*window(sq,2)-m*m;
    if (variance>=9*625) {
      const int r=min({radius,x,y,w-1-x,h-1-y}),n=(2*r+1)*(2*r+1);
      int e=n*v-window(sum,r);
      int a=rnd(I(gain)*e,100*n);
      if(variant==1) {
        int cap=variance>6400*625?4:variance>900*625?8:limit;
        a=clampi(a,-cap,cap);
      } else if(variant==2) {
        a=rnd(I(gain)*(I(window(sum,1))*n-9*window(sum,r)),900*n)+rnd(25*v-m,100);
      } else if(variant==3) {
        int b=9*v-window(sum,1);
        if(b*I(e)<0) a=rnd(b,32);
        else if(abs(b)*n<abs(e)*2) a=rnd(a,2);
      }
      d=clampi(a,-limit,limit);
    } else if (x>=8 && y>=8 && x+8<w && y+8<h) {
      int err=window(sum,8)-289*v;
      if (abs(err)<4*289 && (variance || err)) {
        // Up to one 10-bit level of triangular dither on shallow ramps.
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
        int noise=int(rng&255)-int((rng>>8)&255);
        d=clampi(rnd(154*err+289*noise,289*256),-2,2);
      }
    }
    v=clampi(v+d,0,1023);
    recon[p]=uint8_t(v);recon[p+1]=uint8_t(v>>8);
  }
}
