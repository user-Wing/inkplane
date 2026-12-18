// Color-field finish. The support and its edge gate come entirely from
// decoded luma. Preserve uniform areas and never extrapolate onto flat sides.
static void finishColor(V& recon,int w,int h,int mode) {
  if(!mode)return;
  const int pitch=w+1;
  // Unsigned prefix differences wrap safely; a 17x17 window fits in 32 bits.
  vector<uint32_t> sum(size_t(pitch)*(h+1)),sq(sum.size());
  for (int y=0;y<h;++y) {
    uint32_t row=0,row2=0;
    for (int x=0;x<w;++x) {
      int v=getLE(recon,2*(size_t(y)*w+x),2);
      row+=v;row2+=v*v;
      size_t p=size_t(y+1)*pitch+x+1;
      sum[p]=sum[p-pitch]+row;sq[p]=sq[p-pitch]+row2;
    }
  }
  uint32_t rng=0x61c88647u;
  for (int y=2;y<h-2;++y) for (int x=2;x<w-2;++x) {
    auto window=[&](const vector<uint32_t>& a,int r) {
      size_t p=size_t(y-r)*pitch+x-r,t=p+size_t(2*r+1)*pitch;
      return int(a[t+2*r+1]-a[t]-a[p+2*r+1]+a[p]);
    };
    size_t p=2*(size_t(y)*w+x);
    int v=getLE(recon,p,2),m=window(sum,2),d=0;
    const int variance=25*window(sq,2)-m*m;
    if (variance>=9*625) {
      int limit=mode==4?2:mode==5?10:mode==6?12:mode==7?0:mode==8?4:6;
      int scale=mode==4?160:mode==5?65:mode==6?54:mode==8?110:80;
      d=clampi(rnd(25*v-m,scale),-limit,limit);
    } else if (mode>=2 && mode!=4 && mode!=8 && x>=8 && y>=8 && x+8<w && y+8<h) {
      int err=window(sum,8)-289*v;
      if (abs(err)<4*289 && (variance || err)) {
        // Up to one 10-bit level of triangular dither on shallow ramps.
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
        int noise=mode>=3 ? int(rng&255)-int((rng>>8)&255) : 0;
        d=clampi(rnd(154*err+289*noise,289*256),-2,2);
      }
    }
    v=clampi(v+d,0,1023);
    recon[p]=uint8_t(v);recon[p+1]=uint8_t(v>>8);
  }
}
