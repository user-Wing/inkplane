// Optional native-resolution contour correction after grid cleanup. A
// locally coherent gradient can be made steeper, not wider. The paired
// updates preserve DC exactly and cannot run outside the two reconstructed
// plateaus by more than two 10-bit codes. Tile joins are excluded here.
constexpr int contourClasses=12, contourSteps=5, contourBytes=2*contourClasses;
static V guardContours(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* orig,const V& params) {
  V chosen(contourBytes,0);
  if (!orig) {
    ck(params.size()==contourBytes && *max_element(params.begin(),params.end())<contourSteps);
    chosen=params;
  }
  for (int axis=0;axis<2;++axis) {
    const V before=raw;
    const int unit=axis?w:1,along=axis?1:w;
    const auto sample=[&](int p) { return readSample(before.data(),p); };
    I loss[contourClasses][contourSteps]{};
    const auto traverse=[&](bool fit) {
      for (const auto& job:jobs) if (!job.component) {
        const auto r=job.rect;
        const int across=axis?r.h:r.w, length=axis?r.w:r.h;
        for (int a=4;a<across-3;++a) {
          const int y=r.y+(axis?a:0),x=r.x+(axis?0:a);
          for (int b=fit?1+(a&1):1;b<length-1;b+=fit?2:1) {
            const int k=y*w+x+b*along;
            const int p=sample(k-unit),z=sample(k),d=z-p,sgn=d<0?-1:1,m=abs(d);
            if (m<max(15,q/8) || m>400) continue;
            const int l=sample(k-2*unit),u=sample(k+unit),L=sample(k-3*unit),U=sample(k+2*unit);
            const int s0=sgn*(p-l),s1=sgn*(u-z),total=sgn*(u-l);
            // Isolated gradient peaks only: no write overlap within an axis.
            if (m<=abs(z-u) || m<abs(p-l) || min(s0,s1)<-3 || total<max(40,m+4)) continue;
            const int ga=sgn*(sample(k-along)-sample(k-unit-along));
            const int gb=sgn*(sample(k+along)-sample(k-unit+along));
            if (min(ga,gb)<m/4 || max(ga,gb)>2*m+12) continue;
            const int e0=sgn*(p-L),e1=sgn*(U-z);
            const int border=min({m/3,(total-m)/2+2,max(0,min(e0,e1)+2),clamp(q/7,6,24),
                                  d>0?min(p,1023-z):min(1023-p,z)});
            if (border<2) continue;
            const int c=(a%4==0?6:0)+(m>=64?3:0)+int(2*m<total)+int(3*m<total);
            ck(c<contourClasses);
            const auto amount=[&](int level) { return sgn*rnd(border*level,contourSteps-1); };
            if (fit) {
              const int rp=readSample(orig,k-unit),rz=readSample(orig,k),g=rz-rp;
              const int f0=rp-readSample(orig,k-2*unit),f1=readSample(orig,k+unit)-rz;
              const int e=d-g,ep=(p-l)-f0,ez=(u-z)-f1;
              const int midWeight=abs(g)>=48?10:abs(g)<=12?8:3;
              for (int level=1;level<contourSteps;++level) {
                const int gap=amount(level),twice=2*gap;
                loss[c][level]+=I(gap)*(2*gap+2*((z-rz)-(p-rp)))*4
                  +I(twice)*(twice+2*e)*midWeight
                  +I(gap)*(2*gap-2*(ep+ez))*2;
                if (sgn*g<24 || (abs(g)<m && a%4==0)) loss[c][level]+=I(8)*abs(gap)*(m-min(m,sgn*g));
              }
            } else if (const int adj=amount(chosen[axis*contourClasses+c])) {
              raw[2*(k-unit)]=uint8_t(p-adj); raw[2*(k-unit)+1]=uint8_t((p-adj)>>8);
              raw[2*k]=uint8_t(z+adj); raw[2*k+1]=uint8_t((z+adj)>>8);
            }
          }
        }
      }
    };
    if (orig) {
      traverse(true);
      for (int c=0;c<contourClasses;++c) chosen[axis*contourClasses+c]=uint8_t(min_element(loss[c],loss[c]+contourSteps)-loss[c]);
    }
    traverse(false);
  }
  return chosen;
}
