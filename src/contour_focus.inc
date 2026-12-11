// Post phase-cleanup, transfer existing gradient toward a local maximum.
// Orient the support along a reconstructed contour (including +/-45 deg)
// and change only the adjacent pair. Outside the measured shoulder bounds
// the tool cannot create new extrema or push pixels beyond legal range.
constexpr int focusClasses=24,focusBytes=2*focusClasses;
static V focusContours(V& raw,int w,int h,const vector<Job>& jobs,int q,
                       const uint8_t* orig,const V& control) {
  constexpr int gains[]={0,1,2,3,4};
  V table(focusBytes,0);
  if (!orig) {
    ck(control.size()==focusBytes && *max_element(control.begin(),control.end())<5);
    table=control;
  }
  for (int axis=0;axis<2;++axis) {
    const auto prior=raw;
    const int normal=axis?w:1,tangent=axis?1:w;
    const int bound=clamp(q/6,8,24);
    const auto r=[&](int i) { return readSample(prior.data(),i); };
    I loss[focusClasses][5]{};
    const auto traverse=[&](bool fit) {
      for (const auto& job:jobs) if (!job.component) {
        const auto t=job.rect;
        const int n=axis?t.h:t.w,len=axis?t.w:t.h;
        const int base=t.y*w+t.x;
        for (int a=4;a+3<n;++a) for (int b=1+(fit && (a&1));b+1<len;b+=1+fit) {
          const int p=base+a*normal+b*tangent;
          const int l=r(p-normal),v=r(p),gp=v-l,m=abs(gp),sg=gp<0?-1:1;
          if (m<14 || m>448) continue;
          const int l2=r(p-2*normal),v2=r(p+normal);
          const int f0=sg*(l-l2),f1=sg*(v2-v);
          if (f0<2 || f1<2 || f0>=m || f1>m) continue;
          const int cap=min({f0,f1,bound,(m+3)/3});
          if (cap<2) continue;
          const auto objective=[&](int shift) {
            const int t=tangent+shift*normal;
            const int dl=sg*(r(p-t)-r(p-t-normal));
            const int dr=sg*(r(p+t)-r(p+t-normal));
            const int track=abs(dl-m)+abs(dr-m);
            const int lo=abs(r(p-t-normal)-l)+abs(r(p+t-normal)-l);
            const int hi=abs(r(p-t)-v)+abs(r(p+t)-v);
            return 2*track+lo+hi;
          };
          const int straight=objective(0), tilted=min(objective(-1),objective(1));
          const int variation=min(straight,tilted);
          if (variation>4*m+16) continue;
          const int mag=m>=80 ? 2 : m>=32 ? 1 : 0;
          const int cls=8*mag+4*int((a&3)==0)+2*int(variation>m+12)+int(min(f0,f1)*5>m);
          const auto shift=[&](int s) {return sg*rnd(gains[s]*cap,4);};
          if (fit) {
            const int u=readSample(orig,p-normal),z=readSample(orig,p),g=z-u;
            const int g0=u-readSample(orig,p-2*normal),g1=readSample(orig,p+normal)-z;
            const int e=gp-g,e0=(l-l2)-g0,e1=(v2-v)-g1;
            const int weight=abs(g)<=8 ? 22 : abs(g)>=48 ? 12 : 6;
            for (int s=1;s<5;++s) {
              const int adj=shift(s),dd=2*adj;
              I cost=4*I(adj)*(2*adj+2*((v-z)-(l-u)))+I(weight)*dd*(dd+2*e)
                     +4*I(adj)*(2*adj-2*(e0+e1));
              if (sg*g<16) cost+=I(18)*abs(adj)*(16-sg*g);
              loss[cls][s]+=cost;
            }
          } else if (const int d=shift(table[axis*focusClasses+cls])) {
            // Dominant-pair gating breaks adjacent equal maxima left to right.
            raw[2*(p-normal)]=uint8_t(l-d); raw[2*(p-normal)+1]=uint8_t((l-d)>>8);
            raw[2*p]=uint8_t(v+d); raw[2*p+1]=uint8_t((v+d)>>8);
          }
        }
      }
    };
    if (orig) {
      traverse(true);
      for (int c=0;c<focusClasses;++c)
        table[axis*focusClasses+c]=uint8_t(min_element(loss[c],loss[c]+5)-loss[c]);
    }
    traverse(false);
  }
  return table;
}
