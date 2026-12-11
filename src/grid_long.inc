// Fit wider internal-grid stencils on actual leaf edges separately from
// phase-only positions. Charge 48 frame-local strengths, not source samples.
constexpr int gridLongClasses=24,gridLongSteps=8,gridLongBytes=2*gridLongClasses;
static V guardGridLong(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* orig,const V& params) {
  V result(gridLongBytes,0);
  if (!orig) {ck(params.size()==gridLongBytes && *max_element(params.begin(),params.end())<gridLongSteps);result=params;}
  static constexpr int taps[]={1,2,4,8,-8,-4,-2,-1};
  vector<int16_t> offsets(size_t(w)*h);
  for (int axis=0;axis<2;++axis) {
    if (axis) fill(offsets.begin(),offsets.end(),0);
    const int stride=axis?w:1,along=axis?1:w;
    const auto get=[&](int p){return readSample(raw.data(),p);};
    I loss[gridLongClasses][gridLongSteps]{};
    const auto scan=[&](bool fit) {
      for (const auto& job:jobs) if (!job.component) {
        const auto& r=job.rect;
        const int n=axis?r.h:r.w,len=axis?r.w:r.h;
        for (int a=4;a+3<n;a+=4) for (int b=1+(fit && ((a/4)&1));b+1<len;b+=1+fit) {
          const int x=r.x+(axis?b:a),y=r.y+(axis?a:b),p=y*w+x;
          int a0[8],d[7];
          for (int i=0;i<8;++i) a0[i]=get(p+(i-4)*stride);
          for (int i=0;i<7;++i) d[i]=a0[i+1]-a0[i];
          const int jump=d[3],m=abs(jump),sg=jump<0?-1:1;
          const int flank=max({abs(d[1]),abs(d[2]),abs(d[4]),abs(d[5])});
          if (m<3 || m>clamp(2*q/3+18,26,104) || flank>m+12) continue;
          const int slope=rnd(d[0]+d[1]+2*d[2]+2*d[4]+d[5]+d[6],8);
          const int base=sg*clamp(m-sg*slope,0,m);
          if (abs(base)<3) continue;
          const auto gap=[&](int a){return get(a)-get(a-stride);};
          const int jitter=max(abs(gap(p-along)-jump),abs(gap(p+along)-jump));
          const bool split=job.edgeW && (job.edges.at(size_t((y-r.y)/4)*job.edgeW+(x-r.x)/4)&(axis?10:5));
          const int cls=12*int(split)+4*min(2,3*flank/(m+1))+2*int(m>=21)+int(jitter>m/2+4);
          const auto step=[&](int i,int c){return rnd(I(taps[i])*base*c,128);};
          if (fit) {
            int s[8]; for (int i=0;i<8;++i) s[i]=readSample(orig,p+(i-4)*stride);
            for (int c=1;c<gridLongSteps;++c) {
              int k[8]; I add=0;
              for (int i=0;i<8;++i) {
                k[i]=clamp(a0[i]+step(i,c),0,1023)-a0[i];
                add+=I(k[i])*(k[i]+2*(a0[i]-s[i]));
              }
              for (int i=0;i<7;++i) {
                const int adj=k[i+1]-k[i],g=s[i+1]-s[i],diff=d[i]-g;
                const int weight=(i==3?(abs(g)<=8?18:6):abs(g)<=8?3:2);
                add+=I(adj)*(adj+2*diff)*weight;
                if (abs(g)>=48 && I(g)*adj<0 && abs(d[i]+adj)<abs(g)) add+=I(12)*abs(adj)*abs(g);
              }
              loss[cls][c]+=add;
            }
          } else if (const int c=result[gridLongClasses*axis+cls]) {
            for (int i=0;i<8;++i) offsets[p+(i-4)*stride]+=int16_t(step(i,c));
          }
        }
      }
    };
    if (orig) {
      scan(true);
      for (int i=0;i<gridLongClasses;++i) result[gridLongClasses*axis+i]=uint8_t(min_element(loss[i],loss[i]+gridLongSteps)-loss[i]);
    }
    scan(false);
    for (int i=0;i<w*h;++i) if (offsets[i]) {
      const int val=clamp(get(i)+offsets[i],0,1023);
      raw[2*i]=uint8_t(val);raw[2*i+1]=uint8_t(val>>8);
    }
  }
  return result;
}
