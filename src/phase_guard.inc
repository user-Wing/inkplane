// Signed, phase-aware deringing/deblock. Each direction has banks at
// 4/8/16/32+ pixel phases, actual transform edges and phase-only positions.
// A second bank may recover coherent off-grid contour gradients.
constexpr int phaseGuardClasses=40,phaseGuardBytes=2*phaseGuardClasses;
static V phaseGuard(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* src,const V& data,bool contour,int workers=1) {
  static constexpr int levels[]{0,2,4,6,9,12,16,-1,-2,-3,-4};
  constexpr int nLevels=int(sizeof(levels)/sizeof(levels[0]));
  using Loss = array<array<I,nLevels>,phaseGuardClasses>;
  V table(phaseGuardBytes,0);
  if (!src) {
    ck(data.size()==phaseGuardBytes && *max_element(data.begin(),data.end())<nLevels);
    table=data;
  }
  vector<int16_t> diffs(size_t(w)*h);
  for (int axis=0;axis<2;++axis) for (int ring=contour;ring>=0;--ring) {
    fill(diffs.begin(),diffs.end(),0);
    const int across=axis?w:1, along=axis?1:w;
    const auto sample=[&](int p) {return readSample(raw.data(),p);};
    I loss[phaseGuardClasses][nLevels]{};
    const auto visit=[&](bool fit) {
      vector<Loss> stats(count_if(jobs.begin(),jobs.end(),[](const Job& j){return !j.component;}),Loss{});
      restoreRows(int(stats.size()),workers,[&](int first,int last) {
      for (int jobIndex=first;jobIndex<last;++jobIndex) {
        const auto& job=jobs[jobIndex];
        const auto r=job.rect;
        const int span=axis?r.h:r.w,n=axis?r.w:r.h;
        for (int a=ring?3:4;a+2<span;a+=ring?1:4) {
          if (ring && !(a&3)) continue;
          const int pitch=!(a&31)?3:!(a&15)?2:!(a&7)?1:0;
          for (int b=1+(fit && (a&2));b+1<n;b+=1+fit) {
            const int i=axis?b:a,j=axis?a:b,k=(r.y+j)*w+r.x+i;
            int z[6],g[5];
            for (int l=0;l<6;++l) z[l]=sample(k+(l-3)*across);
            for (int l=0;l<5;++l) g[l]=z[l+1]-z[l];
            const int gap=g[2],m=abs(gap),sg=gap<0?-1:1;
            if (m<3 || m>clamp(2*q/3+18,30,124)) continue;
            const auto edge=[&](int t) {return sample(t)-sample(t-across);};
            const int jitter=max(abs(edge(k-along)-gap),abs(edge(k+along)-gap));
            const int flank=max(abs(g[1]),abs(g[3]));
            if (ring ? (m<23 || jitter*2>m+6 || flank>m+3) : flank>m+16) continue;
            const bool marked=job.edgeW && (job.edges.at(size_t(j/4)*job.edgeW+i/4)&(axis?10:5));
            const int cls=(ring?32:8*pitch)+4*int(ring?m>=48:marked)+2*int(2*flank>m)+int(jitter>m/2+2);
            const int smooth=rnd(2*(g[1]+g[3])+g[0]+g[4],6);
            const int base=ring?gap:sg*clamp(m-sg*smooth,0,m);
            if (abs(base)<3) continue;
            const auto delta=[&](int t,int s) {
              const int step[6]={0,1,4,-4,-1,0};
              const int d=rnd(I(base)*step[t]*levels[s],128);
              return clamp(z[t]+d,0,1023)-z[t];
            };
            if (fit) {
              int target[6]; for (int t=0;t<6;++t) target[t]=readSample(src,k+(t-3)*across);
              for (int s=ring?7:1;s<nLevels;++s) {
                int d[6]; I cost=0;
                for (int t=0;t<6;++t) {d[t]=delta(t,s);cost+=I(d[t])*(d[t]+2*(z[t]-target[t]))*4;}
                for (int t=0;t<5;++t) {
                  const int dr=d[t+1]-d[t], sy=target[t+1]-target[t], err=g[t]-sy;
                  const int weight=t==2 ? abs(sy)<=8 ? 20 : 8 : 3;
                  cost+=I(weight)*dr*(dr+2*err);
                  if (abs(sy)>=48 && I(dr)*sy<0 && I(g[t]+dr)*sy<I(sy)*sy)
                    cost+=I(12)*abs(dr)*abs(sy);
                }
                stats[jobIndex][cls][s]+=cost;
              }
            } else if (const int s=table[axis*phaseGuardClasses+cls]) {
              for (int t=1;t<5;++t) diffs[k+(t-3)*across]+=int16_t(delta(t,s));
            }
          }
        }
      }
      });
      if (fit) for (const auto& part:stats) for (int c=0;c<phaseGuardClasses;++c)
        for (int s=0;s<nLevels;++s) loss[c][s]+=part[c][s];
    };
    if (src) {
      visit(true);
      for (int c=ring?32:0;c<(ring?40:32);++c)
        table[axis*phaseGuardClasses+c]=uint8_t(min_element(loss[c],loss[c]+nLevels)-loss[c]);
    }
    visit(false);
    for (int k=0;k<w*h;++k) if (diffs[k]) {
      const int v=clamp(sample(k)+diffs[k],0,1023);
      raw[2*k]=uint8_t(v); raw[2*k+1]=uint8_t(v>>8);
    }
  }
  return table;
}
