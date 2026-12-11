// Post-restoration guard for periodic sub-block discontinuities. Its two
// 8-byte per-axis banks are little unsigned integers (Q4, bounded to [0,12]).
// Actual transform/prediction leaf edges and grid-only positions are separate.
static V guardGrid(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* ref,const V& params) {
  V result(16,0);
  if (!ref) {
    ck(params.size()==16 && *max_element(params.begin(),params.end())<=12);
    result=params;
  }
  for (int axis=0;axis<2;++axis) {
    const V before=raw;
    const int across=axis?w:1, along=axis?1:w;
    const int tmax=axis?h:w, amax=axis?w:h;
    I loss[8][13]{};
    const auto visit=[&](bool fit) {
      for (const auto& job:jobs) if (!job.component) {
        const auto r=job.rect;
        const int tz=axis?r.y:r.x,to=axis?r.h:r.w,az=axis?r.x:r.y,ao=axis?r.w:r.h;
        for (int t=4;t<to && tz+t+2<tmax;t+=4) {
          const int want=axis?10:5;
          for (int p=0;p<ao;++p) {
            const int j=axis?t:p,i=axis?p:t;
            const int y=r.y+j,x=r.x+i,k=y*w+x;
            const int d0=readSample(before.data(),k-2*across),d1=readSample(before.data(),k-across);
            const int d2=readSample(before.data(),k),d3=readSample(before.data(),k+across);
            const int jump=d2-d1,flank=max(abs(d1-d0),abs(d3-d2));
            if (abs(jump)<3 || abs(jump)>clamp(2*q/3+16,28,104) || flank>abs(jump)+10) continue;
            const int u=az+p, a=u>=1 ? k-along : k,b=u+1<amax ? k+along : k;
            const auto diff=[&](int x){return readSample(before.data(),x)-readSample(before.data(),x-across);};
            const int slope=rnd(d1-d0+d3-d2,2),edge=jump-slope;
            if (abs(edge)<max(3,flank/2) || abs(diff(a)-diff(b))>abs(jump)+18) continue;
            const bool mark=job.edgeW && (job.edges.at(size_t(j/4)*job.edgeW+i/4)&want);
            const int mode=4*int(mark)+(flank*2>abs(jump)?2:0)+(abs(jump)>24?1:0);
            const int sgn=jump<0?-1:1;
            const int base=sgn*clamp(sgn*edge,0,abs(jump));
            if (!base) continue;
            if (fit) {
              const int p0=readSample(ref,k-across),p1=readSample(ref,k),em=p1-p0;
              for (int c=1;c<=12;++c) {
                const int d=rnd(I(c)*base,32);
                const int da=clamp(d1+d,0,1023)-d1, db=clamp(d2-d,0,1023)-d2;
                const int v=db-da, wgt=abs(em)<=8?4:2;
                loss[mode][c]+=I(da)*(da+2*(d1-p0))+I(db)*(db+2*(d2-p1)) + I(v)*(v+2*(jump-em))*wgt;
                if (abs(em)>=32 && (I(em)*v<0 && abs(jump+v)<abs(em))) loss[mode][c]+=I(8)*abs(em)*abs(v);
              }
            } else {
              const int d=rnd(I(result[8*axis+mode])*base,32);
              if (!d) continue;
              const int z0=clamp(d1+d,0,1023),z1=clamp(d2-d,0,1023);
              uint8_t* a=raw.data()+2*(k-across),*b=raw.data()+2*k;
              a[0]=uint8_t(z0); a[1]=uint8_t(z0>>8); b[0]=uint8_t(z1); b[1]=uint8_t(z1>>8);
            }
          }
        }
      }
    };
    if (ref) {
      visit(true);
      for (int k=0;k<8;++k) result[8*axis+k]=uint8_t(min_element(loss[k],loss[k]+13)-loss[k]);
    }
    visit(false);
  }
  return result;
}
