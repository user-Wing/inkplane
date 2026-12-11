// After restoration, compensate only along actual tile joins. A 2-bit code
// per 8-pixel run selects the same bounded stencil at reconstruction. 1=weak,
// 2=medium, 3=strong. Selection considers the true edge sign and amplitude.
static V finalSeams(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* ref,const V& guide) {
  V map;
  size_t idx=0;
  for (int axis=0;axis<2;++axis) {
    const int step=axis?w:1;
    const V src=raw;
    for (const auto& job:jobs) if (!job.component && (axis?job.rect.y:job.rect.x)>0) {
      const auto r=job.rect;
      const int line=axis?r.y:r.x,end=axis?r.w:r.h,limit=axis?h:w;
      for (int pos=0;pos<end;pos+=8) {
        const int count=min(8,end-pos);
        array<I,4> best={0,I(q)*q/512,I(q)*q/320,I(q)*q/256};
        int values[8][8]{},delta[8][4][8]{},pp[8]{};
        for (int i=0;i<count;++i) {
          const int x=r.x+(axis?pos+i:0),y=r.y+(axis?0:pos+i);
          const int k=y*w+x; pp[i]=k;
          if (line<4 || line+3>=limit) continue;
          auto* a=values[i];
          for (int j=0;j<8;++j) a[j]=readSample(src.data(),k+(j-4)*step);
          const int jmp=a[4]-a[3], g0=a[3]-a[2],g1=a[5]-a[4];
          const int base=rnd(g0+g1,2), excess=jmp-base;
          const int span=max({abs(g0),abs(g1),abs(a[2]-a[1]),abs(a[6]-a[5])});
          const int cap=clamp(q*3/5+12,34,94);
          // When a real contour is obviously present, the code cannot move or
          // flatten it. Slope/contrast gate bounds small incorrect proposals.
          if (abs(jmp)>cap || abs(excess)<max(3,span/2) || span>cap/2) continue;
          const int taper[8]={1,2,4,8,-8,-4,-2,-1};
          for (int v=1;v<=3;++v) {
            const int c=clamp(rnd(excess*(v+1),8),-abs(jmp)/2,abs(jmp)/2);
            for (int j=0;j<8;++j) delta[i][v][j]=clamp(a[j]+rnd(c*taper[j],8),0,1023)-a[j];
          }
          if (!ref) continue;
          int orig[8];
          for (int j=0;j<8;++j) orig[j]=readSample(ref,k+(j-4)*step);
          const int g=orig[4]-orig[3];
          for (int v=1;v<=3;++v) {
            const auto* d=delta[i][v];
            for (int j=0;j<8;++j) best[v]+=I(d[j])*(d[j]+2*(a[j]-orig[j]));
            const int k=d[4]-d[3];
            best[v]+=I(k)*(k+2*(jmp-g))*(abs(g)<=8?8:4);
            if (abs(g)>=40 && I(g)*k<0) best[v]+=I(16)*abs(g)*abs(k);
          }
        }
        int mode=0;
        if (ref) {
          mode=int(min_element(best.begin(),best.end())-best.begin());
          if (idx%4==0) map.push_back(0);
          map.back()|=uint8_t(mode<<(2*(idx%4)));
        } else {
          ck(idx/4<guide.size()); mode=(guide[idx/4]>>(2*(idx%4)))&3;
        }
        if (mode) for (int i=0;i<count;++i) for (int j=0;j<8;++j) if (delta[i][mode][j]) {
          const int d=pp[i]+(j-4)*step,p=values[i][j]+delta[i][mode][j];
          raw[2*d]=uint8_t(p); raw[2*d+1]=uint8_t(p>>8);
        }
        ++idx;
      }
    }
  }
  if (!ref) ck((idx+3)/4==guide.size());
  return map;
}
