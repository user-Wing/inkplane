// Test a second allocation only when textured noise or highlight clusters
// occupy at least 1/16 of the frame. The bitstream needs no region map.
static bool screenRegions(int w,int h,const V& raw,bool dense,bool& noise) {
  Pic p(w,h,10,1,flags,qm,true,{},tools,5);
  p.inputPlane10(raw.data(),w);
  p.aqChromaStride=(w+1)/2;
  p.aqChroma[0]=raw.data()+size_t(2)*w*h;
  p.aqChroma[1]=p.aqChroma[0]+size_t(2)*p.aqChromaStride*((h+1)/2);
  int coarse=0,spots=0;
  for (int y=0;y<h;y+=64) for (int x=0;x<w;x+=64)
    coarse+=p.regionLambda(x,y,8,&spots)>8;
  const int blocks=(w/16)*(h/16);
  noise=(dense?4:16)*coarse>=cells(w)*cells(h);
  return blocks && (noise || 16*spots>=blocks);
}

// Compare complete packets. Neither the source nor a quality metric is
// needed during normal decoding. The ratio guard is 1.02^2 in SSE.
struct RegionScore {
  I cost=0,gradient[3][2]{};
  void measure(int w,int h,int q,const V& raw,const V& packet) {
    InkLayout layout{}; V icc;
    const V rec=decodeFrame(packet,1,layout,icc);
    ck(layout.w==w && layout.h==h && rec.size()==raw.size());
    cost=I(q)*q*6*packet.size(); // 4 * (48/256) * Q^2 * bits
    int k=0;
    for (int p=0;p<3;++p) {
      const int cols=p?(w+1)/2:w,rows=p?(h+1)/2:h;
      for (int y=0;y<rows;++y) for (int x=0;x<cols;++x,++k) {
        const int s=readSample(raw.data(),k),d=readSample(rec.data(),k)-s;
        cost+=4*d*d;
        const auto edge=[&](int a) {
          const int t=readSample(raw.data(),a),g=abs(s-t);
          const int e=d-(readSample(rec.data(),a)-t);
          if (g>=(p?24:48)) {gradient[p][1]+=e*e;cost+=e*e;}
          if (g<=8) gradient[p][0]+=e*e;
        };
        if (x) edge(k-1);
        if (y) edge(k-cols);
      }
    }
  }
  bool beats(const RegionScore& ref) const {
    if (cost>=ref.cost) return false;
    for (int p=0;p<3;++p) for (int k=0;k<2;++k)
      if (gradient[p][k]*2500>ref.gradient[p][k]*2601) return false;
    return true;
  }
};

static void regionTest(int argc,char** arg,bool dense) {
  const int w=stoi(arg[0]),h=stoi(arg[1]);
  ck(w>0 && h>0 && w<=65535 && h<=65535 && I(w)*h<=50000000);
  const V raw=readRaster(arg[2],pictureSize(w,h));
  bool noise=false;
  if (argc==5) {cout<<screenRegions(w,h,raw,dense,noise)<<'\n';return;}
  const int q=stoi(arg[3]);
  ck(q>0 && q<=512);
  RegionScore ref,trial;
  // In dense texture use the same 5/4 rate weight as the local search.
  if (dense) screenRegions(w,h,raw,true,noise);
  const auto score=[&](RegionScore& s,const V& packet) {
    s.measure(w,h,q,raw,packet);
    if (noise) s.cost=4*s.cost+I(q)*q*6*packet.size();
  };
  score(ref,loadFile(arg[4]));
  score(trial,loadFile(arg[5]));
  cout<<trial.beats(ref)<<' '<<ref.cost<<' '<<trial.cost;
  for (int p=0;p<3;++p) for (int k=0;k<2;++k)
    cout<<' '<<ref.gradient[p][k]<<' '<<trial.gradient[p][k];
  cout<<'\n';
}
