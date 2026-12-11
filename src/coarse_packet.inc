static CoarseGuide coarseGrid(int w,int h,int cell,int step) {
  ck((cell==32 || cell==64) && step>=1 && step<=128);
  const int width=(w+cell-1)/cell,height=(h+cell-1)/cell;
  return CoarseGuide{cell,width,height,step,vector<uint16_t>(size_t(width)*height)};
}
static V makeCoarse(const uint8_t* source,int w,int h,int cell,int q,CoarseGuide& g) {
  g=coarseGrid(w,h,cell,max(1,q/12));
  V bytes(g.levels.size()*2);
  for (int y=0;y<g.height;++y) for (int x=0;x<g.width;++x) {
    int sum=0,n=0;
    for (int j=y*cell;j<min(h,(y+1)*cell);j+=2)
      for (int i=x*cell;i<min(w,(x+1)*cell);i+=2) {
        sum+=readSample(source,j*w+i); ++n;
      }
    const int p=y*g.width+x,lev=rnd(sum,n*g.step),d=lev-g.diffPred(p);
    g.levels[p]=uint16_t(lev);
    const int s=2*abs(d)-(d<0);
    bytes[p]=uint8_t(s); bytes[p+g.levels.size()]=uint8_t(s>>8);
  }
  uLongf n=compressBound(uLong(bytes.size()));
  V out(11+n);
  ck(compress2(out.data()+11,&n,bytes.data(),uLong(bytes.size()),6)==Z_OK);
  out.resize(11+n);
  out[0]='I';out[1]='P';out[2]='G';out[3]='1';
  n+=3;
  for (int i=0;i<4;++i) out[4+i]=uint8_t(n>>(8*i));
  out[8]=uint8_t(cell);out[9]=uint8_t(g.step);out[10]=0;
  return out;
}
static CoarseGuide readCoarse(const V& pack,int w,int h) {
  ck(pack.size()>11 && pack[10]==0);
  CoarseGuide g=coarseGrid(w,h,pack[8],pack[9]);
  V bytes(g.levels.size()*2);
  uLongf n=uLongf(bytes.size()); uLong used=uLong(pack.size()-11);
  ck(uncompress2(bytes.data(),&n,pack.data()+11,&used)==Z_OK && n==bytes.size() && used==pack.size()-11);
  const int maximum=rnd(1023,g.step);
  for (size_t i=0;i<g.levels.size();++i) {
    const int z=bytes[i]+256*bytes[i+g.levels.size()],v=g.diffPred(int(i))+((z&1)?-(z+1)/2:z/2);
    ck(v>=0 && v<=maximum);
    g.levels[i]=uint16_t(v);
  }
  return g;
}
