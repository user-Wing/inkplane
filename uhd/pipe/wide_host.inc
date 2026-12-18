static void referenceWide(const Pixel* src,const Matrices& mat,int q,WideBank* dst){
 for(int b=0;b<cells64;++b)for(int m=0;m<4;++m){
  Shape s(mat,m,b);
  auto tile=src+s.y*W+s.x;
  int predDC=estimateDC(tile,s.x,s.y),dc=0,bits=6;
  int a[1024],t[1024];
  for(int i=0;i<s.n;++i)a[i]=s.average(tile,i);
  for(int i=0;i<s.n;++i)t[i]=s.row(a,i);
  for(int i=0;i<s.n;++i){
   int v=s.col(t,i),step=s.step(i,q);
   int z=i?roundS(v,16384*step):0;
   if(!i){
    dst->meta[b].sum[m]=v;
    int coeff=roundS(v-s.f[0]*s.g[0]*s.n*predDC,16384*step);
    dc=coeff*step;
    bits+=rateBits(coeff);
   }
   dst->writeAC(b,s.off,i,short(z));a[i]=z*step;bits+=rateBits(z);
  }
  for(int i=0;i<s.n;++i){
   int val=s.inverseV(a,i);
   if(i%s.w==0)dst->meta[b].axis[s.vec+i/s.w]=val;
   t[i]=i%s.w?roundS(val,128):val;
  }
  for(int i=0;i<s.n;++i){
   int val=s.inverseH(t,i);
   dst->writeInverse(b,s.off,i,val);
   a[i]=s.plane(t[i/s.w*s.w],val,dc);
  }
  unsigned se=0;
  for(int y=0;y<64;++y)for(int x=0;x<64;++x){
   int d=int(tile[y*W+x])-minI(1023,large(0,predDC+s.sample(a,x,y)));
   se+=d*d;
  }
  dst->meta[b].rd[m]=rdCost(se,bits,q);
 }
}
