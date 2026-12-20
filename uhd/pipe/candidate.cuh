// Four source-boundary candidates. Each lane owns a 4x4 transform.
// Child costs stay in the old direction scratch buffer between launches.
extern "C" __global__ void candidates(const Pixel* src,Pick* picks,unsigned* cost,int n,int q){
 int id=blockIdx.x, x=id%(W/n)*n,y=id/(W/n)*n;
 auto& h=picks[offset(n)+id];
 int area=n*n/16,k=threadIdx.x%area,m=threadIdx.x/area;
 const Pixel* a=src+y*W+x;
 int t[16],p[16],v[16];
 int dir=m?h.second:h.first;
 #pragma unroll
 for(int j=0;j<16;j++){
  int u=4*(k%(n/4))+(j&3),w=4*(k/(n/4))+(j>>2);
  int l=x?a[w*W-1]:512,r=y?a[u-W]:512;
  p[j]=m<2?pred(a,x,y,u,w,dir):m==2?(l+r+1)/2:min(1023,max(0,l+r-(x&&y?a[-W-1]:512)));
  v[j]=a[w*W+u];t[j]=v[j]-p[j];
 }
 tx(t);
 // Sequency-ordered Walsh scan. Estimate significance, run and level costs
 // from already scanned left/top coefficients. No causal coder state here.
 const int order[]={0,2,8,12,10,3,1,11,14,4,6,15,9,13,7,5};
 int rate=0,run=0,nz=0;
 #pragma unroll
 for(int j=0;j<16;j++){
  const int pos[]={0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15};
  int b=pos[j],i=order[j],c=roundS(t[i],4*q);
  t[i]=c*4*q;
  int ctx=((b%4)?((nz>>(b-1))&1):0)+((b>=4)?((nz>>(b-4))&1):0);
  if(c){
   rate+=3+(ctx==0)+(run>0)+(run>3)+2*(31-__clz(mag(c)));
   nz|=1<<b;run=0;
  }else ++run;
 }
 tx(t);
 unsigned s=0;
 #pragma unroll
 for(int j=0;j<16;j++){
  int d=v[j]-min(1023,max(0,p[j]+roundS(t[j],16)));
  s+=d*d;
 }
 s+=q*q*(rate+(nz!=0))/6;
 __shared__ unsigned sums[256];
 sums[threadIdx.x]=s;
 __syncthreads();
 for(int step=area/2;step;step>>=1){
  if(k<step)sums[threadIdx.x]+=sums[threadIdx.x+step];
  __syncthreads();
 }
 if(!threadIdx.x){
  unsigned parent=min(min(sums[0],sums[area]),min(sums[2*area],sums[3*area]));
  cost[offset(n)+id]=parent;
  h.certain=parent<=unsigned(q*q*n*n)/20;
  if(n>8){
   int z=slot(x,y,n/2),stride=2*W/n;
   unsigned child=cost[z]+cost[z+1]+cost[z+stride]+cost[z+stride+1]+2*q*q;
   h.split=10ull*parent<=9ull*child?1:10ull*child<=8ull*parent?2:parent<=child?3:0;
  }
 }
}
