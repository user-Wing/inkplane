// A warp covers one block, a half warp fits each axis. Return one seed.
template<class T> __device__ __forceinline__ T lineSum(T value){
 #pragma unroll
 for(int i=8;i;i>>=1)value+=__shfl_xor_sync(0xffffffff,value,i,16);
 return value;
}
__device__ __forceinline__ int ramp(int x,int r){
 return min(256,max(0,((x+r)*256+r)/(2*r)));
}
extern "C" __global__ void fitLines(const Pixel* raw,int q,Pick* picks){
 int id=blockIdx.x*4+threadIdx.x/32;
 if(id>=N+N/4)return;
 int t=threadIdx.x%32,axis=t/16,u=t%16;
 EdgeSeed& out=reinterpret_cast<EdgeSeed*>(picks+records)[id];
 Pick hint=picks[id];
 if(hint.span<max(10,q/2) || hint.cls<2){if(!t)out={};return;}
 int n=id<N?8:16,b=id<N?id:id-N;
 const Pixel* p=raw+(b/(W/n))*n*W+(b%(W/n))*n;
 const int du=axis?W:1,dv=axis?1:W;
 p+=min(u,n-1)*du;
 int up=0,down=0,iup=0,idown=0,last=p[0];
 for(int v=1;v<n;++v){
  int c=p[v*dv],g=c-last;last=c;
  if(g>up){up=g;iup=v;}
  if(-g>down){down=-g;idown=v;}
 }
 // Paired opposite gradients describe a narrow stroke.
 int pairs=lineSum(int(u<n && min(up,down)*3>=max(up,down) && min(up,down)>q/6));
 bool band=hint.cls==3 && pairs>=n/2;
 int sign=lineSum(u<n?(band?(iup<idown?1:-1)*min(up,down):up-down):0)>=0?1:-1;
 auto position=[&](int v,int s){
  if(!v)return 0;
  int mid=s*(p[v*dv]-p[(v-1)*dv]);
  int a=v>1?max(0,s*(p[(v-1)*dv]-p[(v-2)*dv])):0;
  int c=v+1<n?max(0,s*(p[(v+1)*dv]-p[v*dv])):0;
  return 8*v-4+max(-4,min(4,roundS(8*(c-a),mid+a+c)));
 };
 int z=position(sign>0?iup:idown,sign);
 int width=band?position(sign>0?idown:iup,-sign)-z:0;
 int m=band?min(up,down):sign>0?up:down;
 int w=(u>=n || m<max(12,q/8) || (band && width<4))?0:min(512,m);
 float a=lineSum(w),x=lineSum(w*u),y=lineSum(w*z);
 float det=a*lineSum(w*u*u)-x*x;
 float num=a*lineSum(w*u*z)-x*y;
 int slope=max(-8,min(8,__float2int_rn(num/fmaxf(1,det))));
 int origin=__float2int_rn((y-x*slope)/fmaxf(a,1));
 int totalWidth=lineSum(width*w);
 int span=band?max(4,min(8*n,__float2int_rn(totalWidth/fmaxf(a,1)))):0;
 int r=4+(abs(slope)+1)/2,s=0,f=0,ff=0,fy=0,ss=0;
 for(int v=0;v<n;++v){
  int d=v*8-origin-slope*u;
  int k=ramp(d,r)-(band?ramp(d-span,r):0);
  int c=u<n?p[v*dv]:0;
  if(u>=n)k=0;
  s+=c;ss+=c*c;f+=k;ff+=k*k;fy+=k*c;
 }
 float cnt=n*n,F=lineSum(f),S=lineSum(s);
 float den=cnt*lineSum(ff)-F*F,cov=cnt*lineSum(fy)-F*S;
 float gain=cov/fmaxf(1,den);
 int lo=max(0,min(1023,__float2int_rn((S-F*gain)/cnt)));
 int hi=max(0,min(1023,__float2int_rn((S-F*gain)/cnt+256*gain)));
 float energy=cnt*lineSum(ss)-S*S;
 float merit=cov*gain>energy*0.38f && det>0 && den>cnt*512 && abs(hi-lo)>q/4 ? cov*gain : 0;
 float opposite=__shfl_xor_sync(0xffffffff,merit,16);
 if(u==0 && (merit>opposite || (axis==0 && merit==opposite))){
  out={short(origin),(signed char)slope,(unsigned char)span,(unsigned short)lo,
       (unsigned short)(merit>0?hi+1024*(axis+1):0)};
 }
}
