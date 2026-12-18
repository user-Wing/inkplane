#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <array>
using namespace std;
using U=uint16_t;
constexpr int W=3840,H=2160,N=14,C=4;
using Row=array<int,N>;
using Table=array<array<int8_t,N>,C>;
using Matrix=double[N][N+1];
static int feature(const U* z,int x,int y,Row& f){
 const int p=*z;
 auto v=[&](int dx,int dy){return int(z[clamp(dy,-y,H-1-y)*W+clamp(dx,-x,W-1-x)])-p;};
 int diff[4],g[4],lo=0,hi=0,step[4];
 const int dx[]={1,0,1,1},dy[]={0,1,1,-1};
 int flat=0,detail=0;
 for(int i=0;i<4;++i){
  int a=v(dx[i],dy[i]),b=v(-dx[i],-dy[i]);
  lo=min(lo,min(a,b));hi=max(hi,max(a,b));
  diff[i]=a+b;step[i]=clamp(a,-8,8)+clamp(b,-8,8);
  g[i]=(abs(a-b)+abs(a)+abs(b))*(i<2?7:5);
  if(g[i]<g[flat])flat=i;
  if(g[i]>g[detail])detail=i;
 }
 int r=hi-lo;
 if(r<=9)return -1;
 auto side=[&](int k,int t){return v(t*dx[k],t*dy[k])+v(-t*dx[k],-t*dy[k]);};
 int s=diff[0]+diff[1],d=diff[2]+diff[3];
 int phase=0;
 for(int i:{0,1}){
  int u=(i?y:x)&7;
  if(!u)phase+=clamp(v(-dx[i],-dy[i]),-24,24);
  if(u==7)phase+=clamp(v(dx[i],dy[i]),-24,24);
 }
 f={diff[flat],diff[detail],step[flat],step[detail],s,d,
    side(flat,2),side(detail,2),side(flat,3),side(detail,3),
    clamp(s,-16,16),clamp(d,-24,24),hi+lo,phase};
 return r<=28?0:r<=80?1:r<=200?2:3;
}
static Table fit(const vector<U>& base,const vector<U>& src,int grad){
 Matrix a[C]{};int n[C]{};Row f;
 for(int y=0;y<H;++y)for(int x=y%5;x<W;x+=5){
  int i=y*W+x,c=feature(&base[i],x,y,f);
  if(c<0)continue;
  ++n[c];double t=int(src[i])-int(base[i]);
  int w=1+grad*(int(x&&abs(int(src[i])-src[i-1])>=32)+int(y&&abs(int(src[i])-src[i-W])>=32));
  for(int j=0;j<N;++j){
   double v=w*f[j];a[c][j][N]+=v*t;
   for(int k=0;k<N;++k)a[c][j][k]+=v*f[k];
  }
 }
 Table coeff{};
 for(int i=0;i<C;++i){
  auto& m=a[i];
  for(int j=0;j<N;++j)m[j][j]+=1+n[i]*1.25;
  for(int j=0;j<N;++j){
   double p=m[j][j];for(int k=j;k<=N;++k)m[j][k]/=p;
   for(int u=0;u<N;++u)if(u!=j){double v=m[u][j];for(int k=j;k<=N;++k)m[u][k]-=m[j][k]*v;}
  }
  for(int j=0;j<N;++j)coeff[i][j]=int8_t(clamp(lround(128*m[j][N]),-127L,127L));
 }
 return coeff;
}
static bool read(const char* path,void* dst,size_t len){
 FILE* f=fopen(path,"rb");if(!f)return false;
 bool ok=fread(dst,1,len,f)==len;fclose(f);return ok;
}
static bool write(const char* path,const void* src,size_t len){
 FILE* f=fopen(path,"wb");if(!f)return false;
 bool ok=fwrite(src,1,len,f)==len;fclose(f);return ok;
}
int main(int argc,char** argv){
 if(argc<4)return 2;
 vector<U> base(W*H*3/2);Table a{};
 if(!read(argv[1],base.data(),base.size()*2))return 3;
 if(argc==5){
  vector<U> src(W*H);
  if(!read(argv[2],src.data(),W*H*2))return 4;
  a=fit(base,src,atoi(argv[3]));
  return !write(argv[4],&a,sizeof(a));
 }
 if(!read(argv[2],&a,sizeof(a)))return 5;
 vector<U> out=base;Row f;
 for(int y=0;y<H;++y)for(int x=0;x<W;++x){
  int i=y*W+x,c=feature(&base[i],x,y,f);if(c<0)continue;
  int z=0;for(int j=0;j<N;++j)z+=a[c][j]*f[j];
  int limit=2+c*4;int correction=clamp((z+64)>>7,-limit,limit);
  out[i]=uint16_t(clamp(int(base[i])+correction,0,1023));
 }
 return !write(argv[3],out.data(),out.size()*2);
}
