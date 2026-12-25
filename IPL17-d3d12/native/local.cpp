// Per-frame linear correction of a decoded 10-bit base. Side data is 5x12 signed Q10 coefficients.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
using namespace std;
constexpr int K=12, C=5, T=8;
struct Stats {
    double s[K][K+1]{};
    void add(const int *a,int b) {
        for(int i=0;i<K;i++){
            for(int j=i;j<K;j++)s[i][j]+=a[i]*a[j];
            s[i][K]+=a[i]*b;
        }
    }
    void solve(int16_t *coeff){
        for(int i=0;i<K;i++){
            for(int j=0;j<i;j++)s[i][j]=s[j][i];
            s[i][i]+=4096+s[0][0]*.002;
        }
        for(int i=0;i<K;i++){
            double d=s[i][i];
            for(int j=i;j<=K;j++)s[i][j]/=d;
            for(int j=0;j<K;j++)if(j!=i){
                double v=s[j][i];
                for(int k=i;k<=K;k++)s[j][k]-=s[i][k]*v;
            }
        }
        for(int i=0;i<K;i++)coeff[i]=(int16_t)clamp(lround(s[i][K]*1024),-8192L,8192L);
    }
};
// The four-pixel border of each plane stays unchanged. Split Y by gradient, U and V by plane.
static void rows(int lane,int w,int h,const uint16_t *yuv,const uint16_t *src,Stats *s,int16_t *coeff,uint16_t *out){
    for(int ch=0;ch<3;ch++){
        int m=ch?w/2:w,n=ch?h/2:h,off=ch?w*h+(ch-1)*m*n:0;
        for(int y=max(4,n*lane/T);y<min(n-4,n*(lane+1)/T);y++){
            for(int x=4;x<m-4;x++){
                int i=off+y*m+x;
                auto p=yuv+i;
                int l=p[0], d1=p[-1]+p[1]-2*l, d2=p[-m]+p[m]-2*l;
                int gx=abs(p[1]-p[-1])+abs(p[m]-p[-m])+abs(d1)+abs(d2);
                int c=ch?2+ch:(gx<10?0:gx<52?1:2);
                int j=ch?2*y*w+2*x:(y/2)*(w/2)+x/2+w*h;
                int u=ch?(yuv[j]+yuv[j+1]+yuv[j+w]+yuv[j+w+1]+2)/4:yuv[j];
                int v=ch?yuv[(3-ch)*m*n+w*h-m*n+y*m+x]:yuv[j+w*h/4];
                int a[K]={8,(l-512)/4,d1,d2,p[-m-1]+p[m+1]-2*l,p[-m+1]+p[m-1]-2*l,
                    p[-2]+p[2]-2*l,p[-2*m]+p[2*m]-2*l,p[-4]+p[4]+p[-4*m]+p[4*m]-4*l,
                    (u-512)/4,(v-512)/4,clamp(d1+d2,-8,8)};
                if(src){s[c].add(a,src[i]-l);continue;}
                int delta=0;
                for(int k=0;k<K;k++)delta+=a[k]*coeff[c*K+k];
                out[i]=(uint16_t)clamp(l+clamp((delta+512)>>10,-64,64),0,1023);
            }
        }
    }
}
extern "C" __declspec(dllexport) void correct(int w,int h,const uint16_t *raw,const uint16_t *src,int16_t *coeff,uint16_t *out){
    if(w!=3840 || h!=2160)return;
    Stats s[T][C]{};
    if(!src)memcpy(out,raw,(size_t)w*h*3);
    thread threads[T];
    for(int i=0;i<T;i++)threads[i]=thread(rows,i,w,h,raw,src,s[i],coeff,out);
    for(auto& t:threads)t.join();
    if(src)for(int c=0;c<C;c++){
        for(int i=1;i<T;i++)for(int j=0;j<K;j++)for(int k=j;k<=K;k++)s[0][c].s[j][k]+=s[i][c].s[j][k];
        s[0][c].solve(coeff+K*c);
    }
}
