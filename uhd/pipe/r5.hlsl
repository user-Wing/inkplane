// One 392-row R5 band, or the whole frame when only the patch is needed.
cbuffer Band : register(b0) { int top, first, endRow, bound; };
RWStructuredBuffer<uint> frame : register(u0);
RWStructuredBuffer<float> luma : register(u1);
RWStructuredBuffer<float> chroma : register(u2);
RWStructuredBuffer<float> delta : register(u3);
RWStructuredBuffer<uint> pixels : register(u4);
RWStructuredBuffer<int3> sums : register(u5);
RWStructuredBuffer<uint> counts : register(u6);
RWStructuredBuffer<uint> seeds : register(u7);

static const int N=3840*2160, C=1920*1080, H=392, B=1920*H;

int sampleAt(int i) { return (frame[i>>1]>>((i&1)*16))&1023; }
int coef(int i) { return asint(frame[3*C+i]); }
int nearest(int v,uint d) {
    int m=int((uint(abs(v))+d/2)/d);
    return v<0?-m:m;
}

// Match PatchFilter::taps, including its reflection and signed Q7 rounding.
[numthreads(16,8,1)]
void patchY(uint3 id : SV_DispatchThreadID) {
    int x=id.x, y=2*top+id.y, p=sampleAt(y*3840+x);
    int t[25],lo=0,hi=0,xx=0,xy=0,yy=0;
    [unroll] for(int j=-2;j<=2;++j) [unroll] for(int i=-2;i<=2;++i)
        t[12+j*5+i]=sampleAt(clamp(y+j,0,2159)*3840+clamp(x+i,0,3839))-p;
    [unroll] for(int r=1;r<=3;++r) [unroll] for(int s=1;s<=3;++s){
        int k=5*r+s,dx=t[k+1]-t[k-1],dy=t[k+5]-t[k-5];
        lo=min(lo,t[k]); hi=max(hi,t[k]);
        xx+=dx*dx; xy+=dx*dy; yy+=dy*dy;
    }
    int sx=xx>=yy?1:5,sy=(xx>=yy?5:1)*(xy<0?-1:1),span=hi-lo;
    int c=(span>18)+(span>48)+(span>128)+4*(2*abs(xy)+abs(xx-yy)>xx+yy-((xx+yy)>>2))+8*(min(hi,-lo)*5<span);
    int base=c*20,acc=0;
    const int dxs[10]={1,0,1,1,2,0,2,1,2,1},dys[10]={0,1,1,-1,0,2,-1,-2,1,2};
    [unroll] for(int f=0;f<10;++f){
        int off=dxs[f]*sx+dys[f]*sy,a=t[12+off],b=t[12-off];
        acc+=coef(base+f)*(a+b);
        if(f<4)acc+=coef(base+f+10)*(clamp(a,-18,18)+clamp(b,-18,18));
        if(f<2)acc+=coef(base+f+14)*(clamp(a,-64,64)+clamp(b,-64,64));
    }
    int slope=min(16,int(uint(16*abs(xy)+(max(xx,yy)>>1))/uint(max(1,max(xx,yy)))));
    [unroll] for(int d=1;d<=2;++d){
        int u=(d*slope)>>4,v=(d*slope)&15,off=d*sy-u*sx,next=d*sy-min(u+1,2)*sx;
        int a=nearest((16-v)*t[12+off]+v*t[12+next],16);
        int b=nearest((16-v)*t[12-off]+v*t[12-next],16);
        acc+=coef(base+14+2*d)*(a+b)+coef(base+15+2*d)*(clamp(a,-24,24)+clamp(b,-24,24));
    }
    int extra=min(8,int(uint(span)/10));
    int value=clamp(p+clamp(nearest(acc,128),lo-extra,hi+extra),0,1023);
    if(bound)luma[id.y*3840+x]=value;
    else pixels[y*3840+x]=value;
}

[numthreads(16,8,1)]
void patchUV(uint3 id : SV_DispatchThreadID) {
    int x=id.x,y=top+id.y,k=N+id.z*C+y*1920+x,p=sampleAt(k);
    int l=-min(1,x),r=min(1,1919-x),u=-1920*min(1,y),d=1920*min(1,1079-y);
    int a=sampleAt(k+l)-p,b=sampleAt(k+r)-p,h=sampleAt(k+u)-p,v=sampleAt(k+d)-p;
    int4 z=int4(sampleAt(k+l+u),sampleAt(k+r+u),sampleAt(k+l+d),sampleAt(k+r+d))-p;
    int m=abs(a)+abs(b)+abs(h)+abs(v);
    int base=320+id.z*32+8*((m>48)+(m>192)+(m>448));
    int acc=coef(base)*(a+b)+coef(base+1)*(h+v)+coef(base+2)*(z.x+z.y+z.z+z.w);
    acc+=coef(base+3)*(sampleAt(k-min(2,x))+sampleAt(k+min(2,1919-x))-2*p);
    acc+=coef(base+4)*(sampleAt(k-1920*min(2,y))+sampleAt(k+1920*min(2,1079-y))-2*p);
    acc+=coef(base+5)*(clamp(a,-24,24)+clamp(b,-24,24))+coef(base+6)*(clamp(h,-24,24)+clamp(v,-24,24));
    z=clamp(z,-24,24);
    acc+=coef(base+7)*(z.x+z.y+z.z+z.w);
    int value=clamp(p+((acc+64)>>7),0,1023);
    if(bound)chroma[id.z*B+id.y*1920+x]=value;
    else pixels[k]=value;
}

[numthreads(16,8,1)]
void compose(uint3 id : SV_DispatchThreadID) {
    int y=top+id.y;
    if(y<first || y>=endRow)return;
    int k=id.y*1920+id.x;
    [unroll] for(int i=0;i<6;++i){
        int offset=i<4?(2*int(id.y)+i/2)*3840+2*int(id.x)+i%2:k+(i-4)*B;
        float src=i<4?luma[offset]:chroma[offset];
        int dst=i<4?offset+top*7680:N+(i-4)*C+y*1920+id.x;
        pixels[dst]=uint(clamp(round(src+clamp(delta[k+i*B],-bound,bound)),0,1023));
    }
}

// Separable box sums keep the 5x5 variance and 17x17 mean integral.
[numthreads(256,1,1)]
void horizontal(uint k : SV_DispatchThreadID) {
    int x=k%3840;
    int3 v=0;
    [unroll] for(int i=-8;i<=8;++i){
        int p=pixels[k+clamp(i,-x,3839-x)];
        if(abs(i)<=2)v.xy+=int2(p,p*p);
        v.z+=p;
    }
    sums[k]=v;
}

groupshared uint prefix[256];
uint scan(uint i,uint value) {
    prefix[i]=value;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint d=1;d<256;d*=2){
        uint addend=i>=d?prefix[max(int(i)-int(d),0)]:0;
        GroupMemoryBarrierWithGroupSync();
        prefix[i]+=addend;
        GroupMemoryBarrierWithGroupSync();
    }
    return prefix[i];
}

// Only eligible pixels advance xorshift. Store each rank in raster order,
// so the result is independent of wave size and group scheduling.
[numthreads(256,1,1)]
void finish(uint k : SV_DispatchThreadID,uint i : SV_GroupIndex) {
    int x=k%3840,y=k/3840,p=pixels[k],tag=0;
    if(x>=2 && x<3838 && y>=2 && y<2158){
        int2 a=0;
        [unroll] for(int j=-2;j<=2;++j)a+=sums[k+3840*j].xy;
        int variance=25*a.y-a.x*a.x;
        if(variance>=5625)p=clamp(p+clamp(nearest(25*p-a.x,80),-6,6),0,1023);
        else if(x>=8 && x<3832 && y>=8 && y<2152){
            int err=-289*p;
            [unroll] for(int r=-8;r<=8;++r)err+=sums[k+3840*r].z;
            if(abs(err)<1156 && (variance || err))tag=err+1156;
        }
    }
    uint rank=scan(i,tag!=0);
    if(i==255)counts[k/256]=rank;
    pixels[k]=tag ? p|(tag<<10)|((rank-1)<<22) : p;
}

[numthreads(256,1,1)]
void offsets(uint i : SV_GroupIndex) {
    uint start=i*127,total=0;
    for(uint k=start;k<min(start+127,N/256);++k)total+=counts[k];
    uint pos=scan(i,total)-total;
    for(uint j=start;j<min(start+127,N/256);++j){
        uint n=counts[j];
        counts[j]=pos;
        pos+=n;
    }
}

uint resolve(uint k) {
    uint v=pixels[k];
    if(v<=1023)return v;
    uint index=counts[k/256]+(v>>22),rng=seeds[index/32];
    for(uint j=0;j<=(index%32);++j){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;}
    int noise=int(rng&255)-int((rng>>8)&255),err=int((v>>10)&4095)-1156;
    return clamp(int(v&1023)+clamp(nearest(154*err+289*noise,289*256),-2,2),0,1023);
}

[numthreads(256,1,1)]
void pack(uint k : SV_DispatchThreadID) {
    [branch] if(bound)frame[k]=resolve(2*k)|(resolve(2*k+1)<<16);
    else frame[k]=pixels[2*k]|(pixels[2*k+1]<<16);
}
