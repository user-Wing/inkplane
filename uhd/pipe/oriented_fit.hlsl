// Partial normal equations for fitOrientedY (10-bit Y, no unit mask).
ByteAddressBuffer source : register(t0);
ByteAddressBuffer recon : register(t1);
RWByteAddressBuffer output : register(u0);
cbuffer Params : register(b0) {
    uint width, height, gradWeight, groups;
};

static const uint entries = 32*33;
static const uint threads = 128;
groupshared uint low[entries], high[entries];

int originalY(uint index) {
    return int((source.Load(4*(index>>1)) >> (16*(index&1))) & 65535);
}

int reconY(uint index) {
    return int((recon.Load(4*(index/3)) >> (10*(index%3))) & 1023);
}

int delta(int2 xy, int p) {
    xy = clamp(xy, int2(0,0), int2(width,height)-1);
    return reconY(uint(xy.y)*width+uint(xy.x))-p;
}

uint tap(int2 xy, int p, out int f[8]) {
    int l=delta(xy+int2(-1,0),p), r=delta(xy+int2(1,0),p);
    int t=delta(xy+int2(0,-1),p), b=delta(xy+int2(0,1),p);
    int tl=delta(xy+int2(-1,-1),p), tr=delta(xy+int2(1,-1),p);
    int bl=delta(xy+int2(-1,1),p), br=delta(xy+int2(1,1),p);
    int4 a=int4(l,t,tl,tr), z=int4(r,b,br,bl);
    int4 grad=int4(6*abs(l-r)+2*abs(tl-tr)+2*abs(bl-br),
                   6*abs(t-b)+2*abs(tl-bl)+2*abs(tr-br),
                   5*abs(tl-br)+3*abs(l-b)+3*abs(t-r),
                   5*abs(tr-bl)+3*abs(r-b)+3*abs(t-l));
    uint m=0;
    [unroll] for (uint k=1; k<4; ++k) if (grad[k]<grad[m]) m=k;
    uint u=m^1u;
    int4 second=int4(delta(xy+int2(-2,0),p)+delta(xy+int2(2,0),p),
                     delta(xy+int2(0,-2),p)+delta(xy+int2(0,2),p),
                     delta(xy+int2(-2,-2),p)+delta(xy+int2(2,2),p),
                     delta(xy+int2(2,-2),p)+delta(xy+int2(-2,2),p));
    f[0]=a[m]+z[m]; f[1]=a[u]+z[u];
    f[2]=second[m]; f[3]=second[u];
    f[4]=clamp(a[m],-16,16)+clamp(z[m],-16,16);
    f[5]=clamp(a[u],-24,24)+clamp(z[u],-24,24);
    f[6]=clamp(tl,-32,32)+clamp(tr,-32,32)+clamp(bl,-32,32)+clamp(br,-32,32);
    f[7]=clamp(0,min(a[u],z[u]),max(a[u],z[u]));
    int4 lo=min(a,z), hi=max(a,z);
    int range=max(0,max(max(hi.x,hi.y),max(hi.z,hi.w)))-min(0,min(min(lo.x,lo.y),min(lo.z,lo.w)));
    if (range<=22) return 0;
    if (range<=70) return 8;
    return grad[m]*3<grad[u] && abs(f[1])*4<range*3 ? 16 : 24;
}

// The low word's atomic add gives the carry. A negative addend also sign-extends.
void addValue(uint index, int value) {
    if (!value) return;
    uint old;
    InterlockedAdd(low[index],asuint(value),old);
    int carry=int(old>~asuint(value))-int(value<0);
    if (carry) InterlockedAdd(high[index],asuint(carry));
}

void addBlock(uint k, int f[8], int err, int weight) {
    [loop] for (uint j=0; j<8; ++j) {
        int v=f[j]*weight;
        uint row=(k+j)*33;
        addValue(row+32,v*err);
        [loop] for (uint i=j; i<8; ++i) addValue(row+k+i,v*f[i]);
    }
}

[numthreads(threads,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    for (uint init=lane; init<entries; init+=threads) low[init]=high[init]=0;
    GroupMemoryBarrierWithGroupSync();
    for (uint index=17*(group.x*threads+lane); index<width*height; index+=17*threads*groups) {
        int2 xy=int2(index%width,index/width);
        int p=reconY(index), orig=originalY(index), err=orig-p;
        int a[8];
        uint k=tap(xy,p,a);
        addBlock(k,a,err,32);
        if (!gradWeight) continue;
        [loop] for (uint axis=0; axis<2; ++axis) {
            if (!xy[axis]) continue;
            uint prev=index-(axis ? width : 1);
            int op=originalY(prev);
            if (abs(orig-op)<40) continue;
            int q=reconY(prev), diff=err-(op-q);
            int b[8];
            uint m=tap(xy-(axis ? int2(0,1) : int2(1,0)),q,b);
            if (k==m) {
                // Both feature vectors address the same eight coefficients.
                [unroll] for (uint i=0; i<8; ++i) b[i]=a[i]-b[i];
                addBlock(k,b,diff,int(gradWeight));
            } else {
                addBlock(k,a,diff,int(gradWeight));
                addBlock(m,b,-diff,int(gradWeight));
                [loop] for (uint j=0; j<8; ++j) [loop] for (uint i=0; i<8; ++i) {
                    uint cell=min(k+j,m+i)*33+max(k+j,m+i);
                    addValue(cell,-a[j]*b[i]*int(gradWeight));
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint pos=lane; pos<entries; pos+=threads) {
        uint row=pos/33, col=pos%33;
        uint cell=min(row,col)*33+max(row,col);
        output.Store2(8*(group.x*entries+pos),uint2(low[cell],high[cell]));
    }
}

// A single thread owns one entry across all groups, including its group-0 destination.
[numthreads(64,1,1)]
void reduce(uint3 id : SV_DispatchThreadID) {
    uint pos=id.x;
    if (pos>=entries) return;
    uint2 sum=0;
    [loop] for (uint g=0; g<groups; ++g) {
        uint2 v=output.Load2(8*(g*entries+pos));
        uint x=sum.x+v.x;
        sum=uint2(x,sum.y+v.y+uint(x<sum.x));
    }
    output.Store2(8*pos,sum);
}
