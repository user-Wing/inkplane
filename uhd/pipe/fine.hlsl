// One workgroup fits a visible codec leaf. Traces across both axes produce
// subpixel seeds, then lanes compare perturbed lines against every source pixel.
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer output : register(u0);
cbuffer Plane : register(b0) {
    uint width, height, firstSample, firstCell;
    uint frameWidth, frameHeight, rasterWord, rgbInput;
#ifndef IPL_VK_BACKEND
};
cbuffer Shape : register(b1) {
#endif
    uint bw, bh, firstByte, qualityFlags;
};

groupshared float pixels[256];
groupshared float4 traces[32]; // positive and negative crossing positions, then magnitudes
groupshared float2 columnSum[16];
groupshared float blockMean, blockEnergy;
groupshared uint skipBlock, noisy;
groupshared float4 seeds[8];  // slope, mean u, mean crossing position, span
groupshared float strength[8];
groupshared uint2 finalists[32];
groupshared float gains[32];

float pixel(uint axis, uint u, uint v) { return pixels[axis ? u*bw+v : v*bw+u]; }

float crossing(uint axis, uint u, uint v, uint extent, float sign, float peak) {
    float before = v > 1 ? max(0, sign*(pixel(axis,u,v-1)-pixel(axis,u,v-2))) : 0;
    float after = v+1 < extent ? max(0, sign*(pixel(axis,u,v+1)-pixel(axis,u,v))) : 0;
    return 8.0*v-4.0 + clamp(8*(after-before)/(peak+before+after),-4,4);
}

[numthreads(32,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint2 origin = group.xy * uint2(bw,bh);
    bool singleLine=(qualityFlags&65536u)!=0;
    uint q=qualityFlags&65535u;
    uint address = firstByte + (singleLine ? 8 : 12)*(group.y*(width/bw)+group.x);
    uint qs=max(1u,(q+2)/4),minGrad=max(6u,(qs+3)/4);
    if (!lane) {
        uint low=1023, high=0, noise=0, lineGain=0;
        for (uint j=origin.y/8; j<=(origin.y+bh-1)/8; ++j)
            for (uint i=origin.x/8; i<=(origin.x+bw-1)/8; ++i) {
                uint2 cell = output.Load2(8*(firstCell+j*((width+7)/8)+i));
                low=min(low,cell.x&65535); high=max(high,cell.x>>16);
                noise=max(noise,cell.y&65535); lineGain=max(lineGain,cell.y>>16);
            }
        skipBlock=high-low < minGrad;
        noisy=noise >= max(4u,q/3) && 4*lineGain < noise;
    }
    GroupMemoryBarrierWithGroupSync();
    if (skipBlock) {
        if (!lane) {
            if (singleLine) output.Store2(address,uint2(0,0));
            else output.Store3(address,uint3(0,0,0));
        }
        return;
    }
    uint n=bw*bh;
    for (uint k=lane; k<n; k+=32) {
        uint2 pos = origin + uint2(k%bw,k/bw);
        uint index, packed;
        [branch] if (rgbInput) {
            index=pos.x;
            packed=output.Load(4*(rasterWord+pos.y*((width+1)/2)+pos.x/2));
        } else {
            index=firstSample+pos.y*width+pos.x;
            packed=source.Load(4*(index/2));
        }
        pixels[k] = float((packed >> (16*(index&1))) & 65535);
    }
    GroupMemoryBarrierWithGroupSync();
    uint axis=lane/16, u=lane%16, len=axis ? bh : bw, extent=axis ? bw : bh;
    if (u<len) {
        float prev=pixel(axis,u,0), center=pixels[0];
        float2 total=float2(prev-center,(prev-center)*(prev-center));
        float2 peak=0;
        uint2 at=0;
        for (uint v=1; v<extent; ++v) {
            float z=pixel(axis,u,v), g=z-prev;
            if (g>peak.x) { peak.x=g; at.x=v; }
            if (-g>peak.y) { peak.y=-g; at.y=v; }
            prev=z; total+=float2(z-center,(z-center)*(z-center));
        }
        float2 pos=0;
        if (peak.x >= float(minGrad)) pos.x=crossing(axis,u,at.x,extent,1,peak.x);
        if (peak.y >= float(minGrad)) pos.y=crossing(axis,u,at.y,extent,-1,peak.y);
        traces[lane]=float4(pos,min(peak,512));
        if (!axis) columnSum[u]=total;
    }
    GroupMemoryBarrierWithGroupSync();
    if (!lane) {
        float2 sum=0;
        for (uint i=0; i<bw; ++i) sum+=columnSum[i];
        blockMean=pixels[0]+sum.x/n;
        blockEnergy=max(0,sum.y-sum.x*(sum.x/n));
    }
    // Axis and polarity each get their own weighted least-squares line.
    // A thin band uses paired opposite gradients on the same trace.
    if (lane < 8) {
        bool band=lane>=4, negative=(lane&1)!=0;
        uint ax=(lane>>1)&1, length=ax ? bh : bw;
        float sw=0, su=0, sz=0, suu=0, suz=0, szz=0, span=0;
        uint support=0;
        for (uint t=0; t<length; ++t) {
            float4 r=traces[ax*16+t];
            float z=negative ? r.y : r.x, w=negative ? r.w : r.z;
            float dz=negative ? r.x-r.y : r.y-r.x;
            if (band) { w=dz>0 ? min(r.z,r.w) : 0; z+=0.5*dz; }
            if (w<float(minGrad)) continue;
            ++support;
            sw+=w; su+=w*t; sz+=w*z; suu+=w*t*t; suz+=w*t*z; szz+=w*z*z;
            if (band) span+=w*dz;
        }
        float det=sw*suu-su*su;
        strength[lane]=0;
        seeds[lane]=0;
        if (support>=max(2u,(length+3)/4) && det>0) {
            float slope=clamp((sw*suz-su*sz)/det,-8,8), mu=su/sw, mz=sz/sw;
            float varU=suu/sw-mu*mu, cov=suz/sw-mu*mz;
            float error=max(0,szz/sw-mz*mz+slope*(slope*varU-2*cov));
            strength[lane]=sw/(length*(1+error/64));
            seeds[lane]=float4(round(slope),mu,mz,band ? round(span/sw) : 0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint kind=lane/16, variant=lane%16, seed=kind*4;
    gains[lane]=0;
    finalists[lane]=0;
    if (variant<12) {
        [unroll] for (uint s=1; s<4; ++s) if (strength[kind*4+s]>strength[seed]) seed=kind*4+s;
        if (strength[seed]>0) {
            uint ax=(seed>>1)&1;
            int major=ax ? int(bw) : int(bh), minor=ax ? int(bh) : int(bw);
            float4 fit=seeds[seed];
            int slope=int(fit.x)+(variant/3==1 ? -1 : variant/3==2 ? 1 : 0);
            if (variant==11) slope=0;
            int bias=variant<9 ? (variant%3==1 ? -3 : variant%3==2 ? 3 : 0) : 0;
            int span=kind ? clamp(int(fit.w)+(variant==9 ? -3 : variant==10 ? 3 : 0),4,8*major) : 0;
            int a=clamp(int(round(fit.z-slope*fit.y))-((span+1)>>1)+bias,-8*minor,8*(minor+major));
            if (abs(slope)<=8 && (variant<9 || (kind && variant<11) || (variant==11 && abs(fit.x)>2))) {
                int radius=4+((abs(slope)+1)>>1);
                float inv=0.5/radius, sf=0, sff=0, sfy=0;
                for (int v=0; v<major; ++v) for (int t=0; t<minor; ++t) {
                    float x=(8*v-a-slope*t+radius)*inv;
                    float f=saturate(x)-(kind ? saturate(x-span*inv) : 0);
                    sf+=f; sff+=f*f; sfy+=f*(pixel(ax,t,v)-blockMean);
                }
                float mean=sf/n, varF=sff-sf*mean;
                if (varF>=1.0/128) {
                    float delta=sfy/varF;
                    float2 levels=clamp(blockMean+float2(-mean,1-mean)*delta,0,1023);
                    delta=levels.y-levels.x;
                    float offset=levels.x+mean*delta-blockMean;
                    float gain=delta*(2*sfy-delta*varF)-n*offset*offset;
                    uint2 colors=uint2(round(levels));
                    // A coherent thin line can have zero coarse line gain.
                    // In a noisy cell require the fit to explain most of its energy.
                    if (colors.x!=colors.y && gain>max(0.25*n*qs*qs,(noisy ? 0.30 : 0.08)*blockEnergy)) {
                        gains[lane]=gain;
                        finalists[lane]=uint2(uint(a+128)|(uint(slope+8)<<9)|(uint(span)<<14)|(ax<<22),
                                              colors.x|(colors.y<<10));
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!lane) {
        uint best=0;
        [unroll] for (uint s=1; s<32; ++s) if (gains[s]>gains[best]) best=s;
        if (singleLine) {
            output.Store2(address,finalists[best]);
            return;
        }
        uint other=best<16 ? 16 : 0, begin=other;
        [unroll] for (uint t=1;t<16;++t) if (gains[begin+t]>gains[other]) other=begin+t;
        // FinePair stores the second geometry between the two 20-bit level pairs.
        uint2 a=finalists[best], b=finalists[other];
        output.Store3(address,uint3(a.x, a.y | ((b.x & 0xfffu)<<20), (b.x>>12) | (b.y<<12)));
    }
}
