#ifndef IPL_VK_ADDRESS
ByteAddressBuffer input : register(t0);
ByteAddressBuffer aux : register(t1);
ByteAddressBuffer prior : register(t2);
ByteAddressBuffer constants : register(t3);
RWByteAddressBuffer output : register(u0);
#define IPL_INPUT ByteAddressBuffer
#endif

#ifdef __spirv__
struct Arguments {
#else
cbuffer Arguments : register(b0) {
#endif
    uint width, height, cin, cout;
    uint kind, flags, offset, count;
    uint split, base, p0, p1;
    uint p2, p3;
#ifdef IPL_VK_ADDRESS
    uint64_t buffers[6];
#endif
};
#ifdef __spirv__
[[vk::push_constant]] ConstantBuffer<Arguments> args;
static const uint width=args.width, height=args.height, cin=args.cin, cout=args.cout;
static const uint kind=args.kind, flags=args.flags, offset=args.offset, count=args.count;
static const uint split=args.split, base=args.base, p0=args.p0, p1=args.p1, p2=args.p2, p3=args.p3;
#ifdef IPL_VK_ADDRESS
#include "portable/address.hlsl"
#endif
#endif

#define ROUND_IN 1
#define SPLIT 2
#define LEAKY 4
#define ADD_BF 8
#define ADD_F32 16
#define TILE_IN 32
#define TILE_OUT 64
#define CONCAT 128
#define ROUND_BEFORE_BIAS 256

float bf16(float x) {
    uint word = asuint(x);
    return asfloat((word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000);
}

float weight(uint i) {
    uint word = constants.Load(base + (i & ~1u) * 2);
    return asfloat((word >> ((i & 1) * 16)) << 16);
}

float in_value(uint c, uint p, uint phase) {
    uint pixels = width * height;
    if (kind == 1 || kind == 3) {
        uint taps = kind == 1 ? 9 : 4;
        uint tap = c % taps;
        int x = int(p % width), y = int(p / width);
        if (kind == 1) {
            x += int(tap % 3) - 1;
            y += int(tap / 3) - 1;
        } else {
            x += int(phase & 1) - int(tap & 1);
            y += int(phase >> 1) - int(tap >> 1);
        }
        if (x < 0 || y < 0 || x >= int(width) || y >= int(height)) return 0;
        return asfloat(input.Load(4 * ((c / taps) * pixels + uint(y) * width + uint(x))));
    }
    if ((flags & SPLIT) && c >= split) {
        uint channel = (flags & CONCAT) ? c - split : c;
        return asfloat(aux.Load(4 * (channel * pixels + p)));
    }
    uint addr = (flags & TILE_IN) ? c * count + p - offset : c * pixels + p;
    return asfloat(input.Load(addr * 4));
}

groupshared float activations[16][33];
groupshared float kernels[16][33];

// One 32 x 32 output tile, FP32 fused accumulation on BF16 operands.
[numthreads(8,8,1)]
void matmul(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint phase = group.z;
    uint dim = cin * (kind == 1 ? 9 : kind == 3 ? 4 : 1);
    uint stride = cout * (kind == 2 ? 4 : 1);
    uint bank = phase * (dim * stride + stride);
    float4 acc[4] = {(float4)0,(float4)0,(float4)0,(float4)0};
    for (uint k0 = 0; k0 < dim; k0 += 16) {
        [unroll] for (uint i = 0; i < 8; ++i) {
            uint l = lane + i * 64, k = l / 32, t = l % 32;
            uint p = group.x * 32 + t, c = group.y * 32 + t;
            float a = (p < count && k0+k < dim) ? in_value(k0+k,p+offset,phase) : 0;
            activations[k][t] = (flags & ROUND_IN) ? bf16(a) : a;
            kernels[k][t] = (c < stride && k0+k < dim) ? weight(bank+(k0+k)*stride+c) : 0;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint k = 0; k < 16; ++k) {
            float4 a = float4(activations[k][thread.x],activations[k][thread.x+8],
                              activations[k][thread.x+16],activations[k][thread.x+24]);
            [unroll] for (uint j = 0; j < 4; ++j)
                acc[j] = mad(a,kernels[k][thread.y+j*8],acc[j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint pixels = width * height;
    [unroll] for (uint j = 0; j < 4; ++j) {
        uint c = group.y*32 + thread.y + j*8;
        if (c >= stride || (kind == 3 && c >= 3)) continue;
        float bias = weight(bank+dim*stride+c);
        [unroll] for (uint k = 0; k < 4; ++k) {
            uint local = group.x*32 + thread.x + k*8;
            if (local >= count) continue;
            uint p = local + offset;
            float sum = (flags & ROUND_BEFORE_BIAS) ? bf16(acc[j][k]) : acc[j][k];
            float v = bf16(sum + bias);
            if (flags & LEAKY) v = bf16(v < 0 ? v*.01 : v);
            uint addr = c * pixels + p;
            if (flags & (ADD_BF | ADD_F32)) {
                precise float sum = v + asfloat(prior.Load(addr * 4));
                v = (flags & ADD_BF) ? bf16(sum) : sum;
            }
            if (flags & TILE_OUT) addr = c * count + local;
            if (kind == 2 || kind == 3) {
                uint f = kind == 2 ? c % 4 : phase;
                uint outChannel = kind == 2 ? c / 4 : c;
                addr = outChannel*4*pixels + (p/width*2+f/2)*(2*width) + p%width*2+f%2;
            }
            output.Store(addr*4,asuint(v));
        }
    }
}

[numthreads(128,1,1)]
void depthwise(uint3 t : SV_DispatchThreadID) {
    uint pixels = width*height;
    if (t.x >= pixels) return;
    uint c = t.y, p = t.x;
    float acc = weight(cin*9+c);
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int sx = int(p%width)+x, sy = int(p/width)+y;
            if (sx >= 0 && sy >= 0 && sx < int(width) && sy < int(height)) {
                float a = asfloat(input.Load((c*pixels + sy*width + sx)*4));
                if (flags & ROUND_IN) a = bf16(a);
                acc = mad(a,weight(c*9+(y+1)*3+x+1),acc);
            }
        }
    }
    output.Store((c*pixels+p)*4,asuint(bf16(acc)));
}

// Dynamic dispatches crop the exported periodic maps at the top left.
// split and cout carry their original row stride and height for these passes.
uint mask_address(uint channel,uint p) {
    if (!split) return channel*width*height+p;
    return (channel*cout+p/width)*split+p%width;
}

float mapped(IPL_INPUT source, uint map, uint channel, uint srcPixels) {
    if (map == 0xffffffff) return 0;
    uint within = channel % 320;
    uint srcChannel = (channel / 320) * 320 + map / srcPixels * 40 + within % 40;
    if (split) {
        uint oldStride = srcPixels==34560 ? 240 : srcPixels==8640 ? 120 : 60;
        uint stride = width*oldStride/split;
        uint rows = height*oldStride/split;
        uint pos = map%srcPixels, x = pos%oldStride;
        // The second half of rest2's channel groups consumes a sparse row
        // followed by a dense row. The latter straddles two output rows.
        if (split==120 && srcPixels==34560 && (flags&1) && within>=160 && x>=120 &&
            ((pos/oldStride)&2)) x-=120-width;
        return asfloat(source.Load(4*((srcChannel*rows+pos/oldStride)*stride+x)));
    }
    return asfloat(source.Load(4 * (srcChannel * srcPixels + map % srcPixels)));
}

[numthreads(128,1,1)]
void permute(uint3 t : SV_DispatchThreadID) {
    uint pixels = width * height, p = t.x, c = t.y;
    if (p >= pixels) return;
    uint addr = mask_address((c%320)/40,p);
    float v = mapped(input,constants.Load(base+addr*4),c,p0);
    if (flags & 1) {
        uint second=addr;
        if (split==120 && c%320>=160 && ((p/width)&1)==0 && p%width>=width/2)
            second+=(120-width)/2;
        precise float vAdd = v + mapped(aux,constants.Load(p2+second*4),c,p1);
        v = vAdd;
    }
    output.Store((c*pixels+p)*4,asuint(v));
}

[numthreads(128,1,1)]
void entropy_state(uint3 t : SV_DispatchThreadID) {
    uint pixels = width*height, p = t.x, c = t.y;
    if (p >= pixels) return;
    uint slot = constants.Load(base + 4 * mask_address(c/40,p));
    uint src = (slot * cin + c)*pixels+p;
    float scale = asfloat(input.Load(src*4)) * (p2 ? asfloat(p2) : 1.0);
    uint lo = 0, hi = 59;
    while (lo < hi) {
        uint mid = (lo+hi)/2;
        if (scale > asfloat(constants.Load(p0+4*mid))) lo = mid+1;
        else hi = mid;
    }
    uint dst = c*pixels+p;
    output.Store(dst*4,lo);
    output.Store((count+dst)*4,input.Load((320*pixels+src)*4));
}

[numthreads(128,1,1)]
void restore_y(uint3 t : SV_DispatchThreadID) {
    uint pixels = width*height, p = t.x, c = t.y;
    if (p >= pixels) return;
    uint folded = 320/p0, plane = c%folded;
    uint selected = constants.Load(base+4*mask_address(plane/40,p));
    uint addr = c*pixels+p;
    precise float residual = float(asint(aux.Load(4*(plane*pixels+p)))) * (p3 ? asfloat(p3) : 1.0);
    precise float value = residual + asfloat(input.Load(4*(320*pixels+addr)));
    if (selected != c/folded) value = asfloat(asuint(value)&0x80000000);
    if (flags & 1) {
        precise float restored = asfloat(prior.Load(4*addr)) + value;
        value = restored;
    }
    output.Store(addr*4,asuint(value));
}

[numthreads(128,1,1)]
void restore_z(uint3 t : SV_DispatchThreadID) {
    uint pixels = width*height;
    if (t.x >= pixels) return;
    uint addr = t.y*pixels + t.x;
    precise float value = float(asint(input.Load(4*addr))) + asfloat(constants.Load(base+4*t.y));
    output.Store(addr*4,asuint(value));
}

uint window_location(uint query, uint key, uint window) {
    uint x = query%width, y = query/width;
    return ((y/window)*window+key/window)*width + (x/window)*window + key%window;
}

groupshared float scores[64], reduction[64];

[numthreads(64,1,1)]
void attention_weights(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint p = group.x, head = group.y, window = p0, n = window*window;
    uint pixels = width*height;
    float dot = 0;
    if (lane < n) {
        uint pos = window_location(p,lane,window);
        [unroll] for (uint d=0; d<20; ++d) {
            uint c = (head*20+d)*pixels;
            dot = mad(asfloat(input.Load((c+p)*4)),asfloat(aux.Load((c+pos)*4)),dot);
        }
    }
    float scaled = lane < n ? bf16(bf16(dot)*0.22360679774997896) : -3.402823466e38f;
    scores[lane] = scaled;
    reduction[lane] = scaled;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint k=32; k>0; k>>=1) {
        if (lane < k) reduction[lane] = max(reduction[lane],reduction[lane+k]);
        GroupMemoryBarrierWithGroupSync();
    }
    float e = lane<n ? exp(scores[lane]-reduction[0]) : 0;
    GroupMemoryBarrierWithGroupSync();
    reduction[lane] = e;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint k=32; k>0; k>>=1) {
        if (lane < k) reduction[lane] += reduction[lane+k];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane < n) output.Store(((head*pixels+p)*n+lane)*4,asuint(bf16(e/reduction[0])));
}

[numthreads(128,1,1)]
void attention_value(uint3 t : SV_DispatchThreadID) {
    uint pixels = width*height, p = t.x, c = t.y, window=p0, n=window*window;
    if (p>=pixels) return;
    uint area = (c/20*pixels+p)*n;
    float acc=0;
    for (uint key=0; key<n; ++key) {
        uint kp=window_location(p,key,window);
        acc=mad(asfloat(input.Load(4*(area+key))),asfloat(aux.Load(4*(c*pixels+kp))),acc);
    }
    uint addr=4*(c*pixels+p);
    output.Store(addr,asuint(bf16(bf16(acc)+asfloat(prior.Load(addr)))));
}

uint present16(uint i) {
    uint p = i/3;
    uint index = (i%3)*width*height+p+p0*width;
    return uint(round(saturate(asfloat(input.Load(index*4)))*65535.0));
}

[numthreads(128,1,1)]
void present_rgb16(uint3 t : SV_DispatchThreadID) {
    uint i=t.x+offset;
    if (p1 && i<count) {
        uint pair=0;
        [unroll] for(uint j=0;j<2;++j) {
            uint sampleIndex=min(2*i+j,p1*p2*p3-1), p=sampleIndex/p3;
            uint at=((p/p1+(height-p2)/2)*width+p%p1+(width-p1)/2)*3;
            uint value=p3==3 ? present16(at+sampleIndex%3)
                             : (present16(at)+present16(at+1)+present16(at+2)+1)/3;
            pair |= value<<(16*j);
        }
        output.Store(i*4,pair);
        return;
    }
    if (i<count) output.Store(i*4,present16(2*i)|(present16(2*i+1)<<16));
}
