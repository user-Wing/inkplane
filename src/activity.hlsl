// Each 8x8 group analyzes one native Y, U or V cell. Read a single packed
// input and return two words per cell for the causal CPU encoder.
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer cells : register(u0);
cbuffer Plane : register(b0) {
    uint width, height, firstSample, firstCell;
    uint frameWidth, frameHeight, rasterWord, rgbInput;
};
groupshared float samples[64];
groupshared float4 sums[64];
groupshared float2 bounds[64];
static const float coverage[8] = {0,0,0,0.25,0.75,1,1,1};

int3 rgbAt(uint2 pos) {
    pos = min(pos, uint2(frameWidth-1,frameHeight-1));
    uint p = source.Load(4*(pos.y*frameWidth+pos.x));
    return int3(p&255, (p>>8)&255, (p>>16)&255);
}
int chroma(int3 p, bool isU) {
    int s = isU ? -1922201*p.x-6466407*p.y+8388608*p.z : 8388608*p.x-7619421*p.y-769187*p.z;
    // Split the rounding carry so a saturated blue or red never overflows int.
    return min(255,128+(s>>24)+int((uint(s)&0xffffff)>=8388608));
}
uint sampleAt(uint2 pos) {
    if (rgbInput == 0) {
        uint index = firstSample + pos.y*width + pos.x;
        return (source.Load((index>>1)*4) >> (16*(index&1))) & 65535;
    }
    if (firstSample == 0) {
        uint3 p = uint3(rgbAt(pos));
        return ((3566836u*p.x+11999065u*p.y+1211315u*p.z+8388608u)>>24)*4;
    }
    bool isU = firstSample == frameWidth*frameHeight;
    uint2 p = 2*pos;
    int sum = chroma(rgbAt(p),isU) + chroma(rgbAt(p+uint2(1,0)),isU)
            + chroma(rgbAt(p+uint2(0,1)),isU) + chroma(rgbAt(p+uint2(1,1)),isU);
    return ((uint(sum)+2u)>>2)*4u;
}

[numthreads(8,8,1)]
void main(uint3 group : SV_GroupID, uint3 xy : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint2 pos = min(group.xy * 8 + xy.xy, uint2(width-1, height-1));
    float c = float(sampleAt(pos));
    samples[lane] = c;
    sums[lane] = float4(c, xy.x < 4 ? c : 0, xy.y < 4 ? c : 0, 0);
    bounds[lane] = c.xx;
    GroupMemoryBarrierWithGroupSync();
    uint2 realPos = group.xy*8+xy.xy;
    if (rgbInput && (xy.x&1)==0 && realPos.x<width && realPos.y<height) {
        uint word = rasterWord + realPos.y*((width+1)/2) + realPos.x/2;
        cells.Store(4*word, uint(c) | (uint(samples[lane+1])<<16));
    }
    [unroll] for (uint n = 32; n > 0; n >>= 1) {
        if (lane < n) {
            sums[lane] += sums[lane+n];
            bounds[lane] = float2(min(bounds[lane].x,bounds[lane+n].x), max(bounds[lane].y,bounds[lane+n].y));
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float3 s = sums[0].xyz;
    bool vertical = abs(s.x-2*s.y) >= abs(s.x-2*s.z);
    float a = (vertical ? s.y : s.z) / 32, b = s.x / 32 - a;
    float lineValue = a + (b-a) * coverage[vertical ? xy.x : xy.y];
    float smooth = (samples[lane - (xy.x > 0)] + samples[lane + (xy.x < 7)]
                  + samples[lane - 8*(xy.y > 0)] + samples[lane + 8*(xy.y < 7)]) * 0.25;
    GroupMemoryBarrierWithGroupSync(); // All lanes have read the shared sums.
    sums[lane].xy = float2(abs(c-smooth), abs(c-s.x/64)-abs(c-lineValue));
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint k = 32; k > 0; k >>= 1) {
        if (lane < k) sums[lane].xy += sums[lane+k].xy;
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) {
        uint cell = firstCell + group.y*((width+7)/8) + group.x;
        cells.Store2(8*cell, uint2(uint(bounds[0].x) | (uint(bounds[0].y)<<16),
                     uint(sums[0].x/64) | (uint(max(0.f,sums[0].y)/64)<<16)));
    }
}
