ByteAddressBuffer source : register(t0);
ByteAddressBuffer tables : register(t1);
RWByteAddressBuffer target : register(u0);
cbuffer Viewport : register(b0) {
    uint srcW, srcH, dstW, dstH, contentW, contentH, stage, flags;
};
cbuffer Table : register(b1) { uint offset, stride, lutOffset, lutMask; };

[numthreads(16, 8, 1)]
void main(uint3 pos : SV_DispatchThreadID) {
    if (pos.x >= dstW || pos.y >= dstH) return;
    uint outAddr = 4 * (pos.y * dstW + pos.x);
    if (stage == 0) {
        uint p = source.Load(outAddr);
        // The empty profile has a single zero word. Even a flattened branch
        // must address that word, never an absent 256x256 table.
        [branch] if (lutMask) p ^= tables.Load(4 * (lutOffset + (p & lutMask)));
        if (flags & 2) {
            uint a = p >> 24;
            uint3 rgb = uint3(p & 255, (p >> 8) & 255, (p >> 16) & 255);
            rgb = (rgb * a + (255 - a) * 255 + 127) / 255;
            p = rgb.x | (rgb.y << 8) | (rgb.z << 16);
        }
        target.Store(outAddr, p);
        return;
    }
    uint x = min(pos.x, contentW - 1), y = min(pos.y, contentH - 1);
    uint row = 4 * (offset + (stage == 1 ? x : y) * stride);
    uint first = tables.Load(row), count = tables.Load(row + 4);
    uint addr = stage == 1 ? min(pos.y,srcH-1) * srcW + first : first * srcW + x;
    uint step = stage == 1 ? 1 : srcW;
    int3 sum = 1 << 21;
    for (uint i = 0; i < count; ++i) {
        uint p = source.Load(4 * addr);
        int weight = asint(tables.Load(row + 8 + 4 * i));
        sum += int3(p & 255, (p >> 8) & 255, (p >> 16) & 255) * weight;
        addr += step;
    }
    uint3 rgb = uint3(clamp(sum >> 22, 0, 255));
    target.Store(outAddr, rgb.x | (rgb.y << 8) | (rgb.z << 16));
}
