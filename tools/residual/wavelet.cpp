// Binary arithmetic coding for signed subband coefficients, one adaptive model per band.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

struct Model {
    unsigned ones = 1, total = 2;
};

struct Coder {
    uint8_t *p, *end;
    bool decoding;
    uint32_t lo = 0, hi = UINT32_MAX, code = 0;

    void shift() {
        if (p == end) throw 1;
        if (decoding) code = (code << 8) | *p++;
        else *p++ = uint8_t(lo >> 24);
        lo <<= 8;
        hi = (hi << 8) | 255;
    }

    bool bit(Model& m, bool value) {
        uint64_t range = uint64_t(hi) - lo + 1;
        uint32_t split = lo + uint32_t(std::max<uint64_t>(1, range * m.ones / m.total));
        if (decoding) value = code < split;
        if (value) hi = split - 1;
        else lo = split;
        while ((lo ^ hi) < (1u << 24)) shift();
        m.ones += value;
        if (++m.total == 4096) {
            m.total = 2048;
            m.ones = std::min(2047u, (m.ones + 1) / 2);
        }
        return value;
    }
};

extern "C" __declspec(dllexport) int process(int16_t *data, int w, int h, int groups,
        int mode, uint8_t *buffer, int size, bool decode) {
    Coder c{buffer, buffer + size, decode};
    try {
        if (decode) for (int i = 0; i < 4; i++) c.shift();
        Model present;
        for (int b = 0; b < 256; ++b) {
            Model count[8][8], sign[3];
            auto p = data + b*w*h;
            if (mode >= 3 && !c.bit(present, !decode && std::any_of(
                    p, p + w*h, [](int16_t k){ return k != 0; }))) continue;
            int low = (b/groups/4)*groups + b%groups;
            for (int i = 0; i < w*h; ++i) {
                int left = i%w ? p[i-1] : 0;
                int up = i >= w ? p[i-w] : 0;
                int ctx = mode%3 ? std::min(3, abs(left) + abs(up)) : 0;
                if (mode%3 == 2 && low < b && data[low*w*h + i]) ctx += 4;
                int mag = abs(p[i]), n = 0;
                while (c.bit(count[ctx][std::min(n,7)], n < mag))
                    if (++n > INT16_MAX) return -1;
                if (n) {
                    int s = mode%3 ? (left+up > 0) - (left+up < 0) : 0;
                    if (c.bit(sign[1+s], p[i]<0)) n = -n;
                }
                if (decode) p[i] = int16_t(n);
            }
        }
        if (!decode) for (int i = 0; i < 4; i++) c.shift();
        return int(c.p - buffer);
    } catch (int) {
        return -1;
    }
}
