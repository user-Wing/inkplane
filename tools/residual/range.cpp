#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstdlib>

// A byte range coder. Each binary model starts with a half-count on both sides.
struct Model {
    uint16_t z = 1, n = 2;
};

template<bool Read>
struct Range {
    uint8_t* buf;
    int cap, pos = 0;
    uint32_t code = 0, range = UINT32_MAX;
    uint64_t low = 0;
    int pending = 1;
    uint8_t cache = 0;

    void shift() {
        if constexpr (Read) {
            code = (code << 8) | (pos < cap ? buf[pos] : 0);
            ++pos;
        } else {
            unsigned carry = unsigned(low >> 32);
            if (uint32_t(low) < 0xff000000u || carry) {
                do {
                    if (pos < cap) buf[pos] = uint8_t(cache + carry);
                    ++pos;
                    cache = 255;
                } while (--pending);
                cache = uint8_t(low >> 24);
            }
            ++pending;
            low = uint32_t(low) << 8;
        }
    }

    bool bit(bool b, Model& m) {
        uint32_t split = (range / m.n) * m.z;
        if constexpr (Read) b = code >= split;
        if (b) {
            if constexpr (Read) code -= split;
            else low += split;
            range -= split;
        } else {
            range = split;
            m.z += 2;
        }
        m.n += 2;
        if (m.n >= 8192) {
            m.z = (m.z + 1) / 2;
            m.n = m.n / 2 + 1;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            shift();
        }
        return b;
    }
};

template<bool Read>
int process(int16_t* data, int blocks, int size, int cols, const uint8_t* guide, int mode,
            uint8_t* buf, int cap) {
    Range<Read> r{buf, cap};
    if (Read) for (int i=0; i<5; ++i) r.shift();
    std::vector<Model> nonzero(size*12), more(size*8), signs(size);
    std::vector<int> totals(blocks, 0);
    for (int i=0; i<blocks; ++i) {
        int past = (i % cols ? totals[i-1] : 0) + (i >= cols ? totals[i-cols] : 0);
        int count = 0;
        for (int j=0; j<size; ++j) {
            int a = std::abs(int(data[j]));
            int activity = (past+count*2)*64;
            int ctx = (mode&1) ? (activity > 0) + (activity > 6*size) + (activity > 24*size) : 0;
            if (mode&2) ctx += 4*guide[i];
            if (!r.bit(a != 0, nonzero[j*12+ctx])) {
                if (Read) data[j] = 0;
                continue;
            }
            ++count;
            int v = 1;
            while (r.bit(v < a, more[j*8+std::min(7,v-1)])) {
                if (++v > 16384) return -1;
            }
            bool neg = r.bit(data[j] < 0, signs[j]);
            if (Read) data[j] = int16_t(neg ? -v : v);
        }
        totals[i] = count;
        data += size;
    }
    if (!Read) for (int i=0; i<5; ++i) r.shift();
    return r.pos > cap ? -1 : r.pos;
}

extern "C" __declspec(dllexport) int run(int decode, int16_t* data, int blocks, int size,
                                        int cols, const uint8_t* guide, int mode, uint8_t* buf, int cap) {
    return (decode ? process<true> : process<false>)(data, blocks, size, cols, guide, mode, buf, cap);
}
