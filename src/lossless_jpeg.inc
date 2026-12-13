// ILJ1/ILJ2: independent coefficient stripes, integer RGB predictor and exact pixel corrections.
namespace jpeg {
using Coeff = array<int16_t, 64>;
using Quant = array<uint16_t, 64>;
constexpr int order[] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
                         41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                         30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

// Q13 basis of the slow integer IDCT. Mirror the odd part for the other four samples.
template <int shift>
void inverse(const int* in, int step, int* out) {
  static constexpr int basis[4][8] = {{8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260},
                                      {8192, 9633, 4433, -2259, -8192, -11362, -10704, -6436},
                                      {8192, 6437, -4433, -11362, -8192, 2261, 10704, 9633},
                                      {8192, 2260, -10703, -6436, 8192, 9633, -4433, -11363}};
  for (int j = 0; j < 4; ++j) {
    int64_t even = 1 << (shift - 1), odd = 0;
    for (int k = 0; k < 8; k += 2) {
      even += int64_t(in[k * step]) * basis[j][k];
      odd += int64_t(in[(k + 1) * step]) * basis[j][k + 1];
    }
    out[j] = int((even + odd) >> shift);
    out[7 - j] = int((even - odd) >> shift);
  }
}

uint8_t clip(int v) {
  return uint8_t(clamp(v, 0, 255));
}

void predict(const Coeff& block, const Quant& q, uint8_t* dst, int pitch) {
  int data[64], tmp[64], row[8];
  for (int i = 0; i < 64; ++i) data[i] = block[i] * int(q[i]);
  for (int x = 0; x < 8; ++x) inverse<11>(data + x, 8, tmp + x * 8);
  for (int y = 0; y < 8; ++y) {
    inverse<18>(tmp + y, 8, row);
    for (int x = 0; x < 8; ++x) dst[y * pitch + x] = clip(128 + row[x]);
  }
}

template <bool encode>
struct Range {
  V& bytes;
  size_t pos = 0;
  uint32_t lo = 0, hi = ~0u, code = 0;
  vector<uint16_t> prob = vector<uint16_t>(32768, 32768);

  vector<uint16_t> counts;
  explicit Range(V& v, bool adaptive) : bytes(v), counts(adaptive ? 65536 : 0, 1) {
    if (!encode)
      for (int i = 0; i < 4; ++i) code = code * 256 + bytes.at(pos++);
  }
  int bit(int ctx, int value) {
    unsigned p = prob[ctx];
    uint32_t mid = lo + uint32_t((uint64_t(hi - lo) * p) >> 16);
    int one = encode ? !!value : code <= mid;
    if (one)
      hi = mid;
    else
      lo = mid + 1;
    if (ctx && !counts.empty()) {
      auto& a = counts[2 * ctx];
      auto& b = counts[2 * ctx + 1];
      if (one)
        ++a;
      else
        ++b;
      if (a + b >= 4096) {
        a = (a + 1) / 2;
        b = (b + 1) / 2;
      }
      prob[ctx] = uint16_t((unsigned(a) << 16) / (a + b));
    } else if (ctx)
      prob[ctx] = uint16_t(one ? p + ((65535 - p) >> 7) : p - (p >> 7));
    while ((lo ^ hi) < (1u << 24)) {
      if (encode)
        bytes.push_back(uint8_t(lo >> 24));
      else
        code = code * 256 + bytes.at(pos++);
      lo <<= 8;
      hi = (hi << 8) | 255;
    }
    return one;
  }
  int number(int base, int value, int limit) {
    int n = 0;
    while (n < limit && bit(base + n, value >= (2 << n) - 1)) ++n;
    int v = 1;
    for (int k = n - 1; k >= 0; --k) v = v * 2 + bit(k == n - 1 ? base + limit + n : 0, (value + 1) & (1 << k));
    return v - 1;
  }
  void finish() {
    if (encode)
      for (int i = 3; i >= 0; --i) bytes.push_back(uint8_t(lo >> (8 * i)));
    else
      ck(pos == bytes.size() && code == lo);
  }
};

struct Plane {
  int w, h, pitch;
  Quant q;
  V pixels;

  int sample(int x, int y, int sx, int sy) const {
    if (sx == 1 && sy == 1) return pixels[y * pitch + x];
    int a = x / sx, b = y / sy;
    int u = clamp(a + (x & 1 ? 1 : -1), 0, w - 1);
    int v = clamp(b + (y & 1 ? 1 : -1), 0, h - 1);
    int s = pixels[b * pitch + a];
    if (sy == 2) s = 3 * s + pixels[v * pitch + a];
    if (sx == 1) return sy == 1 ? s : (s + 1 + (y & 1)) >> 2;
    int t = pixels[b * pitch + u];
    if (sy == 1) return (3 * s + t + 1 + (x & 1)) >> 2;
    return (3 * s + 3 * t + pixels[v * pitch + u] + 8 - (x & 1)) >> 4;
  }
};

struct Odds {
  int log[512], p[1025];
  Odds() {
    // Q30 powers of 2^(1/64), for reproducible half-step log rounding.
    constexpr uint64_t one = 1ull << 30;
    uint64_t power[64] = {one};
    for (int i = 1; i < 64; ++i) power[i] = (power[i - 1] * 1085434106 + (one >> 1)) >> 30;
    for (int i = 0; i < 512; ++i) {
      int n = 2 * i + 1, exponent = logFloor(n), fraction = 0;
      while (fraction < 32 && n * one >= (power[2 * fraction + 1] << exponent)) ++fraction;
      log[i] = 32 * (exponent - 1) + fraction;
    }
    for (int i = 0; i <= 512; ++i) {
      uint64_t denominator = one + (power[2 * (i % 32)] << (i / 32));
      p[512 - i] = int(((one << 16) + denominator / 2) / denominator);
      p[512 + i] = 65536 - p[512 - i];
    }
  }
};
static const Odds odds;
// Encoding borrows quantized rows. Decoding references contiguous reconstructed blocks.
struct Source {
  const int16_t* const* rows = nullptr;
  int offset = 0;
  const Coeff* decoded = nullptr;
  explicit operator bool() const { return rows || decoded; }
  Coeff get(int x, int y) const {
    if (!rows) return decoded[y * offset + x];
    Coeff b;
    memcpy(b.data(), rows[y] + 64 * (x + offset), sizeof(b));
    return b;
  }
};

// Nonzero count predicts significance at each zigzag position. Neighbouring
// blocks provide separate priors for DC, AC magnitude and local activity.
template <bool encode>
void stripe(Plane& plane, const Job& job, V& bytes, Source src, int mode, bool render, bool quick = false,
            Source ref = {}, Coeff* decoded = nullptr) {
  Range<encode> coder(bytes, mode >= 2);
  // A four-context version of the ILJ2 mixer for significance and magnitude.
  // Learn offsets only, halving the update at powers of two up to 128 observations.
  struct Bias {
    int score = 0;
    int n = 0;
  };
  vector<Bias> table(quick ? 13000 + 8 * 4096 : 0);
  auto modelBit = [&](int a, int b, int d, int e, int value) {
    Bias& i = table[a];
    Bias& j = table[b];
    Bias& k = table[d];
    Bias& l = table[e];
    int sum = i.score + j.score + k.score + l.score;
    int p = odds.p[512 + clamp((sum + 512) >> 10, -512, 512)];
    coder.prob[0] = uint16_t(p);
    int v = coder.bit(0, value);
    int err = (v << 16) - p;
    auto update = [&](Bias& state) {
      int shift = logFloor(1 + state.n);
      state.score = clamp(state.score + (err >> shift), -524288, 524288);
      state.n += state.n < 127;
    };
    update(i);
    update(j);
    update(k);
    update(l);
    return v;
  };
  const bool spatial = mode == 3;
  const bool rich = mode == 1;
  int cols = plane.pitch / 8;
  vector<Coeff> prev(cols);
  vector<int> counts(cols);
  const Coeff zero{};
  for (int y = job.rect.y; y < job.rect.y + job.rect.h; ++y) {
    for (int x = 0; x < cols; ++x) {
      Coeff block{};
      int nz = 0;
      if (encode) {
        block = src.get(x, y);
        for (int k = 1; k < 64; ++k) nz += block[k] != 0;
      }
      auto& top = prev[x];
      auto& left = x ? prev[x - 1] : zero;
      int activity = counts[x] + (x ? counts[x - 1] : 0);
      Coeff other = ref ? ref.get(x, y) : zero;
      int rn = 0;
      if (ref)
        for (int k = 1; k < 64; ++k) rn += other[k] != 0;
      int group = magnitude(ref ? (activity + 2 * rn) / 2 : activity);
      if (spatial) {
        int node = 1;
        for (int bit = 5; bit >= 0; --bit) node = 2 * node + coder.bit(31000 + 64 * group + node, nz & (1 << bit));
        nz = node - 64;
      } else
        nz = coder.number(800 + group * 16, nz, 6);
      ck(nz <= 63);
      counts[x] = nz;
      int corr = 0;
      int last = 0;
      for (int i = 1; nz && i < 64; ++i) {
        int k = order[i], val = block[k];
        int adjacent = abs(left[k]) + abs(top[k]);
        int density = nz * 16 / (65 - i);
        int local = (k % 8 && k != 1 ? abs(block[k - 1]) : 0) + (k >= 8 && k != 8 ? abs(block[k - 8]) : 0);
        int band = rich ? magnitude(i) : logFloor(i);
        int ctx, bin = 0;
        if (spatial) {
          // Keep sparse tails separate. With five or more coefficients left, i <= 59.
          bin = nz <= 4 ? nz - 1 : 4 + (nz - 5) * 12 / (60 - i);
          int axis = k < 8 || k % 8 == 0;
          int neighbors =
              ref ? min(3, abs(other[k])) * 3 + min(2, local + adjacent) : 4 * min(2, adjacent) + min(3, local);
          ctx = ((band * 2 + axis) * 16 + bin) * 12 + neighbors;
        } else {
          ctx = (rich ? (i * 16 + magnitude(nz)) : (i / 4) * 16 + density) * 4 + (adjacent != 0) * 2 +
                (last == i - 1);
        }
        if (nz < 64 - i &&
            !(quick
                  ? modelBit(ctx, 3000 + k * 16 + bin, 4100 + bin * 256 + min(15, i - last) * 16 + min(15, local),
                             8300 + bin * 256 + min(15, adjacent) * 16 + min(15, abs(other[k])), val)
                  : coder.bit(1200 + ctx, val)))
          continue;
        int levels = spatial ? 10 : 8;
        if (ref) adjacent += abs(other[k]) * 3;
        int energy = min(levels - 1, logFloor(1 + (rich ? adjacent : local + adjacent)));
        int model = (band * levels + energy) * 6 + (rich ? logFloor(nz) : (density * 6 >> 4));
        int mag;
        if (quick) {
          int n = 0;
          while (n < 15) {
            int base = 13000 + min(7, n) * 4096;
            if (!modelBit(
                    base + model, base + 512 + k * 16 + density,
                    base + 1536 + band * 128 + min(7, logFloor(1 + abs(other[k]))) * 16 + density,
                    base + 2560 + band * 128 + min(7, logFloor(1 + local)) * 16 + min(15, logFloor(1 + adjacent)),
                    abs(val) >= (2 << n)))
              break;
            ++n;
          }
          mag = 1;
          for (int j = n - 1; j >= 0; --j) {
            coder.prob[0] = 32768;
            mag = mag * 2 + coder.bit(j == n - 1 ? 5400 + 31 * model + 15 + n : 0, abs(val) & (1 << j));
          }
        } else
          mag = 1 + coder.number(5400 + 31 * model, abs(val) - 1, 15);
        int signCtx = k * 4 + (left[k] < 0) * 2 + (top[k] < 0);
        if (spatial) {
          int prior = (k < 8 ? top[k] : 0) + (k % 8 == 0 ? left[k] : 0);
          signCtx = k * 3 + 1 + (prior > 0) - (prior < 0);
        }
        if (ref && other[k]) {
          int dir = (other[k] < 0 ? -corr : corr);
          signCtx = 256 + band * 18 + (dir < 0) * 9 + min(8, logFloor(1 + abs(dir)));
        }
        coder.prob[0] = 32768;
        int sign = coder.bit(30000 + signCtx, val < 0);
        ck(mag <= 32767 + sign);
        block[k] = int16_t(sign ? -mag : mag);
        if (ref) corr += clamp(int(other[k]) * block[k], -64, 64);
        last = i;
        --nz;
      }
      // Match the mean boundary samples in the transform domain.
      auto edge = [&](const Coeff& neighbor, int step) {
        static constexpr int weights[] = {8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260};
        int64_t sum = 0;
        for (int i = 1; i < 8; ++i) {
          int k = i * step;
          sum += int64_t((i & 1 ? -neighbor[k] : neighbor[k]) - block[k]) * plane.q[k] * weights[i];
        }
        return neighbor[0] + int(clamp<int64_t>(sum / (8192 * plane.q[0]), -65536, 65536));
      };
      int l = x ? edge(left, 1) : 0;
      int t = y > job.rect.y ? edge(top, 8) : 0;
      int pred = clamp(!x ? t : y == job.rect.y ? l : (l + t) / 2, -32768, 32767);
      int dcGroup = min(20, magnitude(abs(l - t) + (spatial ? counts[x] / 2 : 0)));
      int dc = pred + unzigzag(coder.number(1 + 36 * dcGroup, zigzag(block[0] - pred), 17));
      ck(dc >= -32768 && dc <= 32767);
      block[0] = int16_t(dc);
      if (decoded) decoded[y * cols + x] = block;
      top = block;
      if (render) predict(block, plane.q, &plane.pixels[8 * (y * plane.pitch + x)], plane.pitch);
    }
  }
  coder.finish();
}

#include "lossless_jpeg_mix.inc"

// Limit the full-frame candidate's working set. Larger frames still use IPG2.
bool canMix(int w, int h) {
  return w <= 65535 && h <= 65535 && int64_t(w) * h >= 262144 && int64_t(w) * h <= (64 << 20);
}

template <bool encode, class Packet>
V process(Packet& packet, int workers, const Source* src = nullptr, const uint8_t* reference = nullptr,
          size_t pitch = 0, const std::shared_future<void>& ready = {}) {
  const int w = getLE(packet, 4, 2), h = getLE(packet, 6, 2);
  const bool full = packet.at(3) == '2';
  const bool mixed = full && packet.at(11) != 0x81;
  ck(w && h && packet.at(8) == 8);
  ck(full ? canMix(w, h) && (packet.at(11) == 0x84 || packet.at(11) == 0x81 || packet.at(11) == 0x94)
          : w <= 3840 && h <= 2160);
  int sx = packet.at(9), sy = packet.at(10);
  ck((sx == 1 || sx == 2) && (sy == 1 || sy == 2));
  const int preset = packet.at(11) & (full ? 15 : 127);
  ck(preset >= 1 && preset <= 4);
  // ILJ2 uses 14/8/8 stripes for l1 and four per plane for mmax.
  // Retain the two-stripe mmax and both ILJ1 layouts for older packets.
  const int stripes = full && !mixed ? 8 : full && packet[11] == 0x94 ? 4 : packet[11] & 128 ? 2 : 5;
  size_t pos = 12 + 3 * 128, quantPos = 12;
  Plane planes[3];
  vector<Job> jobs;
  vector<Coeff> decoded[2];
  const bool fullChroma = sx == 1 && sy == 1;
  int first[4]{};
  for (int c = 0; c < 3; ++c) {
    auto& p = planes[c];
    p.w = c ? (w + sx - 1) / sx : w;
    p.h = c ? (h + sy - 1) / sy : h;
    p.pitch = (p.w + 7) & ~7;
    for (auto& q : p.q) {
      q = uint16_t(getLE(packet, quantPos, 2));
      ck(q && q <= 255);
      quantPos += 2;
    }
    int rows = (p.h + 7) / 8;
    p.pixels.resize(rows * 8 * p.pitch);
    if (!encode && full && (c == 1 || (c == 0 && fullChroma))) decoded[c].resize(rows * (p.pitch / 8));
    int n = full && !mixed && !c ? 14 : stripes;
    int step = (rows + n - 1) / n;
    for (int y = 0; y < rows; y += step) {
      Job j{{0, y, 0, min(step, rows - y)}, c};
      j.compactQ = mixed ? 4 : (preset == 1 || preset == 4 ? 3 : 0);
      if (!encode) {
        size_t len = getLE(packet, pos, 4);
        pos += 4;
        ck(len >= 5 && len <= packet.size() - pos && (full ? packet[pos] == j.compactQ : packet[pos] <= 3));
        j.compactQ = packet[pos];
        j.bitstream.assign(packet.begin() + pos + 1, packet.begin() + pos + len);
        pos += len;
      }
      jobs.push_back(move(j));
    }
    first[c + 1] = int(jobs.size());
  }
  auto processStripe = [&](Job& j) {
    int c = j.component;
    auto& p = planes[c];
    if (full) {
      auto blocks = [&](int i) { return encode ? src[i] : Source{nullptr, p.pitch / 8, decoded[i].data()}; };
      Source ref = c == 2 || (c == 1 && fullChroma) ? blocks(c - 1) : Source{};
      Source lum = c == 2 && fullChroma ? blocks(0) : Source{};
      auto dst = !encode && c < 2 && !decoded[c].empty() ? decoded[c].data() : nullptr;
      Source input = encode ? src[c] : Source{};
      if (mixed)
        mix::stripe<encode>(p, j, input, ref, lum, dst);
      else
        stripe<encode>(p, j, j.bitstream, input, 3, true, true, ref, dst);
      return;
    }
    stripe<encode>(p, j, j.bitstream, encode ? src[c] : Source{}, j.compactQ, true);
    if (encode && preset == 4)
      for (int mode : {0, 1, 2}) {
        V alt;
        stripe<true>(p, j, alt, src[c], mode, false);
        if (alt.size() < j.bitstream.size()) {
          j.bitstream.swap(alt);
          j.compactQ = mode;
        }
      }
  };
  // A chroma stripe reads co-located blocks from earlier components.
  if (!encode && full) {
    for (int c = 0; c < 3; ++c) runJobs(jobs, workers, processStripe, first[c], first[c + 1] - first[c]);
  } else
    runJobs(jobs, workers, processStripe);
  if constexpr (encode)
    for (auto& j : jobs) {
      putLE(packet, uint32_t(j.bitstream.size() + 1), 4);
      packet.push_back(uint8_t(j.compactQ));
      append(packet, j.bitstream);
    }
  // Check each row while it is still hot. Full-frame encodes only retain
  // predictions for rows requiring a correction.
  const bool checkRows = encode && full;
  const size_t size = size_t(w) * h * 3;
  V rgb(checkRows ? 0 : size);
  vector<V> mismatches(checkRows ? h : 0);
  if constexpr (encode) {
    ready.get();
    if (checkRows) ck(pitch == size_t(w) * 3);
  }
  runJobs(
      jobs, workers,
      [&](Job& j) {
        V scratch(checkRows ? w * 3 : 0);
        for (int y = j.rect.y * 8; y < min(h, (j.rect.y + j.rect.h) * 8); ++y) {
          auto dst = checkRows ? scratch.data() : rgb.data() + 3 * y * w;
          for (int x = 0; x < w; ++x) {
            int Y = planes[0].pixels[y * planes[0].pitch + x];
            int u = planes[1].sample(x, y, sx, sy) - 128, v = planes[2].sample(x, y, sx, sy) - 128;
            *dst++ = clip(Y + ((91881 * v + 32768) >> 16));
            *dst++ = clip(Y + ((32768 - 22554 * u - 46802 * v) >> 16));
            *dst++ = clip(Y + ((116130 * u + 32768) >> 16));
          }
          if (checkRows && memcmp(scratch.data(), reference + y * pitch, w * 3)) mismatches[y] = scratch;
        }
      },
      0, first[1]);
  // Correct clipped values and interpolation across tile edges, terminating at RGB size.
  if constexpr (encode) {
    auto gap = [&](size_t n) {
      while (n >= 128) {
        packet.push_back(uint8_t(n | 128));
        n >>= 7;
      }
      packet.push_back(uint8_t(n));
    };
    size_t next = 0;
    for (int y = 0; y < h; ++y) {
      auto row = reference + y * pitch;
      size_t base = 3 * w * y;
      if (checkRows && mismatches[y].empty()) continue;
      auto predicted = checkRows ? mismatches[y].data() : rgb.data() + base;
      if (!checkRows && !memcmp(predicted, row, 3 * w)) continue;
      for (int j = 0; j < 3 * w; ++j) {
        size_t i = base + j;
        if (predicted[j] == row[j]) continue;
        gap(i - next);
        packet.push_back(predicted[j] = row[j]);
        next = i + 1;
      }
    }
    gap(size - next);
    putLE(packet, checkRows ? checksum(reference, size) : checksum(rgb), 4);
    return {};
  } else {
    size_t i = 0;
    for (;;) {
      for (int shift = 0;; shift += 7) {
        ck(shift <= 21);
        auto b = packet.at(pos++);
        i += size_t(b & 127) << shift;
        if (b < 128) break;
      }
      if (i == rgb.size()) break;
      ck(i < rgb.size());
      rgb[i++] = packet.at(pos++);
    }
    ck(pos + 4 == packet.size() && checksum(rgb) == getLE(packet, pos, 4));
    V out(rgb.size() * 2);
    for (size_t j = 0; j < rgb.size(); ++j) out[2 * j] = rgb[j];
    return out;
  }
}
}  // namespace jpeg
