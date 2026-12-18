// ILG1: recover a scaled 10-bit luma/chroma lattice and code exact RGB corrections.
// Include inside namespace lossless, after the shared rANS primitives and checksum.
namespace grid420 {
inline int luma(const uint16_t* p) {
  return int((1077016LL * p[0] + 2114412LL * p[1] + 410599LL * p[2] + (1 << 27)) >> 28);
}

inline int med(int l, int t, int d) {
  return l + t - clamp(d, min(l, t), max(l, t));
}

using Plane = vector<int16_t>;
constexpr int nc = 24;
using Planes = array<Plane, 6>;

template <class F>
void parallel(int count, int workers, F work) {
  vector<Job> jobs(count);
  runJobs(jobs, workers, [&](Job& j) { work(int(&j - jobs.data())); }, 0, count);
}

void estimate(const uint16_t* p, int w, int h, Planes& planes) {
  for (int i = 0; i < w * h; ++i) planes[0][i] = int16_t(luma(p + 3 * i));
  const int cw = w / 2, ch = h / 2;
  // Invert the average of both vertical interpolation phases, a diagonally
  // dominant five-tap stencil. The solver is needed only on the encoder.
  parallel(2, 2, [&](int index) {
    const int c = 1 + index;
    vector<double> q(cw * ch), z, next(q.size());
    for (int y = 0; y < ch; ++y) {
      for (int x = 0; x < cw; ++x) {
        double a = 0;
        for (int k = 0; k < 2; ++k) {
          int i = (2 * y + k) * w + 2 * x;
          const auto* b = p + 3 * i;
          if (min({b[0], b[1], b[2]}) == 0 || max({b[0], b[1], b[2]}) == 65535) {
            b += 3;
            ++i;
          }
          a += (256 * int(b[c == 1 ? 0 : 2]) - 19078 * planes[0][i]) / (c == 1 ? 26150.0 : 33050.0);
        }
        q[y * cw + x] = a * .5;
      }
    }
    z = q;
    for (int it = 0; it < 6; ++it) {
      for (int y = 0; y < ch; ++y) {
        auto row = [&](int j) { return z.data() + clamp(y + j, 0, ch - 1) * cw; };
        auto a = row(-2), b = row(-1), d = row(1), e = row(2);
        for (int x = 0; x < cw; ++x) {
          const int i = y * cw + x;
          next[i] = (4096 * q[i] - 319.5 * (b[x] + d[x]) + 57.5 * (a[x] + e[x])) / 3572;
        }
      }
      z.swap(next);
    }
    for (int i = 0; i < cw * ch; ++i) planes[c][i] = int16_t(clamp(int(round(z[i])), -1024, 1023));
  });
}

template <bool encode, class Pixel>
void correct(Pixel* p, int w, int h, Planes& planes, int workers) {
  const int cw = w / 2, ch = h / 2;
  parallel(h, workers, [&](int y) {
    const int dir = y & 1 ? -1 : 1;
    for (int x = 0; x < cw; ++x) {
      auto interp = [&](int c) {
        auto row = [&](int j) { return planes[c][clamp(y / 2 + j * dir, 0, ch - 1) * cw + x]; };
        return (-115 * row(-2) + 985 * row(-1) + 3572 * row(0) - 346 * row(1)) >> 5;
      };
      const int v = interp(1), u = interp(2);
      const int64_t d[3] = {26150LL * v, -13320LL * v - 6418LL * u, 33050LL * u};
      for (int k = 0; k < 2; ++k) {
        const int i = y * w + 2 * x + k;
        const int64_t a = 19078LL * 128 * planes[0][i] + 16384;
        for (int c = 0; c < 3; ++c) {
          const int pred = clamp(int((a + d[c]) >> 15), 0, 65535);
          if constexpr (encode)
            planes[c + 3][i] = int16_t(p[3 * i + c] - pred);
          else
            p[3 * i + c] = uint16_t(planes[c + 3][i] + pred);
        }
      }
    }
  });
}

template <bool encode, class Code>
void walk(Plane& a, int w, Code code) {
  for (int i = 0, x = 0; i < int(a.size()); ++i) {
    const int l = x ? a[i - 1] : 0;
    const int t = i >= w ? a[i - w] : l;
    const int d = x && i >= w ? a[i - w - 1] : t;
    const int tr = x + 1 < w && i >= w ? a[i - w + 1] : t;
    const int ctx = magnitude(abs(l - d) + abs(t - d) + abs(t - tr));
    const int pred = med(l, t, d);
    if constexpr (encode)
      code(ctx, zigzag(int16_t(a[i] - pred)));
    else
      a[i] = int16_t(pred + unzigzag(code(ctx, 0)));
    if (++x == w) x = 0;
  }
}

void write(Plane& a, int w, V& out) {
  array<Counts, nc> hist{};
  vector<uint32_t> syms(a.size());
  auto* dst = syms.data();
  walk<true>(a, w, [&](int ctx, unsigned code) {
    const int t = token(code, false);
    ++hist[ctx][t];
    *dst++ = (ctx << 24) | (t << 16) | code;
  });
  vector<Model> models(nc);
  for (int i = 0; i < nc; ++i) {
    const auto freq = normalize(hist[i]);
    models[i].set(freq, false);
    for (auto n : freq) putLE(out, n, 2);
  }
  AnsWriter ans;
  ans.bytes.reserve(a.size());
  for (auto it = syms.rbegin(); it != syms.rend(); ++it) {
    const auto& m = models[*it >> 24];
    const int t = (*it >> 16) & 255, n = tailBits(t);
    if (n) ans.put(*it & ((1 << n) - 1), 1, n);
    ans.put(m.cdf[t], m.cdf[t + 1] - m.cdf[t], scaleBits);
  }
  putLE(out, uint32_t(ans.bytes.size()) + 4, 4);
  append(out, ans.bytes);
  putLE(out, ans.state, 4);
}

void read(Plane& a, int w, const V& in, size_t pos) {
  vector<Model> models(nc);
  for (auto& m : models) {
    Counts freq;
    for (auto& n : freq) {
      n = getLE(in, pos, 2);
      pos += 2;
    }
    m.set(freq, true);
  }
  const size_t len = getLE(in, pos, 4);
  pos += 4;
  AnsReader ans(in, pos, pos + len);
  walk<false>(a, w, [&](int ctx, unsigned) {
    const auto& m = models[ctx];
    ck(m.cdf.back() == scale);
    const int t = m.symbol[ans.get(scaleBits)];
    ck(t <= token(65535, false));
    ans.advance(m.cdf[t], m.cdf[t + 1] - m.cdf[t], scaleBits);
    const int n = tailBits(t);
    const unsigned tail = ans.get(n);
    if (n) ans.advance(tail, 1, n);
    return unpack(t, tail, n, false);
  });
  ck(ans.pos == ans.start && ans.state == ansFloor);
}
}  // namespace grid420

bool canGrid420(const V& raw, int w, int h, int bits) {
  if (bits != 16 || w < 64 || h < 64 || (w & 1) || (h & 1) || raw.size() != size_t(w) * h * 6) return false;
  auto* src = reinterpret_cast<const uint16_t*>(raw.data());
  int samples = 0, hits = 0;
  for (int y = 1; y < h; y += max(1, h / 64))
    for (int x = 0; x < w; x += 2 * max(1, w / 192)) {
      const auto* p = src + 3 * (y * w + x);
      const int r = int(p[3]) - p[0], g = int(p[4]) - p[1], b = int(p[5]) - p[2];
      if (!(r | g | b)) continue;
      ++samples;
      if (max({r, g, b}) - min({r, g, b}) <= 1 && abs(256 * g - 19078 * int(round(256. * g / 19078))) <= 256) ++hits;
    }
  return hits >= 32 && 4 * hits >= 3 * samples;
}

V packGrid420(const V& raw, int w, int h) {
  checkFrame(w, h, 16, 0);
  ck(!(w & 1) && !(h & 1) && raw.size() == size_t(w) * h * 6);
  V out{'I', 'L', 'G', '1'};
  putLE(out, w, 2);
  putLE(out, h, 2);
  putLE(out, checksum(raw), 4);
  grid420::Planes planes;
  for (int c = 0; c < 6; ++c) planes[c].resize((c == 1 || c == 2) ? w * h / 4 : w * h);
  auto* p = reinterpret_cast<const uint16_t*>(raw.data());
  grid420::estimate(p, w, h, planes);
  grid420::correct<true>(p, w, h, planes, 32);
  array<V, 6> streams;
  grid420::parallel(6, 6, [&](int c) {
    grid420::write(planes[c], (c == 1 || c == 2) ? w / 2 : w, streams[c]);
  });
  for (const auto& stream : streams) append(out, stream);
  return out;
}

V unpackGrid420(const V& packet, int workers) {
  ck(packet.size() >= 12 && !memcmp(packet.data(), "ILG1", 4));
  const int w = getLE(packet, 4, 2), h = getLE(packet, 6, 2);
  checkFrame(w, h, 16, 0);
  ck(!(w & 1) && !(h & 1));
  // Check each frequency table and payload boundary before parallel reads.
  size_t pos = 12;
  array<size_t, 6> offsets;
  for (auto& offset : offsets) {
    offset = pos;
    constexpr size_t table = grid420::nc * alphabet * 2;
    ck(packet.size() - pos >= table + 4);
    const size_t len = getLE(packet, pos + table, 4);
    pos += table + 4;
    ck(len >= 4 && len <= packet.size() - pos);
    pos += len;
  }
  ck(pos == packet.size());
  grid420::Planes planes;
  grid420::parallel(6, workers, [&](int c) {
    planes[c].resize((c == 1 || c == 2) ? w * h / 4 : w * h);
    grid420::read(planes[c], (c == 1 || c == 2) ? w / 2 : w, packet, offsets[c]);
    if (c == 1 || c == 2)
      for (int a : planes[c]) ck(a >= -1024 && a <= 1023);
  });
  V raw(size_t(w) * h * 6);
  grid420::correct<false>(reinterpret_cast<uint16_t*>(raw.data()), w, h, planes, workers);
  ck(checksum(raw) == getLE(packet, 8, 4));
  return raw;
}
