// ILJ2. Model each decision with 16 online estimators shared within a stripe.
namespace mix {
using Features = array<int, 16>;
template <bool enc>
struct Mix {
  Range<enc> rc;
  struct Count {
    uint16_t a, b;
    int adjust;
  };
  vector<Count> table = vector<Count>(6 * 16 * 8192);
  array<Features, 768> weights;
  explicit Mix(V& bytes) : rc(bytes, false) {
    for (auto& w : weights) w.fill(2048);
  }
  int bit(int type, int group, Features key, int val) {
    auto& w = weights[type * 128 + group];
    Count* hist[16];
    int x[16], sum = 0;
    for (int j = 0; j < 16; ++j) {
      int id = key[j] & 8191;
      auto& h = table[(type * 16 + j) * 8192 + id];
      hist[j] = &h;
      x[j] = odds.log[h.a] - odds.log[h.b];
      sum += x[j] * w[j] + h.adjust;
    }
    int p = odds.p[512 + clamp((sum + 16384) >> 15, -512, 512)];
    rc.prob[0] = uint16_t(p);
    int v = rc.bit(0, val);
    // Correct the residual both per context and per feature group.
    int err = (v << 16) - p;
    for (int j = 0; j < 16; ++j) {
      auto& h = *hist[j];
      int rate = clamp(10 - logFloor(1 + h.a + h.b), 0, 7);
      h.adjust = clamp(h.adjust + (((err * (1 << rate)) + 128) >> 8), -1200000, 1200000);
      if (v)
        ++h.a;
      else
        ++h.b;
      if (h.a + h.b >= 512) {
        h.a >>= 1;
        h.b >>= 1;
      }
      w[j] = clamp(w[j] + ((x[j] * err + 32768) >> 16), -131072, 131072);
    }
    return v;
  }
};
int level(int a) {
  return min(7, logFloor(1 + abs(a)));
}
int sg(int a) {
  return 1 + (a > 0) - (a < 0);
}
template <bool enc>
void stripe(Plane& p, Job& job, Source src, Source ref, Source lum, Coeff* decoded) {
  const int cols = p.pitch / 8;
  Mix<enc> code(job.bitstream);
  const Coeff zero{};
  vector<Coeff> above(cols);
  vector<int> nzs(cols), delta(cols);
  // Local least-squares prediction from co-located color components.
  struct Stats {
    int xy = 0, x2 = 0;
    void add(int x, int v) {
      x = clamp(x, -127, 127);
      v = clamp(v, -127, 127);
      xy += x * v;
      x2 += x * x;
    }
    int estimate(int x) const { return int(clamp<int64_t>(int64_t(x) * xy / (x2 + 4), -65536, 65536)); }
  };
  vector<array<Stats, 2>> priors(cols);
  for (int y = 0; y < job.rect.h; ++y) {
    for (int x = 0; x < cols; ++x) {
      int id = (job.rect.y + y) * cols + x;
      auto& top = above[x];
      auto& left = x ? above[x - 1] : zero;
      const auto input = enc ? src.get(x,job.rect.y+y) : zero;
      const auto other = ref ? ref.get(x,job.rect.y+y) : zero;
      const auto light = lum ? lum.get(x,job.rect.y+y) : zero;
      Coeff b{};
      int nz = 0, refnz = 0, ynz = 0;
      for (int k = 1; k < 64; ++k) {
        if (enc) nz += input[k] != 0;
        refnz += other[k] != 0;
        ynz += light[k] != 0;
      }
      int nl = x ? nzs[x - 1] : 0, nt = nzs[x], act = magnitude(nl + nt);
      // Six-bit tree for the number of nonzero AC coefficients.
      int node = 1;
      for (int i = 5; i >= 0; --i) {
        node =
            2 * node +
            code.bit(0, 5 - i,
                     {node, node * 16 + act, node * 64 + nl, node * 64 + nt, node * 64 + refnz, node * 64 + ynz,
                      node * 128 + act * 8 + level(refnz), node * 64 + level(nl) * 8 + level(nt),
                      node * 128 + nl + nt, node * 64 + (nl + nt) / 2, node * 128 + level(refnz) * 16 + level(ynz),
                      node * 16 + magnitude(refnz), node * 16 + magnitude(ynz), node * 8 + level(abs(nl - nt)),
                      node * 128 + act * 8 + level(ynz), node * 64 + min(nt, nl)},
                     nz & (1 << i));
      }
      nz = nzs[x] = node - 64;
      Stats cb, yl;
      auto across = [&](int chan, int v) {
        auto& top = priors[x][chan];
        auto l = x ? priors[x - 1][chan] : Stats{};
        return Stats{top.xy + l.xy, top.x2 + l.x2}.estimate(v);
      };
      int recent = 0, mask = 0;
      int last = 0, prev = 0, energy = 0, corr = 0, ycorr = 0;
      for (int i = 1; nz && i < 64; ++i) {
        int k = order[i], v = enc ? input[k] : 0;
        int u = k % 8, t = k / 8, band = logFloor(i), axis = (!u || !t);
        int l = left[k], a = top[k], r = other[k], g = light[k];
        int e = r ? cb.estimate(r) : 0, f = g ? yl.estimate(g) : 0;
        int ar = r ? across(0, r) : 0, ag = g ? across(1, g) : 0;
        // Project an adjacent edge onto this frequency, subtracting
        // contributions from coefficients already decoded in zigzag order.
        auto boundary = [&](const Coeff& nb, int start, int step, int end) {
          static constexpr int weights[] = {8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260};
          int64_t sum = 0;
          for (int j = 0; j < 8; ++j) {
            int ix = start + step * j;
            sum += int64_t((j & 1 ? -nb[ix] : nb[ix]) - (j < end ? b[ix] : 0)) * weights[j] * p.q[ix];
          }
          return int(clamp<int64_t>(sum / (weights[end] * p.q[k]), -32767, 32767));
        };
        if (!ref) {
          r = e = x && t ? boundary(left, 8 * t, 1, u) : 0;
          g = f = y && u ? boundary(top, u, 8, t) : 0;
          ar = r + g;
          ag = r - g;
        } else if (!lum) {
          g = f = (x && t ? boundary(left, 8 * t, 1, u) : 0) + (y && u ? boundary(top, u, 8, t) : 0);
          ag = g;
        }
        int h = u ? b[k - 1] : 0, d = t ? b[k - 8] : 0;
        int adj = abs(a) + abs(l), local = abs(h) + abs(d);
        int bin = nz <= 4 ? nz - 1 : 4 + (nz - 5) * 12 / (60 - i);
        int dens = nz * 8 / (65 - i);
        int freq = 2 * band + axis;
        int z = freq * 16 + bin;
        int head = level(recent >> 3), all = level(energy / i);
        int ctx = k * 64 + min(63, nz);
        int before = u > 1 ? b[k - 2] : 0, up = t > 1 ? b[k - 16] : 0;
        // Code presence, magnitude prefix, leading mantissa bits, then sign.
        bool nonzero = nz == 64 - i ||
                       code.bit(1, freq,
                                {z * 12 + min(2, adj) * 4 + min(3, local), z * 16 + level(e) * 2 + (f != 0),
                                 k * 16 + bin, z * 8 + level(r), z * 8 + level(g),
                                 bin * 256 + band * 32 + min(3, abs(h)) * 8 + min(3, abs(d)) * 2 + (last == i - 1),
                                 z * 16 + min(15, i - last), bin * 256 + min(15, act) * 16 + min(15, nzs[x] / 4),
                                 ctx, bin * 256 + freq * 16 + min(15, mask & 15),
                                 bin * 256 + level(r) * 32 + level(g) * 4 + min(3, adj),
                                 bin * 256 + min(15, magnitude(energy / i)) * 16 + head,
                                 z * 16 + min(15, level(before) + level(up)), z * 8 + head,
                                 bin * 256 + min(15, abs(l)) * 16 + min(15, abs(a)),
                                 bin * 256 + min(15, abs(h)) * 16 + min(15, abs(d))},
                                v);
        mask = ((mask & 127) << 1) + nonzero;
        if (!nonzero) {
          recent -= recent >> 3;
          continue;
        }
        int mag = abs(v), scale = level(local + adj), n = 0;
        for (; n < 15; ++n) {
          int base = min(n, 7) * 1024;
          if (!code.bit(2, band * 8 + min(7, n),
                        {base + band * 64 + scale * 8 + dens, base + k * 8 + dens,
                         base + freq * 64 + level(r) * 8 + dens, base + freq * 64 + level(g) * 8 + dens,
                         base + level(adj) * 64 + level(local) * 8 + dens,
                         base + band * 64 + level(prev) * 8 + level(energy / i),
                         base + freq * 64 + level(e) * 8 + level(f), base + band * 64 + level(ar) * 8 + level(ag),
                         base + k, base + freq * 64 + head * 8 + dens, base + band * 64 + all * 8 + dens,
                         base + level(r) * 64 + level(g) * 8 + dens, base + band * 64 + level(prev) * 8 + dens,
                         base + freq * 64 + level(before) * 8 + level(up),
                         base + band * 64 + level(adj) * 8 + dens, base + freq * 64 + level(local) * 8 + head},
                        mag >= (2 << n)))
            break;
        }
        int val = 1;
        for (int bit = n - 1; bit >= 0; --bit) {
          int base = (min(n, 7) * 2 + min(1, n - 1 - bit)) * 512;
          int bitval = mag & (1 << bit);
          if (bit + 2 >= n)
            val = val * 2 +
                  code.bit(
                      5, min(7, n) * 12 + band * 2 + (bit + 1 == n),
                      {base + band * 64 + scale * 8 + dens, base + k, base + band * 64 + level(r) * 8 + level(g),
                       base + band * 64 + level(e) * 8 + level(f),
                       base + band * 64 + level(adj) * 8 + level(local), base + band * 64 + head * 8 + all,
                       base + band * 8 + level(prev), base + dens, base + band * 64 + level(ar) * 8 + level(ag),
                       base + level(r) * 8 + level(e), base + level(g) * 8 + level(f),
                       base + band * 64 + level(a) * 8 + level(l), base + band * 64 + level(h) * 8 + level(d),
                       base + level(up) * 8 + level(before), base + val, base + freq * 16 + scale * 2 + (val & 1)},
                      bitval);
          else {
            code.rc.prob[0] = 32768;
            val = val * 2 + code.rc.bit(0, bitval);
          }
        }
        int prior = (k < 8 ? a : 0) + (u == 0 ? l : 0);
        int sign = code.bit(
            3, freq,
            {k * 3 + sg(prior), k * 9 + sg(a) * 3 + sg(l),
             freq * 81 + sg(r) * 27 + sg(corr) * 9 + sg(g) * 3 + sg(ycorr),
             freq * 81 + sg(e) * 27 + sg(f) * 9 + sg(ar) * 3 + sg(ag),
             freq * 27 + sg(ar) * 9 + sg(ag) * 3 + sg(e + f), freq * 64 + sg(e) * 16 + level(e) * 2 + (val > 1),
             freq * 64 + sg(f) * 16 + level(f) * 2 + (val > 1), k * 9 + sg(r) * 3 + sg(g),
             freq * 81 + sg(l) * 27 + sg(a) * 9 + sg(h) * 3 + sg(d), k * 9 + sg(h) * 3 + sg(d),
             freq * 81 + sg(h) * 27 + sg(d) * 9 + sg(before) * 3 + sg(up),
             freq * 81 + sg(r) * 27 + sg(ar) * 9 + sg(g) * 3 + sg(ag),
             freq * 27 + sg(e) * 9 + sg(f) * 3 + sg(prior), freq * 81 + sg(h) * 27 + sg(d) * 9 + sg(r) * 3 + sg(g),
             freq * 27 + sg(r) * 9 + sg(corr) * 3 + min(2, level(r)), k * 9 + sg(e) * 3 + sg(f)},
            v < 0);
        ck(val <= 32767 + sign);
        b[k] = int16_t(sign ? -val : val);
        corr += clamp(r * int(b[k]), -64, 64);
        ycorr += clamp(g * int(b[k]), -64, 64);
        if (ref) cb.add(r, b[k]);
        if (lum) yl.add(g, b[k]);
        recent += val - (recent >> 3);
        last = i;
        --nz;
        prev = val;
        energy += val;
      }
      // DC follows AC so both block edges are available.
      auto edge = [&](const Coeff& nb, int step) {
        static constexpr int weight[] = {8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260};
        int64_t sum = 0;
        for (int i = 1; i < 8; ++i) {
          int k = i * step;
          sum += int64_t((i & 1 ? -nb[k] : nb[k]) - b[k]) * p.q[k] * weight[i];
        }
        return nb[0] + int(clamp<int64_t>(sum / (8192 * p.q[0]), -65536, 65536));
      };
      int l = x ? edge(left, 1) : 0, t = y ? edge(top, 8) : 0;
      int pred = clamp(!x ? t : !y ? l : (l + t) / 2, -32768, 32767);
      int err = enc ? zigzag(input[0] - pred) : 0;
      int dev = level(l - t), dl = x ? delta[x - 1] : 0, dt = delta[x], dif = level(abs(dl) + abs(dt));
      int ac = level(energy), den = level(nzs[x]), ax = level(abs(b[1]) + abs(b[8]));
      int tot = level(abs(l - t) + nzs[x] / 2), range = level(abs(pred - left[0]) + abs(pred - top[0]));
      int bits = 0;
      for (; bits < 17; ++bits) {
        int base = bits * 256;
        if (!code.bit(
                4, bits,
                {base + dev * 8 + den, base + act * 8 + ax, base + dev * 8 + dif, base + tot, base + ax * 8 + dif,
                 base + ac * 8 + dev, base + range * 8 + ax, base + level(dl) * 8 + level(dt),
                 base + min(63, nzs[x]), base + min(63, abs(l - t)), base + min(63, abs(pred - left[0])),
                 base + min(63, abs(pred - top[0])), base + den * 8 + dif, base + ac * 8 + ax,
                 base + level(b[1]) * 8 + level(b[8]), base + dev * 8 + range},
                err >= (2 << bits) - 1))
          break;
      }
      int raw = 1;
      for (int k = bits - 1; k >= 0; --k) {
        int base = bits * 256 + (bits - 1 - k) * 64;
        int vv = (err + 1) & (1 << k);
        if (k == 0 || k + 2 >= bits) {
          raw = raw * 2 +
                code.bit(4, k == 0 ? 32 + bits : 64 + 2 * bits + bits - 1 - k,
                         {base + sg(dl) * 3 + sg(dt), base + sg(l - t) * 9 + sg(b[1]) * 3 + sg(b[8]),
                          base + sg(pred - left[0]) * 3 + sg(pred - top[0]), base + tot,
                          base + sg(l - t) * 9 + sg(abs(b[1]) - abs(b[8])) * 3 + sg(abs(left[1]) - abs(top[8])),
                          base + sg(b[1]) * 9 + sg(b[8]) * 3 + sg(l - t), base + sg(left[1]) * 3 + sg(top[8]),
                          base + sg(dl + dt), base + sg(left[1] + top[8] + b[1] + b[8]), base + (pred & 7),
                          base + sg(b[2]) * 3 + sg(b[16]), base + sg(l - t) * 9 + sg(dt) * 3 + sg(dl),
                          base + den * 8 + dif, base + dev * 8 + ax, base + sg(b[1] + b[8]), base + range},
                         vv);
        } else {
          code.rc.prob[0] = 32768;
          raw = raw * 2 + code.rc.bit(0, vv);
        }
      }
      int dc = pred + (delta[x] = unzigzag(raw - 1));
      ck(dc >= -32768 && dc <= 32767);
      b[0] = int16_t(dc);
      priors[x] = {cb, yl};
      top = b;
      if (decoded) decoded[id] = b;
      predict(b, p.q, &p.pixels[8 * ((job.rect.y + y) * p.pitch + x)], p.pitch);
    }
  }
  code.rc.finish();
}
}  // namespace mix
