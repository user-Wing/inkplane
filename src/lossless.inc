// ILL1: reversible RGB 4:4:4 prediction and static context-conditioned rANS.
namespace lossless {

constexpr int alphabet = 120;
constexpr int scaleBits = 12;
constexpr int scale = 1 << scaleBits;
constexpr uint32_t ansFloor = 1u << 23;
constexpr int contexts = 3 * 24 * 4 * 4;
constexpr int tileSize = 128;
constexpr size_t headerSize = 18;
enum Method { RGB, Global, Rct, TilePredict, Cfl, Linear, Context, Directional, Phase, Lifting, Lattice };
constexpr array<const char*, 11> modes = {
    "rgb", "global", "rct", "tile", "cfl", "linear", "context", "directional", "phase", "lifting", "lattice"};
constexpr int taps = 7;
constexpr int weightScale = 128;
constexpr int directions = 4;
constexpr bool phaseModels(int mode) { return mode == Phase || mode == Lattice; }

struct AnsWriter {
  uint32_t state = ansFloor;
  V bytes;

  void put(unsigned start, unsigned freq, int bits) {
    const uint32_t limit = ((ansFloor >> bits) << 8) * freq;
    while (state >= limit) {
      bytes.push_back(uint8_t(state));
      state >>= 8;
    }
    state = ((state / freq) << bits) + state % freq + start;
  }
};

struct AnsReader {
  const V& bytes;
  size_t start, pos;
  uint32_t state;

  AnsReader(const V& input, size_t offset) : AnsReader(input, offset, input.size()) {}
  AnsReader(const V& input, size_t offset, size_t end)
      : bytes(input), start(offset), pos(end - 4),
        state(getLE(input, pos, 4)) {
    ck(pos >= start && state >= ansFloor && state < (ansFloor << 8));
  }
  unsigned get(int bits) const { return state & ((1u << bits) - 1); }
  void advance(unsigned startValue, unsigned freq, int bits) {
    state = freq * (state >> bits) + get(bits) - startValue;
    renormalize();
  }
  void renormalize() {
    while (state < ansFloor) {
      ck(pos > start);
      state = (state << 8) | bytes[--pos];
    }
  }
};

using Counts = array<uint32_t, alphabet>;
struct Model {
  array<uint16_t, alphabet + 1> cdf{};
  array<uint8_t, scale> symbol;

  void set(const Counts& counts, bool decode) {
    for (int i = 0; i < alphabet; ++i) {
      ck(counts[i] <= unsigned(scale - cdf[i]));
      cdf[i + 1] = uint16_t(cdf[i] + counts[i]);
      if (decode) fill(symbol.begin() + cdf[i], symbol.begin() + cdf[i + 1], uint8_t(i));
    }
    ck(cdf.back() == 0 || cdf.back() == scale);
  }
};

Counts normalize(const Counts& counts) {
  uint32_t total = 0;
  int used = 0, largest = 0;
  for (int i = 0; i < alphabet; ++i) {
    total += counts[i];
    used += counts[i] != 0;
    if (counts[i] > counts[largest]) largest = i;
  }
  Counts out{};
  if (total) {
    unsigned remaining = scale;
    for (int i = 0; i < alphabet; ++i) {
      if (!counts[i]) continue;
      out[i] = 1 + unsigned(uint64_t(counts[i]) * (scale - used) / total);
      remaining -= out[i];
    }
    out[largest] += remaining;
  }
  return out;
}

int logFloor(unsigned value) {
#ifdef _MSC_VER
  unsigned long bit;
  _BitScanReverse(&bit, value);
  return int(bit);
#else
  return 31 - __builtin_clz(value);
#endif
}

int tailBits(int symbol) { return symbol < 16 ? 0 : 1 + (symbol - 16) / 8; }

int token(unsigned value, bool signedTail) {
  if (value < 16) return int(value);
  const int log = logFloor(value);
  if (signedTail)
    return 16 + 8 * (log - 4) + int(((value >> (log - 3)) & 6) | (value & 1));
  return 16 + 8 * (log - 4) + int((value >> (log - 3)) & 7);
}

unsigned unpack(int symbol, unsigned tail, int n, bool signedTail) {
  if (!n) return unsigned(symbol);
  const unsigned prefix = 8 + ((symbol - 16) & 7);
  if (signedTail) return ((prefix & ~1u) << n) | (tail << 1) | (prefix & 1);
  return (prefix << n) | tail;
}

int zigzag(int error) { return error < 0 ? -2 * error - 1 : 2 * error; }
int unzigzag(unsigned value) { return int(value >> 1) ^ -int(value & 1); }

int magnitude(int value) {
  const int log = logFloor(unsigned(value) + 1);
  return min(23, 2 * log + int((((unsigned(value) + 1) << 1) >> log) & 1));
}

void checkBlockFrame(int w, int h, int bits) {
  ck(w > 0 && h > 0 && w <= 65535 && h <= 65535 && I(w) * h <= 50000000);
  ck(bits == 8 || bits == 10 || bits == 16);
}

void checkFrame(int w, int h, int bits, int mode) {
  checkBlockFrame(w, h, bits);
  ck(bits != 8 && mode >= 0 && mode < int(modes.size()));
}

#ifndef IPL_ILB_ONLY
struct Tile {
  int pred[3][directions]{};
  int green[2]{};
  int red = 0;
  array<int, taps> weight[3][directions]{};
};

struct Frame {
  int w, h, bits, mode;
  int maxValue, columns;
  vector<Tile> tiles;
  array<vector<int>, 3> planes;

  Frame(int width, int height, int depth, int method)
      : w(width), h(height), bits(depth), mode(method),
        maxValue((1 << depth) - 1), columns((width + tileSize - 1) / tileSize) {
    tiles.resize(size_t(columns) * ((h + tileSize - 1) / tileSize));
    for (auto& plane : planes) plane.resize(size_t(w) * h);
  }

  void read(const V& raw) {
    for (size_t i = 0; i < planes[0].size(); ++i) {
      const int r = int(getLE(raw, 6 * i, 2));
      const int g = int(getLE(raw, 6 * i + 2, 2));
      const int b = int(getLE(raw, 6 * i + 4, 2));
      ck(max({r, g, b}) <= maxValue);
      planes[0][i] = g;
      planes[1][i] = r - (mode ? g : 0);
      planes[2][i] = b - (mode ? g : 0);
    }
  }

  V write() const {
    V raw;
    raw.reserve(6 * planes[0].size());
    for (size_t i = 0; i < planes[0].size(); ++i) {
      const int g = planes[0][i], base = mode ? g : 0;
      putLE(raw, planes[1][i] + base, 2);
      putLE(raw, g, 2);
      putLE(raw, planes[2][i] + base, 2);
    }
    return raw;
  }

  template<int FixedMode = -1>
  array<int, taps> features(int c, int x, int y, size_t i, int g) const {
    const int mode = FixedMode < 0 ? this->mode : FixedMode;
    const auto& p = planes[c];
    const int step = mode == Lattice ? 2 : 1, row = step * w;
    const int l = p[i - step], n = p[i - row], nw = p[i - row - step];
    const int ne = x + step < w ? p[i - row + step] : n;
    return {l - g, n - g, nw - g, ne - g, (x >= 2 * step ? p[i - 2 * step] : l) - g,
            (y >= 2 * step ? p[i - 2 * row] : n) - g, l + n - nw - g};
  }

  int band(int x, int y) const { return (x >= (w + 1) / 2) + 2 * (y >= (h + 1) / 2); }

  array<int, taps + 1> bridge(int c, int x, int y, int group) const {
    const auto& p = planes[c];
    const auto at = [&](int dx, int dy, int fallback) {
      const int xx = x + dx, yy = y + dy;
      return xx >= 0 && xx < w && yy >= 0 && yy < h ? p[size_t(yy) * w + xx] : fallback;
    };
    if (group == 3) {
      const int l = at(-1, 0, 0), n = at(0, -1, 0);
      const int r = at(1, 0, l), s = at(0, 1, n);
      const int mid = rnd(l + r + n + s, 4);
      return {mid, l - mid, r - mid, n - mid, s - mid,
              at(-1, -1, mid) - mid, at(-2, 0, mid) - mid, at(0, -2, mid) - mid};
    }
    const auto across = [&](int along, int across, int fallback) {
      return group == 1 ? at(along, across, fallback) : at(across, along, fallback);
    };
    const int first = across(-1, 0, 0), last = across(1, 0, first);
    const int mid = rnd(first + last, 2);
    return {mid, first - mid, last - mid, across(-1, -2, first) - mid, across(1, -2, last) - mid,
            across(-3, 0, first) - mid, across(3, 0, last) - mid, at(-2, 0, mid) - mid};
  }

  template<int FixedMode = -1>
  int predict(int c, int x, int y, size_t i, int choice, const Tile& t, int group = 0) const {
    const int mode = FixedMode < 0 ? this->mode : FixedMode;
    const auto& weight = t.weight[c][phaseModels(mode) ? group : 0];
    if (mode == Lattice && group) {
      const auto values = bridge(c, x, y, group);
      if (choice != 6) return values[0];
      int sum = 0;
      for (int j = 0; j < taps; ++j) sum += values[j + 1] * weight[j];
      return values[0] + rnd(sum, weightScale);
    }
    const auto& p = planes[c];
    const int step = mode == Lattice ? 2 : 1, row = step * w;
    if (x < step) return y >= step ? p[i - row] : 0;
    if (y < step) return p[i - step];
    const int l = p[i - step], n = p[i - row], nw = p[i - row - step];
    const int grad = clamp(l + n - nw, min(l, n), max(l, n));
    switch (choice) {
      case 1: return l;
      case 2: return n;
      case 3: return l + n - nw;
      case 4: {
        const int ne = x + step < w ? p[i - row + step] : n;
        return rnd(3 * grad + 2 * l + n + ne + nw, 8);
      }
      case 5: {
        const int ww = x >= 2 * step ? p[i - 2 * step] : l, nn = y >= 2 * step ? p[i - 2 * row] : n;
        const int dx = abs(l - ww) + abs(n - nw), dy = abs(l - nw) + abs(n - nn);
        if (dx > 3 * dy) return n;
        if (dy > 3 * dx) return l;
        return grad;
      }
      case 6: {
        const auto terms = features<FixedMode>(c, x, y, i, grad);
        int sum = 0;
        for (int j = 0; j < taps; ++j) sum += terms[j] * weight[j];
        return grad + rnd(sum, weightScale);
      }
      case 7:
        return band(x, y) ? (c ? 0 : (maxValue + 1) / 2) : grad;
      default: return grad;
    }
  }

  template<int FixedMode = -1>
  int clip(int c, size_t i, int value) const {
    const int mode = FixedMode < 0 ? this->mode : FixedMode;
    const int base = mode && c ? planes[0][i] : 0;
    return clamp(value, -base, maxValue - base);
  }

  template<int FixedMode = -1>
  int direction(int c, int x, int y, size_t i) const {
    const int mode = FixedMode < 0 ? this->mode : FixedMode;
    if (phaseModels(mode)) return (x & 1) + 2 * (y & 1);
    if (mode != Directional || x < 2 || y < 2) return 0;
    const auto& p = planes[c];
    const int l = p[i - 1], n = p[i - w], nw = p[i - w - 1];
    const int dx = abs(p[i - 2] - l) + abs(n - nw);
    const int dy = abs(p[i - 2 * w] - n) + abs(l - nw);
    if (dx + dy <= (8 << (bits - 10))) return 0;
    if (dx >= 2 * dy) return 1;
    if (dy >= 2 * dx) return 2;
    return 3;
  }

  void fitLinear(int c, int x0, int y0, int xe, int ye, Tile& t, int group) const {
    // Fit the correction to the gradient predictor with a fixed robust weighting.
    double gram[taps][taps + 1]{};
    const int unit = 1 << (bits - 10);
    const int step = phaseModels(mode) ? 4 : 2;
    const int bx = x0 + (group & 1), by = y0 + (group >> 1);
    const int sx = bx ? bx : phaseModels(mode) ? step : 1;
    const int sy = by ? by : phaseModels(mode) ? step : 1;
    for (int y = sy; y < ye; y += step) for (int x = sx; x < xe; x += step) {
      const size_t i = size_t(y) * w + x;
      int g;
      array<int, taps> terms;
      if (mode == Lattice && group) {
        const auto values = bridge(c, x, y, group);
        g = values[0];
        copy_n(values.begin() + 1, taps, terms.begin());
      } else {
        g = predict(c, x, y, i, 0, t);
        terms = features(c, x, y, i, g);
      }
      const int e = planes[c][i] - g;
      const double wgt = 1.0 / (4 * unit + abs(e) + abs(terms[6]));
      for (int j = 0; j < taps; ++j) {
        const double f = terms[j] * wgt;
        for (int k = 0; k < taps; ++k) gram[j][k] += f * terms[k];
        gram[j][taps] += f * e;
      }
    }
    for (int j = 0; j < taps; ++j) gram[j][j] += 4 * unit;
    for (int j = 0; j < taps; ++j) {
      const double diag = gram[j][j];
      for (int k = j; k <= taps; ++k) gram[j][k] /= diag;
      for (int m = 0; m < taps; ++m) if (m != j) {
        const double ratio = gram[m][j];
        for (int k = j; k <= taps; ++k) gram[m][k] -= ratio * gram[j][k];
      }
    }
    for (int j = 0; j < taps; ++j)
      t.weight[c][group][j] = int(lround(clamp(weightScale * gram[j][taps], -127.0, 127.0)));
  }

  void fitTiles() {
    for (int y0 = 0; y0 < h; y0 += tileSize) {
      for (int x0 = 0; x0 < w; x0 += tileSize) {
        auto& t = tiles[size_t(y0 / tileSize) * columns + x0 / tileSize];
        const int ye = min(y0 + tileSize, h), xe = min(x0 + tileSize, w);
        const auto step = [&](int p) { return phaseModels(mode) ? (p & 1 ? 3 : 1) : 2; };
        for (int c = 0; c < 3; ++c) {
          const int choices = mode == Lifting ? 8 : mode >= Linear ? 7 : 6;
          if (mode >= Linear)
            for (int d = 0; d < (phaseModels(mode) ? directions : 1); ++d) fitLinear(c, x0, y0, xe, ye, t, d);
          double cost[directions][8]{};
          for (int y = y0; y < ye; y += step(y)) for (int x = x0; x < xe; x += step(x)) {
            const size_t i = size_t(y) * w + x;
            const int group = direction(c, x, y, i);
            auto& costs = cost[group];
            for (int k = 0; k < choices; ++k) {
              const int e = planes[c][i] - clip(c, i, predict(c, x, y, i, k, t, group));
              costs[k] += log(1.0 + abs(e) / double(1 << (bits - 10)));
            }
          }
          for (int d = 0; d < directions; ++d)
            t.pred[c][d] = int(min_element(cost[d], cost[d] + choices) - cost[d]);
        }
        if (mode < Cfl) continue;
        // Fit local CfL slopes robustly so rare contour outliers have limited leverage.
        double gg = 0, rr = 0, gr = 0, gb = 0, rb = 0;
        for (int y = y0; y < ye; y += step(y)) for (int x = x0; x < xe; x += step(x)) {
          const size_t i = size_t(y) * w + x;
          int e[3];
          for (int c = 0; c < 3; ++c) {
            const int group = direction(c, x, y, i);
            e[c] = planes[c][i] - clip(c, i, predict(c, x, y, i, t.pred[c][group], t, group));
          }
          const double weight = 1.0 / ((8 << (bits - 10)) + abs(e[0]) + abs(e[1]) + abs(e[2]));
          gg += e[0] * double(e[0]) * weight;
          rr += e[1] * double(e[1]) * weight;
          gr += e[0] * double(e[1]) * weight;
          gb += e[0] * double(e[2]) * weight;
          rb += e[1] * double(e[2]) * weight;
        }
        const double determinant = gg * rr - gr * gr;
        auto slope = [](double a, double b) {
          return b > 0 ? int(lround(clamp(32 * a / b, -48.0, 48.0))) : 0;
        };
        t.green[0] = slope(gr, gg);
        t.green[1] = determinant > 0 ? slope(gb * rr - rb * gr, determinant) : slope(gb, gg);
        t.red = determinant > 0 ? slope(rb * gg - gb * gr, determinant) : slope(rb, rr);
      }
    }
  }
};



template<bool encode, int FixedMode = -1, class Code>
void walk(Frame& f, Code code) {
  const int mode = FixedMode < 0 ? f.mode : FixedMode;
  // These rows hold signed errors in the original direction, before symbol folding.
  array<vector<int>, 3> parityRows;
  array<vector<int>, 3> averages;
  for (auto& p : parityRows) p.resize(2 * size_t(f.w) + 4);
  const bool smoothContext = mode >= Context;
  if (smoothContext) for (auto& a : averages) a.resize(f.w);
  const int step = mode == Lattice ? 2 : 1;
  for (int pass = 0; pass < step * step; ++pass) {
    for (auto& p : parityRows) fill(p.begin(), p.end(), 0);
    for (auto& a : averages) fill(a.begin(), a.end(), 0);
    for (int y = pass / step; y < f.h; y += step) {
      const int stride = f.w + 2;
      const int row = (y / step) & 1;
      const int here = row * stride + 1, above = (row ^ 1) * stride + 1;
      int leftAverage[3]{};
      for (int x = pass % step; x < f.w; x += step) {
        const size_t i = size_t(y) * f.w + x;
        const int col = x / step;
        const auto& t = f.tiles[size_t(y / tileSize) * f.columns + x / tileSize];
        int baseError[3]{};
        for (int c = 0; c < 3; ++c) {
          auto& e = parityRows[c];
          const int l = e[here + col - 1], n = e[above + col], nw = e[above + col - 1], ne = e[above + col + 1];
          const int direction = f.direction<FixedMode>(c, x, y, i);
          const int base = f.clip<FixedMode>(c, i, f.predict<FixedMode>(c, x, y, i, t.pred[c][direction], t, direction));
          const int adjustment = c ? rnd(t.green[c - 1] * baseError[0] + (c == 2 ? t.red * baseError[1] : 0), 32) : 0;
          const int pred = f.clip<FixedMode>(c, i, base + adjustment);
          int context = c * 24 * 4 * 4, sign = 1;
          const int average = smoothContext ? (leftAverage[c] + averages[c][col] + 1) / 2 : 0;
          if (mode >= Rct) {
            const int history = (2 * abs(l) + 2 * abs(n) + abs(nw) + abs(ne) + 3) / 6;
            const int size = magnitude(smoothContext ? (history + average + 1) / 2 : history);
            const int cross = c ? clamp((magnitude(abs(baseError[0])) - size + 4) / 3, 0, 3) : 0;
            const int shape = ((l < 0) != (n < 0)) * 2 + (abs(l) > abs(n));
            context += (size * 4 + cross) * 4 + shape;
            if (smoothContext) {
              const int group = phaseModels(mode) ? direction : mode == Lifting ? f.band(x, y)
                  : clamp((magnitude(history) - magnitude(average) + 5) / 3, 0, 3);
              context = 4 * context + group;
            }
            sign = 2 * l + 2 * n + nw + ne < 0 ? -1 : 1;
          }
          int error;
          if constexpr (encode) {
            error = f.planes[c][i] - pred;
            code(context, zigzag(sign * error));
          } else {
            error = sign * unzigzag(code(context, 0));
            const int sample = pred + error;
            ck(sample == f.clip<FixedMode>(c, i, sample));
            f.planes[c][i] = sample;
          }
          e[here + col] = error;
          if (smoothContext) leftAverage[c] = averages[c][col] = (3 * average + abs(error) + 2) / 4;
          baseError[c] = pred + error - base;
        }
      }
    }
  }
}



// The existing 5/3 lifting steps with signed, centered detail representatives.
// Wrapping after each lift keeps every coefficient at the original bit depth.
void liftLine(int* x, int n, int* t, int half, bool inverse) {
  if (n < 2) return;
  const int low = (n + 1) / 2, high = n / 2, mask = 2 * half - 1;
  const auto update = [&](const int* values, int i) {
    return liftFloor(values[low + max(0, i - 1)] + values[low + min(i, high - 1)] - 2 * half + 2, 2);
  };
  if (inverse) {
    for (int i = 0; i < low; ++i) t[2 * i] = (x[i] - update(x, i)) & mask;
    for (int i = 0; i < high; ++i)
      t[2 * i + 1] = (x[low + i] - half + (t[2 * i] + t[2 * min(i + 1, low - 1)]) / 2) & mask;
  } else {
    for (int i = 0; i < high; ++i)
      t[low + i] = (x[2 * i + 1] - (x[2 * i] + x[2 * min(i + 1, low - 1)]) / 2 + half) & mask;
    for (int i = 0; i < low; ++i) t[i] = (x[2 * i] + update(t, i)) & mask;
  }
  copy_n(t, n, x);
}

V liftRgb(const V& raw, int w, int h, int bits, bool inverse) {
  V packed(raw.size());
  vector<int> plane(size_t(w) * h), column(h), scratch(max(w, h));
  const int half = 1 << (bits - 1);
  for (int c = 0; c < 3; ++c) {
    for (size_t i = 0; i < plane.size(); ++i) {
      plane[i] = int(getLE(raw, 6 * i + 2 * c, 2));
      ck(plane[i] < 2 * half);
    }
    auto rows = [&] {
      for (int y = 0; y < h; ++y) liftLine(plane.data() + size_t(y) * w, w, scratch.data(), half, inverse);
    };
    auto columns = [&] {
      for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) column[y] = plane[size_t(y) * w + x];
        liftLine(column.data(), h, scratch.data(), half, inverse);
        for (int y = 0; y < h; ++y) plane[size_t(y) * w + x] = column[y];
      }
    };
    if (inverse) { columns(); rows(); }
    else { rows(); columns(); }
    for (size_t i = 0; i < plane.size(); ++i) {
      packed[6 * i + 2 * c] = uint8_t(plane[i]);
      packed[6 * i + 2 * c + 1] = uint8_t(plane[i] >> 8);
    }
  }
  return packed;
}

V encode(const V& raw, int w, int h, int bits, int mode) {
  checkFrame(w, h, bits, mode);
  ck(raw.size() == size_t(w) * h * 6);
  Frame f(w, h, bits, mode);
  if (mode == Lifting) f.read(liftRgb(raw, w, h, bits, false));
  else f.read(raw);
  if (mode >= TilePredict) f.fitTiles();
  const bool codedSign = mode >= Context;
  const int modelCount = codedSign ? contexts * 4 : contexts;
  const int numDirections = mode == Directional || phaseModels(mode) ? directions : 1;
  const int numWeights = phaseModels(mode) ? directions : 1;
  vector<Counts> counts(modelCount);
  vector<uint32_t> symbols;
  symbols.reserve(size_t(w) * h * 3);
  walk<true>(f, [&](int ctx, unsigned value) {
    ++counts[ctx][token(value, codedSign)];
    symbols.push_back((unsigned(ctx) << 17) | value);
  });

  V tables;
  if (mode >= TilePredict) for (const auto& t : f.tiles) {
    for (const auto& choices : t.pred) for (int d = 0; d < numDirections; ++d)
      tables.push_back(uint8_t(choices[d]));
    if (mode >= Cfl) {
      for (const auto g : t.green) tables.push_back(uint8_t(g + 48));
      tables.push_back(uint8_t(t.red + 48));
    }
    if (mode >= Linear) for (int c = 0; c < 3; ++c) {
      for (int d = 0; d < numWeights; ++d) {
        const auto* first = t.pred[c] + (phaseModels(mode) ? d : 0);
        const auto* last = first + numDirections / numWeights;
        const bool linear = find(first, last, 6) != last;
        for (int a : t.weight[c][d]) tables.push_back(uint8_t(linear ? a + 127 : 127));
      }
    }
  }
  vector<Model> models(modelCount);
  for (int ctx = 0; ctx < modelCount; ++ctx) {
    auto freq = normalize(counts[ctx]);
    models[ctx].set(freq, false);
    for (auto n : freq) putLE(tables, n, 2);
  }
  uLongf tableSize = compressBound(uLong(tables.size()));
  V compressed(tableSize);
  ck(compress2(compressed.data(), &tableSize, tables.data(), uLong(tables.size()), 9) == Z_OK);
  V out{'I', 'L', 'L', '1'};
  putLE(out, w, 2);
  putLE(out, h, 2);
  out.push_back(uint8_t(bits));
  out.push_back(uint8_t(mode));
  putLE(out, uint32_t(tableSize), 4);
  putLE(out, crc32(raw), 4);
  out.insert(out.end(), compressed.begin(), compressed.begin() + tableSize);
  AnsWriter ans;
  for (auto it = symbols.rbegin(); it != symbols.rend(); ++it) {
    const unsigned value = *it & ((1 << 17) - 1);
    const int s = token(value, codedSign), n = tailBits(s);
    if (n) ans.put((codedSign ? value >> 1 : value) & ((1u << n) - 1), 1, n);
    const auto& cdf = models[*it >> 17].cdf;
    ans.put(cdf[s], cdf[s + 1] - cdf[s], scaleBits);
  }
  append(out, ans.bytes);
  putLE(out, ans.state, 4);
  return out;
}

V encodeBest(const V& raw, int w, int h, int bits) {
  auto context = async(launch::async, [&] { return encode(raw, w, h, bits, Context); });
  auto lattice = async(launch::async, [&] { return encode(raw, w, h, bits, Lattice); });
  auto best = encode(raw, w, h, bits, Phase);
  for (auto* job : {&context, &lattice}) {
    auto candidate = job->get();
    if (candidate.size() < best.size()) best = move(candidate);
  }
  return best;
}

bool matches(const V& packet) {
  return packet.size() >= 4 && memcmp(packet.data(), "ILL1", 4) == 0;
}

V decode(const V& packet) {
  ck(matches(packet) && packet.size() >= headerSize + 4);
  const int w = int(getLE(packet, 4, 2)), h = int(getLE(packet, 6, 2));
  const int bits = packet[8], mode = packet[9];
  checkFrame(w, h, bits, mode);
  const size_t tableSize = getLE(packet, 10, 4);
  ck(tableSize <= packet.size() - headerSize - 4);
  Frame f(w, h, bits, mode);
  const bool codedSign = mode >= Context;
  const int modelCount = codedSign ? contexts * 4 : contexts;
  const int numDirections = mode == Directional || phaseModels(mode) ? directions : 1;
  const int numWeights = phaseModels(mode) ? directions : 1;
  const int tileBytes = (mode >= TilePredict ? 3 * numDirections : 0) +
      (mode >= Cfl ? 3 : 0) + (mode >= Linear ? 3 * taps * numWeights : 0);
  V tables(size_t(modelCount) * alphabet * 2 + f.tiles.size() * tileBytes);
  uLongf length = uLong(tables.size());
  uLong consumed = uLong(tableSize);
  ck(uncompress2(tables.data(), &length, packet.data() + headerSize, &consumed) == Z_OK &&
     length == tables.size() && consumed == tableSize);
  size_t offset = 0;
  if (mode >= TilePredict) for (auto& t : f.tiles) {
    for (auto& choices : t.pred) for (int d = 0; d < numDirections; ++d) {
      choices[d] = tables[offset++];
      ck(choices[d] < (mode == Lifting ? 8 : mode >= Linear ? 7 : 6));
    }
    if (mode >= Cfl) {
      for (auto& g : t.green) {
        g = int(tables[offset++]) - 48;
        ck(g <= 48);
      }
      t.red = int(tables[offset++]) - 48;
      ck(t.red <= 48);
    }
    if (mode >= Linear) for (auto& weight : t.weight)
      for (int d = 0; d < numWeights; ++d) for (auto& a : weight[d]) {
        a = int(tables[offset++]) - 127;
        ck(a <= 127);
      }
  }
  vector<Model> models(modelCount);
  for (auto& model : models) {
    Counts freq;
    for (auto& n : freq) {
      n = getLE(tables, offset, 2);
      offset += 2;
    }
    model.set(freq, true);
  }
  AnsReader ans(packet, headerSize + tableSize);
  const auto readSymbol = [&](int ctx, unsigned) {
    const auto& model = models[ctx];
    ck(model.cdf.back() == scale);
    const int s = model.symbol[ans.get(scaleBits)];
    ans.advance(model.cdf[s], model.cdf[s + 1] - model.cdf[s], scaleBits);
    const int n = tailBits(s);
    const unsigned tail = ans.get(n);
    if (n) ans.advance(tail, 1, n);
    return unpack(s, tail, n, codedSign);
  };
  if (mode == Phase) walk<false, Phase>(f, readSymbol);
  else if (mode == Global) walk<false, Global>(f, readSymbol);
  else walk<false>(f, readSymbol);
  ck(ans.pos == ans.start && ans.state == ansFloor);
  auto raw = f.write();
  if (mode == Lifting) raw = liftRgb(raw, w, h, bits, true);
  ck(crc32(raw) == getLE(packet, 14, 4));
  return raw;
}

#endif
}  // namespace lossless
