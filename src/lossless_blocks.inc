// ILB1 and ILB2: independently coded rectangles, reversible horizontal/vertical lifting.
namespace lossless {
#include "mmax_model.inc"

uint32_t checksum(const uint8_t* raw, size_t size) {
#ifdef IPL_RUNTIME
  if (!cpu::caps().crc) return cpu::portableCrc(raw,size);
#endif
  uint64_t crc = ~0u;
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t v;
    memcpy(&v, &raw[i], 8);
    crc = _mm_crc32_u64(crc, v);
  }
  for (; i < size; ++i) crc = _mm_crc32_u8(uint32_t(crc), raw[i]);
  return ~uint32_t(crc);
}

uint32_t checksum(const V& raw) { return checksum(raw.data(), raw.size()); }

#include "lossless_context.h"
#include "lossless_palette.inc"
#include "lossless_grid420.inc"
#include "lossless_raster.inc"

#include "lossless_jpeg.inc"
#include "lossless_spatial.inc"

bool blockMagic(const V& packet) {
  if (packet.size() < 4) return false;
  const auto* p = packet.data();
  return !memcmp(p, "ILB1", 4) || !memcmp(p, "ILB2", 4) || !memcmp(p, "ILM1", 4) ||
         !memcmp(p, "ILP1", 4) || !memcmp(p, "ILG1", 4) || !memcmp(p, "ILR1", 4) ||
         !memcmp(p, "ILJ1", 4) || !memcmp(p, "ILJ2", 4) || !memcmp(p, "ILS1", 4) || !memcmp(p, "ILS2", 4) || !memcmp(p, "ILS3", 4);
}

int blockDepth(const V& packet) {
  return packet.at(2) == 'G' ? 16 : packet.at(8);
}

V readFile(const char* path) {
  unique_ptr<FILE, decltype(&fclose)> f(fopen(path, "rb"), fclose);
#ifdef _WIN32
  auto seek = _fseeki64;
  auto tell = _ftelli64;
#else
  auto seek = fseeko;
  auto tell = ftello;
#endif
  ck(f && seek(f.get(), 0, SEEK_END) == 0);
  const auto size = tell(f.get());
  ck(size >= 0 && size <= 1000000000 && seek(f.get(), 0, SEEK_SET) == 0);
  V data(static_cast<size_t>(size));
  ck(fread(data.data(), 1, data.size(), f.get()) == data.size());
  return data;
}

struct Block {
  int w, h, bits, preset;
  bool calibrated = false;
  array<vector<int>, 12> plane;

  Block(Rect r, int depth, int p) : bits(depth), preset(p == 4 ? 1 : p) {
    w = p == 3 ? r.w : (r.w + 1) / 2;
    h = p == 3 ? r.h : (r.h + 1) / 2;
    if (p != 3)
      for (auto& ch : plane) ch.resize(w * h);
  }

  // Represent each detail in the signed half-open range of the input depth.
  int wrap(int x) const {
    const int half = 1 << (bits - 1);
    return ((x + half) & (2 * half - 1)) - half;
  }

  template <bool inverse>
  void pixels(uint16_t* data, int stride, Rect r) {
    const int mask = (1 << bits) - 1;
    constexpr int step = 2;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int i = y * w + x;
        auto* top = data + 3 * ((r.y + step * y) * stride + r.x + step * x);
        auto* bottom = top + (2 * y + 1 < r.h ? 3 * stride : 0);
        int rgb[4][3];
        for (int c = 0; c < 3; ++c) {
          const int ch = c == 0 ? 1 : c == 1 ? 0 : 2;
          if constexpr (!inverse) {
            int a = top[ch];
            ck(a <= mask);
            {
              const int dx = 2 * x + 1 < r.w ? 3 : 0;
              int b = top[ch + dx], d = bottom[ch], e = bottom[ch + dx];
              ck((b | d | e) <= mask);
              b = wrap(b - a);
              a = (a + (b >> 1)) & mask;
              e = wrap(e - d);
              d = (d + (e >> 1)) & mask;
              d = wrap(d - a);
              a = (a + (d >> 1)) & mask;
              e = wrap(e - b);
              b = wrap(b + (e >> 1));
              rgb[1][c] = b;
              rgb[2][c] = d;
              rgb[3][c] = e;
            }
            rgb[0][c] = a;
            for (int j = 0; j < step * step; ++j) plane[3 * j + c][i] = rgb[j][c] - (c ? rgb[j][0] : 0);
          } else {
            for (int j = 0; j < step * step; ++j) rgb[j][c] = plane[3 * j + c][i] + (c ? plane[3 * j][i] : 0);
            int a = rgb[0][c];
            {
              int b = rgb[1][c], d = rgb[2][c], e = rgb[3][c];
              b = wrap(b - (e >> 1));
              e = wrap(e + b);
              a -= d >> 1;
              d += a;
              a -= b >> 1;
              d -= e >> 1;
              if (2 * x + 1 < r.w) top[ch + 3] = (a + b) & mask;
              if (2 * y + 1 < r.h) {
                bottom[ch] = d & mask;
                if (2 * x + 1 < r.w) bottom[ch + 3] = (d + e) & mask;
              }
            }
            top[ch] = a & mask;
          }
        }
      }
  }

  static constexpr int capacity = 192;
  using Row = array<int, capacity>;
  // Each band sees the whole lower bands and only the causal half of itself.
  // Centre DC taps to preserve flat colours exactly.
  int features(int g, int i, Row& x, int* base) const {
    int n = 0;
    const int radius = preset == 1 ? 2 : 1;
    for (int j = 0; j <= g; ++j) {
      const int r = j && j != g ? 1 : radius;
      for (int c = 0; c < 3; ++c) {
        const int* p = plane[3 * j + c].data() + i;
        const int ref = j ? 0 : p[g ? 0 : -1];
        if (j == g) base[c] = ref;
#ifdef IPL_RUNTIME
        if (bits==16 && preset==1) {
          // Five columns at radius two. The last row of the current band
          // contributes only the two causal samples to the left.
          if (r==2) {
            for (int y=-2;y<=(j==g ? -1 : 2);++y) {
              auto* q=p+y*w-2;
              for (int t=0;t<5;++t) x[n+t]=q[t]-ref;
              n+=5;
            }
            if (j==g) {
              x[n++]=p[-2]-ref;
              x[n++]=p[-1]-ref;
            }
          } else {
            for (int y=-1;y<=1;++y) {
              auto* q=p+y*w;
              x[n++]=q[-1];
              x[n++]=q[0];
              x[n++]=q[1];
            }
          }
        } else
#endif
        {
          // Copy complete rows first; on the current band stop before the centre.
          const auto dc = _mm_set1_epi32(ref);
          for (int y = -r; y < (j == g ? 0 : r + 1); ++y) {
            auto q = p + y * w - r;
            if (r == 2) {
              _mm_storeu_si128((__m128i*)&x[n], _mm_sub_epi32(_mm_loadu_si128((const __m128i*)q), dc));
              x[n + 4] = q[4] - ref;
              n += 5;
            } else {
              x[n++] = q[0] - ref;
              x[n++] = q[1] - ref;
              x[n++] = q[2] - ref;
            }
          }
          if (j == g) {
            if (r == 2) x[n++] = p[-2] - ref;
            x[n++] = p[-1] - ref;
          }
        }
        if (!j) {
          const int l = p[-1], t = p[-w], tl = p[-w - 1];
          x[n++] = clamp(l + t - tl, min(l, t), max(l, t)) - ref;
          if (g) {
            x[n++] = clamp(ref - l, min(0, p[1] - ref), max(0, p[1] - ref));
            x[n++] = clamp(ref - t, min(0, p[w] - ref), max(0, p[w] - ref));
          }
        }
      }
    }
    return n;
  }

  using Filter = array<Row, 3>;
  static I projection(const Row& coef, const Row& x, int n) {
#ifdef IPL_RUNTIME
    if (cpu::caps().width < cpu::avx2) {
      I sum=1024;
      for (int k=0;k<n;++k) sum+=I(coef[k])*x[k];
      return sum;
    }
    return projectionWide(coef,x,n);
  }
  __declspec(noinline) static I projectionWide(const Row& coef, const Row& x, int n) {
#endif
    // Signed 32-bit taps and features both need a full 64-bit product.
    auto even = _mm256_setzero_si256(), odd = even;
    int k = 0;
    for (; k + 8 <= n; k += 8) {
      auto a = _mm256_loadu_si256((const __m256i*)&coef[k]);
      auto b = _mm256_loadu_si256((const __m256i*)&x[k]);
      even = _mm256_add_epi64(even, _mm256_mul_epi32(a, b));
      odd = _mm256_add_epi64(odd, _mm256_mul_epi32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32)));
    }
    auto pairs = _mm256_add_epi64(even, odd);
    auto halves = _mm_add_epi64(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
    I sum = 1024 + _mm_cvtsi128_si64(_mm_add_epi64(halves, _mm_srli_si128(halves, 8)));
    for (; k < n; ++k) sum += I(coef[k]) * x[k];
    return sum;
  }
  static int predict(const Row& coef, const Row& x, int n) {
    return int(projection(coef, x, n) >> 11);
  }

#ifdef IPL_RUNTIME
  // The n shared taps are independent of this pixel. Accumulate signed 32x32
  // products into 64 bits before appending the 0/1/2 causal channel terms.
  template<bool wide>
  __declspec(noinline) static void dot3(const Filter& coef, const Row& x, int n, I* out) {
    if constexpr (wide) {
      __m512i sums[3]{};
      for (int k=0;k<n;k+=16) {
        const auto mask=__mmask16(0xffffu >> max(0,16-(n-k)));
        auto a=_mm512_maskz_loadu_epi32(mask,x.data()+k);
        auto odd=_mm512_srli_epi64(a,32);
        for (int c=0;c<3;++c) {
          auto b=_mm512_maskz_loadu_epi32(mask,coef[c].data()+k);
          sums[c]=_mm512_add_epi64(sums[c],_mm512_mul_epi32(a,b));
          sums[c]=_mm512_add_epi64(sums[c],_mm512_mul_epi32(odd,_mm512_srli_epi64(b,32)));
        }
      }
      for (int c=0;c<3;++c) out[c]=1024+_mm512_reduce_add_epi64(sums[c]);
    } else {
      __m256i sums[3]{};
      int k=0;
      for (;k+8<=n;k+=8) {
        auto a=_mm256_loadu_si256((const __m256i*)(x.data()+k));
        auto odd=_mm256_srli_epi64(a,32);
        for (int c=0;c<3;++c) {
          auto b=_mm256_loadu_si256((const __m256i*)(coef[c].data()+k));
          sums[c]=_mm256_add_epi64(sums[c],_mm256_mul_epi32(a,b));
          sums[c]=_mm256_add_epi64(sums[c],_mm256_mul_epi32(odd,_mm256_srli_epi64(b,32)));
        }
      }
      for (int c=0;c<3;++c) {
        auto t=_mm_add_epi64(_mm256_castsi256_si128(sums[c]),_mm256_extracti128_si256(sums[c],1));
        out[c]=1024+_mm_cvtsi128_si64(_mm_add_epi64(t,_mm_srli_si128(t,8)));
        for(int j=k;j<n;++j) out[c]+=I(coef[c][j])*x[j];
      }
    }
  }
#endif

  int classes() const { return preset == 1 ? 32 : preset == 2 ? 16 : 0; }

  // Select a line model by local contrast, chroma activity and dominant direction.
  int group(int g, int i) const {
    int dx = 0, dy = 0, green = 0;
    for (int c = 0; c < 3; ++c) {
      auto p = &plane[c][i];
      if (g) {
        dx += abs(p[0] - p[-1]) + abs(p[0] - p[1]);
        dy += abs(p[0] - p[-w]) + abs(p[0] - p[w]);
      } else {
        dx += abs(p[-w] - p[-w - 1]) + abs(p[-w] - p[1 - w]);
        dy += abs(p[-1] - p[-w - 1]) + abs(p[-1] - p[-w]);
      }
      if (!c) green = dx + dy;
    }
    const int level = clamp(logFloor(1 + ((dx + dy) >> max(bits - 10, 0))) - 2, 0, 7);
    int id = 2 * level + (2 * green < dx + dy);
    if (preset == 1) id = 2 * id + (dx > dy);
    return g * classes() + id;
  }
  void fit(int g, Filter& weights, int n, const vector<int>& indices) const {
    const int m = n + 3, stride = (m + 7) & ~7;
    const int samples = min(int(indices.size()), preset == 1 ? 90000 : 16000);
    const int unit = 1 << max(bits - 10, 0);
    vector<float> gram(m * stride);
    for (int pass = 0; pass < (preset == 1 ? 6 : 2); ++pass) {
      fill(gram.begin(), gram.end(), 0.f);
      for (int t = 0; t < samples; ++t) {
        int base[3], i = indices[t * indices.size() / samples];
        Row values;
        features(g, i, values, base);
        int size = max(1, unit / 2);
        for (int c = 0; c < 3; ++c) {
          values[n + c] = plane[g * 3 + c][i] - base[c];
          size += abs(values[n + c] - (pass ? predict(weights[c], values, n + c) : 0));
        }
        alignas(32) float v[capacity]{};
        for (int k = 0; k < m; ++k) v[k] = float(values[k]);
        const float wt = pass ? 16.f * unit / (float(size) * size) : 1.f / size;
#ifdef IPL_RUNTIME
        if (!cpu::caps().neural) {
          for (int k=0;k<m;++k) {
            auto* row = &gram[k * stride];
            const float a = v[k]*wt;
            for (int j=k&~7;j<stride;++j) row[j] += a*v[j];
          }
          continue;
        }
#endif
        accumulateGram(gram.data(),v,wt,m,stride);
      }
      solve(gram.data(), stride, unit, n, weights);
    }
  }
#ifdef IPL_RUNTIME
  __declspec(noinline)
#endif
  static void accumulateGram(float* gram, const float* v, float wt, int m, int stride) {
    for (int k=0;k<m;++k) {
      auto* row = gram+k*stride;
      const auto a = _mm256_set1_ps(v[k]*wt);
      for (int j=k&~7;j<stride;j+=8)
        _mm256_storeu_ps(row+j,_mm256_fmadd_ps(a,_mm256_load_ps(v+j),_mm256_loadu_ps(row+j)));
    }
  }
  static void solve(const float* gram, int stride, int unit, int n, Filter& weights, bool packed = false) {
    const int m = n + 3;
    // Eliminate shared predictors once, then use earlier channels as extra taps.
    // LinAlg stores the upper triangle in groups of four columns. Expand only
    // the entries this system will use, directly into the elimination buffer.
    unique_ptr<double[]> matrix(new double[m * stride]);
    for (int k = 0; k < m; ++k) {
      const int first = packed ? k & ~3 : 0;
      for (int j = k; j < m; ++j) matrix[k * stride + j] = gram[j - first];
      gram += stride - first;
    }
    for (int k = 0; k < m; ++k) {
      auto* row = &matrix[k * stride];
      row[k] += 32 * unit;
      if (!(row[k] > 0) || !isfinite(row[k])) return;
      const double inv = 1.0 / max(1., row[k]);
      for (int j = k + 1; j < m; ++j) row[j] *= inv;
#ifdef IPL_RUNTIME
      if (cpu::caps().width < cpu::avx2) {
        for (int t=k+1;t<m;++t)
          for (int j=t;j<m;++j) matrix[t*stride+j]-=row[t]*row[j]*row[k];
        continue;
      }
#endif
      const auto diag = _mm256_set1_pd(row[k]);
      for (int t = k + 1; t < m; ++t) {
        auto* dst = &matrix[t * stride];
        const auto x = _mm256_set1_pd(row[t]);
        int j = t;
        for (; j + 4 <= m; j += 4) {
          auto a = _mm256_mul_pd(x, _mm256_loadu_pd(row + j));
          _mm256_storeu_pd(dst + j, _mm256_sub_pd(_mm256_loadu_pd(dst + j), _mm256_mul_pd(a, diag)));
        }
        for (; j < m; ++j) dst[j] -= row[t] * row[j] * row[k];
      }
    }
    for (int c = 0; c < 3; ++c) {
      double coef[capacity];
      for (int k = n + c - 1; k >= 0; --k) {
        const auto* row = &matrix[k * stride];
        double a = row[n + c];
        for (int u = k + 1; u < n + c; ++u) a -= row[u] * coef[u];
        coef[k] = clamp(a, -7.99, 7.99);
        weights[c][k] = int(lround(coef[k] * 2048));
      }
    }
  }

  // Stream the fast predictor through one row of RGB differences.
  template <bool encode, class Code>
  void direct(uint16_t* data, int stride, Rect r, Code code) {
    const int mask = (1 << bits) - 1;
    vector<int> row(w * 3), history(w * 3);
    for (int y = 0; y < h; ++y) {
      int left[3]{}, corner[3]{}, avg[3]{};
      auto p = data + 3 * ((r.y + y) * stride + r.x);
      for (int x = 0; x < 3 * w; x += 3) {
        int rgb[3];
        if constexpr (encode) {
          rgb[0] = p[x + 1];
          rgb[1] = p[x] - rgb[0];
          rgb[2] = p[x + 2] - rgb[0];
          ck((p[x] | p[x + 1] | p[x + 2]) <= mask);
        }
        for (int c = 0; c < 3; ++c) {
          const int t = row[x + c], l = left[c];
          const int pred = l + t - clamp(corner[c], min(l, t), max(l, t));
          const int a = (avg[c] + history[x + c] + 1) >> 1;
          const int ctx = 8 * c + clamp(logFloor(a + 1) - (bits == 8 ? 0 : bits - 12), 0, 7);
          int e;
          if constexpr (encode) {
            e = wrap(rgb[c] - pred);
            code(ctx, (unsigned(e) << 1) ^ unsigned(e >> 31));
          } else {
            e = unzigzag(code(ctx, 0));
            const int offset = c ? rgb[0] : 0;
            rgb[c] = ((pred + e + offset) & mask) - offset;
          }
          corner[c] = t;
          left[c] = row[x + c] = rgb[c];
          avg[c] = history[x + c] = (a + abs(e)) >> 1;
        }
        if constexpr (!encode) {
          p[x] = rgb[1] + rgb[0];
          p[x + 1] = rgb[0];
          p[x + 2] = rgb[2] + rgb[0];
        }
      }
    }
  }

  template <bool encode, class Code>
  void walk(const Filter* filters, Code code) {
    const int mask = (1 << bits) - 1;
#ifdef IPL_RUNTIME
    auto dot = !encode && bits==16 && cpu::caps().width>=cpu::avx2
      ? (cpu::caps().dot==cpu::avx512 ? dot3<true> : dot3<false>) : nullptr;
#endif
    vector<int> history(3 * (w + 1)), activity(w * h * 3);
    for (int g = 0; g < 4; ++g) {
      fill(history.begin(), history.end(), 0);
      for (int y = 0; y < h; ++y) {
        int left[3]{};
        for (int x = 0; x < w; ++x) {
          const int i = y * w + x;
          Row v;
          int green = 0, red = 0, greenAvg = 0;
          int base[3];
          const int n = x >= 2 && x < w - 2 && y >= 2 && y < h - 2 ? features(g, i, v, base) : 0;
          const int id = n ? group(g, i) : 0;
#ifdef IPL_RUNTIME
          I sums[3];
          if (dot && n) dot(filters[id],v,n,sums);
#endif
          for (int c = 0; c < 3; ++c) {
            const int k = 3 * g + c;
            int* p = &plane[k][i];
            int pred;
#ifdef IPL_RUNTIME
            if (dot && n) {
              I sum=sums[c];
              for (int j=0;j<c;++j) sum+=I(filters[id][c][n+j])*v[n+j];
              pred=base[c]+int(sum>>11);
            } else
#endif
            if (n)
              pred = base[c] + predict(filters[id][c], v, n + c);
            else {
              const int l = x ? p[-1] : 0, t = y ? p[-w] : l, tl = x && y ? p[-w - 1] : 0;
              pred = clamp(l + t - tl, min(l, t), max(l, t));
            }
            int& above = history[3 * x + c];
            const int avg = (3 * left[c] + 3 * above + 2 * history[3 * x + c + 3] + 4) >> 3;
            int ctx, legacy = 0;
            // Blend log amplitudes. Left/top activity belongs to the current band,
            // right/bottom to the previously decoded band.
            if (preset == 1 && n) {
              auto mag = [&](int a) {
                unsigned u = a + (1 << max(bits - 13, 0));
                const int b = logFloor(u);
                return b * 8 + ((u * 8 >> b) & 7);
              };
              const int* a = &activity[3 * i + c];
              int guide = g ? mag((4 * a[0] + a[3] + a[-3] + a[3 * w] + a[-3 * w]) / 8) : 0;
              const auto* z = &plane[c][i];
              const int grad = g ? abs(2 * z[0] - z[-1] - z[1]) + abs(2 * z[0] - z[-w] - z[w])
                                 : abs(z[-1] - z[-w]) + abs(z[-w - 1] - z[-1]) + abs(z[-w] - z[1 - w]);
              const int local = mag(avg), correction = mag(abs(pred - base[c])), edge = mag(grad);
              if (encode || !calibrated) {
                int v0 = (g ? 6 : 10) * local + 5 * guide + 2 * mag(c ? green : left[c]) + 2 * correction + edge;
                legacy = clamp((v0 + 32) / 64 - (bits == 8 ? 0 : 2 * (bits - 12)), 0, 15);
                ctx = 16 * k + legacy;
              }
              if (calibrated) {
                if (!c) greenAvg = local;
                ctx = 16 * k + ilbLevel(k, local, guide, correction, edge, mag(green), mag(red), greenAvg);
              }
            } else {
              int level = avg;
              if (g) level = (2 * level + activity[3 * i + c] + 1) / 3;
              if (c) level = (3 * level + green + 2) / 4;
              legacy = clamp(magnitude(level) - (bits == 8 ? 0 : 2 * (bits - 12)), 0, 15);
              ctx = 16 * k + legacy;
            }
            int e;
            if constexpr (encode) {
              e = wrap(*p - pred);
              code(ctx, zigzag(e), legacy);
            } else {
              e = unzigzag(code(ctx, 0));
              const int offset = c ? plane[3 * g][i] : 0;
              const int a = pred + e + offset;
              *p = (g ? wrap(a) : (a & mask)) - offset;
            }
            left[c] = above = (avg + abs(e)) >> 1;
            if (!c) green = abs(e);
            if (c == 1) red = abs(e);
            activity[3 * i + c] = g ? (activity[3 * i + c] + 2 * abs(e)) / 3 : (abs(e) + avg) / 4;
            if (n) v[n + c] = *p - base[c];
          }
        }
      }
    }
  }

#include "mmax_walk.inc"

  template <bool encode>
  vector<Filter> bank(V& packet, size_t& pos) const {
    vector<Filter> filters(4 * classes());
    if (preset == 3 || w <= 4 || h <= 4) return filters;
    int lengths[4];
    for (int g = 0; g < 4; ++g) {
      Row v;
      int base[3];
      lengths[g] = features(g, 2 * w + 2, v, base);
    }
    if constexpr (encode) {
      // One index list for the coarse band, one shared by all detail bands.
      vector<vector<int>> indices(2 * classes());
      vector<Job> jobs(filters.size());
      runJobs(jobs, 2, [&](Job& j) {
        const int g = int(&j - jobs.data());
        for (int y = 2; y < h - 2; ++y)
          for (int x = 2; x < w - 2; ++x) {
            const int i = y * w + x;
            indices[group(g, i)].push_back(i);
          }
      }, 0, 2);
      runJobs(
          jobs, 32,
          [&](Job& j) {
            // Start the longest stencils first.
            const int id = int(jobs.size() - 1 - (&j - jobs.data())), g = id / classes();
            fit(g, filters[id], lengths[g], indices[g ? classes() + id % classes() : id]);
          },
          0, int(jobs.size()));
    }
    for (int id = 0; id < int(filters.size()); ++id) {
      const int n = lengths[id / classes()];
      for (int c = 0; c < 3; ++c)
        for (int j = 0; j < n + c; ++j) {
          if constexpr (encode)
            putLE(packet, filters[id][c][j], 2);
          else {
            filters[id][c][j] = int16_t(getLE(packet, pos, 2));
            pos += 2;
          }
        }
    }
    return filters;
  }

  template <bool encode>
  void process(uint16_t* data, int stride, Rect rect, AnsReader* reader, vector<uint32_t>& symbols,
               const vector<Model>& models, Counts* counts, const Filter* filters, const uint8_t* priors) {
    if constexpr (encode) {
      symbols.resize(w * h * (preset == 3 ? 3 : 12));
      auto* dest = symbols.data();
      auto add = [&](int ctx, unsigned u, unsigned legacy = 0) {
        // Same unsigned prefix as token(u,false), including literal values below 16.
        const int lg = logFloor(u | 15);
        const int s = int((lg - 3) * 8 + (u >> (lg - 3)));
        ++counts[ctx][s];
        // RGB16 needs at most 12 literal bits. Use bits 12..15 for the ILB1 level
        // until the frame histogram selects the cheaper context model.
        if (calibrated) {
          ++counts[192 + (ctx & 0xf0) + legacy][s];
          u = (legacy << 12) | (u & 4095);
        }
        *dest++ = (ctx << 24) | (s << 16) | u;
      };
      if (preset == 3)
        direct<true>(data, stride, rect, add);
      else if (priors)
        neural<true>(filters, add, priors);
      else
        walk<true>(filters, add);
    } else {
      auto ans = *reader;  // Keep each hot rANS state on its worker's stack.
      auto read = [&](int ctx, unsigned) {
        const auto& m = models[ctx];
        ck(m.cdf.back() == scale);
        const int s = m.symbol[ans.get(scaleBits)];
        ans.advance(m.cdf[s], m.cdf[s + 1] - m.cdf[s], scaleBits);
        if (s < 16) return unsigned(s);
        const int n = (s >> 3) - 1;
        const unsigned value = ((8u | (s & 7)) << n) | ans.get(n);
        ans.state >>= n;
        ans.renormalize();
        return value;
      };
      if (preset == 3)
        direct<false>(data, stride, rect, read);
      else if (priors) {
#ifdef IPL_RUNTIME
        if (!cpu::caps().neural) neural<false,false,CausalNet<PortableMath>>(filters,read,priors);
        else
#endif
          neural<false>(filters,read,priors);
      }
      else
        walk<false>(filters, read);
      ck(ans.pos == ans.start && ans.state == ansFloor);
    }
  }
};

vector<Job> grid(int w, int h, int bits, int preset) {
  checkBlockFrame(w, h, bits);
  ck(preset >= 1 && preset <= 4);
  const int nx = preset == 4 ? (w + 959) / 960 : preset == 1 ? (w + 1919) / 1920 : (w + 511) / 512,
            ny = preset == 4 ? (h + 719) / 720 : preset == 1 ? (h + 1079) / 1080 : (h + 543) / 544;
  vector<Job> jobs;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      int x = w * i / nx, y = h * j / ny;
      jobs.push_back({{x, y, w * (i + 1) / nx - x, h * (j + 1) / ny - y}, 0, {}});
    }
  return jobs;
}

enum class Backend { Auto, CPU, GPU };

bool supportsGpu(int w, int h, int bits, int preset) {
  return (preset == 1 || preset == 4) && (bits == 8 || bits == 10 || bits == 16) && w > 0 && h > 0 && w <= 3840 && h <= 2160;
}

V packDense(V& raw, int w, int h, int bits, int preset, vector<Job> jobs, Backend backend,
            void (*release)(), decltype(losslessGpu)* encodeGpu, mmax::Trainer train, vector<Block::Filter>& filters) {
  const bool neural = preset == 4;
  future<void> cleanup;
  const bool calibrated = preset == 1 && bits == 16;
  V table;
  bool reusable = true;
  vector<uint32_t> gpuSymbols;
  const bool supported = supportsGpu(w, h, bits, preset);
  if (filters.empty() && supported && (backend == Backend::GPU || (backend == Backend::Auto && w * h >= 1000000))) {
    static_assert(Block::capacity == ilb::capacity);
    filters.resize(128);
    vector<Job> systems(128);
    const auto solve = [&](const float* gram, int* coef, bool packed) {
      runJobs(
          systems, 32,
          [&](Job& job) {
            const int id = 127 - int(&job - systems.data()), g = id / 32, d = ilb::pitch[g];
            auto& f = filters[id];
            const int count = packed ? d * (d + 4) / 2 : d * d;
            const auto* matrix = gram + g * 32 * Block::capacity * Block::capacity + (id % 32) * count;
            Block::solve(matrix, d, 64, ilb::taps[g], f, packed);
            for (int j = 0; j < Block::capacity; ++j)
              for (int c = 0; c < 3; ++c) coef[(id * Block::capacity + j) * 3 + c] = f[c][j];
          },
          0, 128);
    };
    try {
      // The shader lifts pixel pairs. Match Block::pixels at each rectangle
      // edge without changing the image grid, checksum or stored dimensions.
      int nx = w / jobs.front().rect.w, ny = h / jobs.front().rect.h;
      const bool emit = !neural && w % nx == 0 && h % ny == 0;
      if (!emit) nx = ny = 1;  // Unequal rectangles use GPU fitting only.
      const int tw = w / nx, th = h / ny;
      const int pw = tw + (tw & 1), ph = th + (th & 1);
      V upload;
      if (pw != tw || ph != th) {
        upload.resize(size_t(pw) * ph * nx * ny * 6);
        for (int y = 0; y < ph * ny; ++y) {
          const int sy = (y / ph) * th + min(y % ph, th - 1);
          for (int x = 0; x < nx; ++x) {
            auto* dst = upload.data() + 6 * (y * pw * nx + x * pw);
            memcpy(dst, raw.data() + 6 * (sy * w + x * tw), 6 * tw);
            if (pw != tw) memcpy(dst + 6 * tw, dst + 6 * (tw - 1), 6);
          }
        }
      }
      encodeGpu(upload.empty() ? raw.data() : upload.data(), pw * nx, ph * ny, bits,
                emit ? nx : 0, emit ? ny : 0, solve, gpuSymbols);
      // mmax fits the whole picture. Padding inside L1 tiles changes its samples.
      reusable = (nx == 1 || pw == tw) && (ny == 1 || ph == th);
    } catch (const runtime_error& e) {
      if (backend == Backend::GPU) throw;
      cerr << "GPU unavailable, using CPU: " << e.what() << '\n';
      filters.clear();
      gpuSymbols.clear();
    }
    if (!neural && release) cleanup = async(launch::async, release);
  }
  if (filters.empty() && preset != 3) {
    Block all({0, 0, w, h}, bits, preset);
    all.pixels<false>(reinterpret_cast<uint16_t*>(raw.data()), w, {0, 0, w, h});
    size_t pos = 0;
    filters = all.bank<true>(table, pos);
  } else if (!filters.empty() && w > 8 && h > 8) {
    // GPU or reused L1 bank. Tiny images omit the table (see Block::bank).
    for (int id = 0; id < 128; ++id)
      for (int c = 0; c < 3; ++c)
        for (int j = 0; j < int(ilb::taps[id / 32]) + c; ++j) putLE(table, filters[id][c][j], 2);
  }
  const size_t priorOffset = table.size();
  if (neural) {
    unsigned count = 4 * 65536;
    const auto& rect = jobs.front().rect;
    const unsigned usable = unsigned(jobs.size()) * ((rect.w - 1) / 2) * ((rect.h - 1) / 2);
    while (count > usable) count /= 2;
    if (train && count >= mmax::batch) {
      // Each upload fits within the Vulkan 128 MiB storage buffer limit.
      const unsigned chunk = min(65536u, count);
      vector<vector<uint16_t>> samples(count / chunk);
      for (auto& part : samples) part.resize(4 * chunk * mmax::stride);
      runJobs(jobs, 32, [&](Job& j) {
        const int k = int(&j - jobs.data());
        const unsigned start = unsigned(count * k / jobs.size());
        const unsigned end = unsigned(count * (k + 1) / jobs.size());
        Block b(j.rect, bits, preset);
        b.pixels<false>(reinterpret_cast<uint16_t*>(raw.data()), w, j.rect);
        b.neural<true, true>(filters.data(), [](int, unsigned) {}, nullptr,
                             samples.data(), count, start, end - start);
      }, 0, int(jobs.size()));
      static_assert(MmaxNet::bytes <= mmax::weightsPerBand);
      vector<float> weights(4 * mmax::weightsPerBand);
      MmaxNet initial;
      for (int g = 0; g < 4; ++g)
        for (unsigned i = 0; i < MmaxNet::bytes / 8; ++i)
          _mm256_storeu_ps(weights.data() + g * mmax::weightsPerBand + 8 * i, initial.item(i));
      try {
        for (const auto& part : samples) train(part, weights);
        for (int g = 0; g < 4; ++g) MmaxNet::save(table, weights.data() + g * mmax::weightsPerBand);
      } catch (const runtime_error& e) {
        if (backend == Backend::GPU) throw;
        cerr << "GPU training unavailable, using online prediction: " << e.what() << '\n';
        table.resize(priorOffset);
      }
    }
    if (release) cleanup = async(launch::async, release);
    table.resize(priorOffset + 4 * MmaxNet::bytes);
  }
  vector<vector<uint32_t>> streams(jobs.size());
  const int contextsPerModel = preset == 3 ? 24 : 192;
  // Histogram slices need not follow the (often much smaller) number of rANS streams.
  vector<Job> slices(min<size_t>(32, (gpuSymbols.size() + 524287) / 524288));
  auto& work = gpuSymbols.empty() ? jobs : slices;
  vector<vector<Counts>> counts(work.size(), vector<Counts>(calibrated ? 384 : contextsPerModel));
  auto legacyContext = [](uint32_t symbol) { return ((symbol >> 24) & 0xf0) | ((symbol >> 12) & 15); };
  runJobs(
      work, 32,
      [&](Job& job) {
        const size_t k = &job - work.data();
        if (!gpuSymbols.empty()) {
          const size_t end = gpuSymbols.size() * (k + 1) / work.size();
          const auto* p = gpuSymbols.data();
          for (size_t i = gpuSymbols.size() * k / work.size(); i < end; i++) {
            const unsigned ctx = p[i] >> 24, s = (p[i] >> 16) & 255;
            ck(ctx < 192 && s < alphabet);
            ++counts[k][ctx][s];
            if (calibrated) ++counts[k][192 + legacyContext(p[i])][s];
          }
          return;
        }
        Block b(job.rect, bits, preset);
        b.calibrated = calibrated;
        if (preset != 3) b.pixels<false>(reinterpret_cast<uint16_t*>(raw.data()), w, job.rect);
        b.process<true>(reinterpret_cast<uint16_t*>(raw.data()), w, job.rect, nullptr, streams[k], {},
                        counts[k].data(), filters.data(), neural ? table.data() + priorOffset : nullptr);
      },
      0, int(work.size()));
  if (!reusable) filters.clear();
  auto& merged = counts.front();
  for (size_t k = 0; k < merged.size(); ++k)
    for (size_t t = 1; t < counts.size(); ++t)
      for (int s = 0; s < alphabet; ++s) merged[k][s] += counts[t][k][s];
  // Both models code identical residuals and tails. Only the prefix entropy differs.
  auto cost = [&](int offset) {
    double bits = 0;
    for (int k = 0; k < contextsPerModel; ++k) {
      uint32_t total = 0;
      for (auto n : merged[offset + k]) {
        total += n;
        if (n) bits -= n * log2(double(n));
      }
      if (total) bits += total * log2(double(total));
    }
    return bits;
  };
  const bool legacy = calibrated && cost(192) <= cost(0);
  V out{'I', 'L', uint8_t(neural ? 'M' : 'B'), uint8_t(calibrated && !legacy ? '2' : '1')};
  out.reserve(raw.size());
  putLE(out, w, 2);
  putLE(out, h, 2);
  out.push_back(uint8_t(bits));
  out.push_back(uint8_t(preset));
  putLE(out, checksum(raw), 4);

  // With state < 2^31, rounding the reciprocal up at 31+ceil(log2(freq))
  // bits contributes less than 1/freq. The quotient is exact for every symbol.
  struct Code { uint32_t reciprocal, shift; uint16_t start, freq; };
  vector<array<Code, alphabet>> models(contextsPerModel);
  for (size_t k = 0; k < models.size(); ++k) {
    const auto& hist = merged[(legacy ? 192 : 0) + k];
    // Round to nearest, then assign the remaining units by change in coding cost.
    Counts freq{};
    uint32_t total = 0;
    for (auto n : hist) total += n;
    int remaining = scale;
    for (int s = 0; s < alphabet; ++s)
      if (hist[s]) {
        freq[s] = max(1u, uint32_t((uint64_t(hist[s]) * scale + total / 2) / total));
        remaining -= freq[s];
      }
    while (total && remaining) {
      double best = -1e30;
      int pick = -1;
      const int d = remaining > 0 ? 1 : -1;
      for (int s = 0; s < alphabet; ++s)
        if (freq[s] && (d > 0 || freq[s] > 1)) {
          const double gain = hist[s] * log(1. + double(d) / freq[s]);
          if (gain > best) {
            best = gain;
            pick = s;
          }
        }
      freq[pick] += d;
      remaining -= d;
    }
    uint32_t start = 0;
    for (int s = 0; s < alphabet; ++s) {
      const uint32_t f = freq[s];
      if (f) {
        const uint32_t shift = f == 1 ? 31 : 32 + logFloor(f - 1);
        models[k][s] = {uint32_t(((uint64_t(1) << shift) + f - 1) / f), shift, uint16_t(start), uint16_t(f)};
        start += f;
      }
      putLE(table, f, 2);
    }
    ck(start == 0 || start == scale);
  }
  uLongf len = compressBound(uLong(table.size()));
  out.resize(18 + len);
  ck(compress2(out.data() + 18, &len, table.data(), uLong(table.size()), 1) == Z_OK);
  out.resize(18 + len);
  memcpy(&out[14], &len, 4);
  runJobs(
      jobs, 32,
      [&](Job& job) {
        auto& packet = job.bitstream;
        auto& symbols = streams[&job - jobs.data()];
        AnsWriter ans;
        const size_t num = gpuSymbols.empty() ? symbols.size() : gpuSymbols.size() / jobs.size();
        auto* first = gpuSymbols.empty() ? symbols.data() : gpuSymbols.data() + num * (&job - jobs.data());
        ans.bytes.reserve(num * 2);
        for (auto it = first + num; it != first;) {
          --it;
          const int s = (*it >> 16) & 255, n = tailBits(s);
          if (n) {
            while (ans.state >= (ansFloor << 8) >> n) {
              ans.bytes.push_back(uint8_t(ans.state));
              ans.state >>= 8;
            }
            ans.state = (ans.state << n) | (*it & ((1u << n) - 1));
          }
          const auto& code = models[legacy ? legacyContext(*it) : *it >> 24][s];
          while (ans.state >= ((ansFloor >> scaleBits) << 8) * code.freq) {
            ans.bytes.push_back(uint8_t(ans.state));
            ans.state >>= 8;
          }
          const uint32_t q = uint32_t((uint64_t(ans.state) * code.reciprocal) >> code.shift);
          ans.state += code.start + q * (scale - code.freq);
        }
        packet = move(ans.bytes);
        putLE(packet, ans.state, 4);
      },
      0, int(jobs.size()));
  for (const auto& j : jobs) {
    putLE(out, uint32_t(j.bitstream.size()), 4);
    append(out, j.bitstream);
  }
  return out;
}

V packBlocks(V raw, int w, int h, int bits, int preset, Backend backend = Backend::Auto,
             void (*release)() = nullptr, decltype(losslessGpu)* encodeGpu = losslessGpu,
             mmax::Trainer train = nullptr, bool* skippedFit = nullptr) {
  const bool search = preset == 4;
#ifdef IPL_RUNTIME
  if (search && !cpu::caps().neural) preset = 1;
#endif
  auto jobs = grid(w, h, bits, preset);
  ck(raw.size() == size_t(w) * h * 6);
  if (backend == Backend::GPU && !supportsGpu(w, h, bits, preset))
    throw runtime_error("GPU fitting requires l1 or mmax, 1x1 through 3840x2160");
  if (bits < 16) {
    const auto* samples = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < raw.size() / 2; ++i) ck(samples[i] < (1u << bits));
  }
  const bool thorough = preset == 1 || preset == 4;
  V indexed;
  auto finish = [&](V packet) {
    if (!indexed.empty() && indexed.size() < packet.size()) packet.swap(indexed);
    return raster::choose(move(packet), raw, w, h, bits, thorough);
  };
  vector<Block::Filter> filters;
  V regular;
  if (preset != 3) {
    const bool grid420 = canGrid420(raw, w, h, bits);
    if (grid420 && preset == 2) return finish(packGrid420(raw, w, h));
    const bool compareL1 = preset == 4 && (bits != 16 || w * h >= 1000000);
    // The palette only reads the input, so it can run alongside independent
    // grid coding, the L2 fast candidate or mmax's regular GPU/CPU fit.
    const auto policy = grid420 || preset == 2 || compareL1 ? launch::async : launch::deferred;
    auto paletteTask = async(policy, [&] { return palette::pack(raw, w, h, bits); });
    auto fast = [&] {
      return packDense(raw, w, h, bits, 3, grid(w, h, bits, 3), Backend::CPU, nullptr, nullptr, nullptr, filters);
    };
    if (grid420) {
      if (skippedFit) *skippedFit = true;
      if (release) release();
      auto packet = packGrid420(raw, w, h);
      indexed = paletteTask.get();
      return finish(move(packet));
    }
    if (preset == 2) regular = fast();
    if (compareL1)
      regular = packDense(raw, w, h, bits, 1, grid(w, h, bits, 1), backend, nullptr, encodeGpu, nullptr, filters);
    indexed = paletteTask.get();

    // A dictionary can lose to prediction even when colors repeat. Only skip
    // L1/L2 fitting on large RGB16 images at <=10 bpp and half the actual L3 size.
    const bool compact = bits == 16 && w * h >= 1000000 && !indexed.empty() && indexed.size() * 8 <= 10u * w * h;
    if (preset == 1 && compact) regular = fast();
    if ((compact && preset != 4 && indexed.size() * 2 <= regular.size()) ||
        (bits != 8 && compareL1 && !indexed.empty() && indexed.size() <= regular.size())) {
      if (skippedFit) *skippedFit = !compareL1;
      if (release) release();
      return finish(move(regular));
    }
  }
  // Repeated colors can also be clipped channels with noisy, poorly predicted
  // indices. Compare actual packets, including the dictionary and model tables.
  // Overlap the extra RGB8 candidate with the existing block search.
  future<V> enhanced;
  int spatialMode = 0;
  if (bits == 8 && thorough) {
    spatialMode = spatial::choose(raw, w, h);
    enhanced = async(launch::async, [&raw, w, h, spatialMode] {
      return spatial::process<true>(raw, {}, w, h, 15, spatialMode+2);
    });
  }
  auto packet = packDense(raw, w, h, bits, preset, move(jobs), backend, release, encodeGpu, train, filters);
  if (!regular.empty() && regular.size() <= packet.size()) packet.swap(regular);
  if (enhanced.valid()) {
    auto compare = [&](V candidate) {
      if (candidate.size() < packet.size()) packet.swap(candidate);
    };
    compare(enhanced.get());
    if (search) {
      compare(spatial::process<true>(raw, {}, w, h, 16, spatialMode));
      compare(spatial::process<true>(raw, {}, w, h, 16, 5-spatialMode));
      compare(spatial::process<true>(raw, {}, w, h, 16, spatialMode+4));
      compare(spatial::process<true>(raw, {}, w, h, 16, spatialMode+6));
      compare(spatial::process<true>(raw, {}, w, h, 16));
    }
  }
  return finish(move(packet));
}

V unpackBlocks(const V& packet, int workers) {
  ck(workers >= 1 && workers <= 32 && blockMagic(packet));
  if (packet[2] == 'S') {
    ck(packet.size() >= 13 && packet[8] == 8);
    V raw;
    return spatial::process<false>(raw, packet, getLE(packet, 4, 2), getLE(packet, 6, 2), workers);
  }
  if (packet[2] == 'J') return jpeg::process<false>(packet, workers);
  if (packet[2] == 'R') return raster::unpack(packet);
  ck(packet.size() >= 18);
  if (packet[2] == 'P') return palette::unpack(packet);
  if (packet[2] == 'G') return unpackGrid420(packet, workers);
  const int w = getLE(packet, 4, 2), h = getLE(packet, 6, 2), bits = packet[8], preset = packet[9];
  const bool neural = preset == 4;
  const bool calibrated = packet[3] == '2';
  ck(neural == (packet[2] == 'M') && (!calibrated || (preset == 1 && bits == 16)));
  auto jobs = grid(w, h, bits, preset);
  const auto len = getLE(packet, 14, 4);
  ck(len <= packet.size() - 18);
  V table(512 * 1024);
  uLongf decoded = uLongf(table.size());
  uLong used = len;
  ck(uncompress2(table.data(), &decoded, packet.data() + 18, &used) == Z_OK && used == len);
  table.resize(decoded);
  size_t pos = 0;
  vector<Block::Filter> filters;
  if (preset != 3) {
    // Only the stencil lengths are needed to read the table.
    Block all({0, 0, min(w, 10), min(h, 10)}, bits, preset);
    filters = all.bank<false>(table, pos);
  }
  const size_t priorOffset = pos;
  if (neural) pos += 4 * MmaxNet::bytes;
  ck(pos <= table.size());
  vector<Model> models(preset == 3 ? 24 : 192);
  for (auto& m : models) {
    Counts freq;
    for (auto& f : freq) {
      f = getLE(table, pos, 2);
      pos += 2;
    }
    m.set(freq, true);
  }
  ck(pos == table.size());
  pos = 18 + len;
  vector<AnsReader> readers;
  readers.reserve(jobs.size());
  for (size_t k = 0; k < jobs.size(); ++k) {
    const size_t n = getLE(packet, pos, 4);
    pos += 4;
    ck(n >= 4 && n <= packet.size() - pos);
    readers.emplace_back(packet, pos, pos + n);
    pos += n;
  }
  ck(pos == packet.size());
  V raw(size_t(w) * h * 6);
  runJobs(
      jobs, workers,
      [&](Job& job) {
        Block b(job.rect, bits, preset);
        b.calibrated = calibrated;
        vector<uint32_t> unused;
        b.process<false>(reinterpret_cast<uint16_t*>(raw.data()), w, job.rect, &readers[&job - jobs.data()], unused, models,
                         nullptr, filters.data(), neural ? table.data() + priorOffset : nullptr);
        if (preset != 3) b.pixels<true>(reinterpret_cast<uint16_t*>(raw.data()), w, job.rect);
      },
      0, int(jobs.size()));
  ck(checksum(raw) == getLE(packet, 10, 4));
  return raw;
}

}  // namespace lossless
