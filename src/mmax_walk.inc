// Training samples use only ILB1 residuals, independent of any neural prediction.
// Final encoding and decoding run the same causal updates from transmitted weights.
template <bool encode, bool collect = false, class Net = MmaxNet, class Code>
void neural(const Filter* filters, Code code, const uint8_t* priors, vector<uint16_t>* samples = nullptr,
            unsigned count = 0, unsigned start = 0, unsigned quota = 0) {
  const int mask = (1 << bits) - 1;
  using Trip = array<int, 3>;
  const int cols = w, rows = h;
  w += 4;
  h += 4;
  for (auto& a : plane) {
    vector<int> padded(w * h);
    if constexpr (encode)
      for (int y = 0; y < rows; y++) copy_n(a.data() + y * cols, cols, padded.data() + (y + 2) * w + 2);
    padded.swap(a);
  }
  vector<Trip> err(w * h), prev(w * h), avg(w * h);
  for (int g = 0; g < 4; g++) {
    Net m;
    if (!collect) m.load(priors + g * MmaxNet::bytes);
    unsigned step = 0;
    const unsigned area = unsigned((cols - 1) * (rows - 1));
    unsigned idx = 0;
    for (int y = 0; y < rows; y++)
      for (int x = 0; x < cols; x++) {
        int i = (y + 2) * w + x + 2;
        bool in = x && y;
        Row v;
        int base[3]{};
        int n = in ? features(g, i, v, base) : 0;
        int id = n ? group(g, i) : 0;
        // Keep the unrounded projection. The causal RGB estimate adds only
        // the one or two channels already reconstructed at this pixel.
        I sums[3];
        if (in)
          for (int c = 0; c < 3; ++c) sums[c] = projection(filters[id][c], v, n);
        float scale[3]{}, logval[3]{};
        auto lg = MmaxNet::lg;
        auto sq = MmaxNet::squash;
        if (in && collect) step += quota;
        const bool selected = in && (!collect || step >= area);
        if (selected && collect) step -= area;
        float target[4]{};
        // Per channel: local scale, causal errors, curvature, lower bands and distance to clipping.
        if (selected) {
          m.a[189] = .5f * ((id & 2) - 1);
          m.a[190] = 1;
          m.a[191] = ((id & 1) ? 1.f : -1.f) * .4f;
          for (int c = 0; c < 3; c++) {
            float* a = m.a + c * 63;
            int* p = &plane[c][i];
            int l = p[-1], t = p[-w], tl = p[-w - 1], tr = p[1 - w];
            int z = g ? p[0] : l;
            int grad =
                g ? abs(z - l) + abs(z - t) + abs(z - p[1]) + abs(z - p[w]) : abs(l - t) + abs(t - tl) + abs(t - tr);
            int r = avg[i - 1][c], b = avg[i - w][c], ar = avg[i - w + 1][c];
            int guide = g ? (abs(prev[i][c]) * 4 + abs(prev[i - 1][c]) + abs(prev[i + 1][c]) + abs(prev[i - w][c]) +
                             abs(prev[i + w][c])) /
                                8
                          : 0;
            float L = lg(6.f + (3 * r + 3 * b + 2 * ar) * .125f);
            float G = lg(6.f + guide);
            float P = lg(24.f + grad);
            float A = L + (g ? .25f * (G - L) : 0) + .1f * (P - L - 2);
            scale[c] = MmaxNet::ex(A);
            logval[c] = A;
            float q = 1.f / scale[c];
            a[0] = (L - 7) * .35f;
            a[1] = (P - L - 2) * .35f;
            a[2] = g ? (G - L) * .35f : 0;
            float ds = 1.f / (scale[c] + .08f * grad);
            float y0 = float(int(sums[c] >> 11));
            a[3] = sq(y0 * ds);
            a[4] = (lg(abs(y0) + 8.f) - A - 1) * .3f;
            a[5] = sq((c ? z : abs(z - 32768) - 30000) * .001f);
            a[6] = sq((z + (c ? plane[0][i - (g ? 0 : 1)] : 0) - 32768) * .0001f);
            int j = 7;
            for (int off : {-1, -w, 1 - w, -1 - w}) {
              int e = err[i + off][c];
              a[j++] = sq(e * q);
              a[j++] = (lg(abs(e) + 5.f) - A) * .33f;
            }
            if (g) {
              for (int off : {0, -1, 1, -w, w}) a[j++] = sq(prev[i + off][c] * q);
              for (int off : {-1, 1, -w, w}) a[j++] = sq((p[off] - z) * ds);
              for (int y = -1; y <= 1; y++)
                for (int x = -1; x <= 1; x++) {
                  int* b = p + y * w + x;
                  a[j++] = sq((2 * b[0] - b[-1] - b[1]) * ds * .7f);
                  a[j++] = sq((2 * b[0] - b[-w] - b[w]) * ds * .7f);
                }
              for (int off : {-1, 0, -w, 1 - w}) a[j++] = sq((p[off] + p[off + w + 1] - p[off + 1] - p[off + w]) * ds);
              for (int u = 1; u <= 2; u++)
                for (int off : {0, -1, 1, -w, w, -w - 1, w + 1, 1 - w}) {
                  if (g > u) {
                    int dir = u == 1 ? 1 : w;
                    a[j++] = sq((plane[3 * u + c][i + off] - (p[off + dir] - p[off - dir]) * .25f) * ds);
                  } else {
                    if (!off || off > 0 || off == 1 - w)
                      a[j++] = sq((p[off] - p[off - 1]) * ds);
                    else
                      a[j++] = sq(plane[3 * g + c][i + off] * ds * .5f);
                  }
                }
            } else {
              for (int off : {-2, -2 * w, 2 - w, -w - 2, -2 * w - 1, -2 * w + 1, -2 * w - 2, -2 * w + 2})
                a[j++] = sq(err[i + off][c] * q);
              for (int off :
                   {-1, -w, -w - 1, -w + 1, -2 - w, -w + 2, -2 * w, -2 * w + 1, -2 * w - 1, -2 * w + 2, -2 * w - 2}) {
                a[j++] = sq((p[off] - l) * ds);
                a[j++] = (lg(abs(p[off] - l) + 20.f) - A) * .3f;
              }
              for (int off : {-w - 1, -w, -w + 1, -2 * w - 1, -2 * w, -2 * w + 1})
                a[j++] = sq((2 * p[off] - p[off - 1] - p[off + 1]) * ds);
              for (int off : {-w - 1, -w, -w + 1, -2 * w - 1, -2 * w, -2 * w + 1, -w - 2})
                a[j++] = sq((p[off] - p[off + 1]) * ds);
              for (int off : {-w - 1, -w, -w + 1, -2}) a[j++] = sq((p[off] - p[off - w]) * ds);
            }
            int pixel = z + (c ? plane[0][i - (g ? 0 : 1)] : 0);
            a[62] = sq(min(pixel, 65535 - pixel) * ds * .25f) - .85f;
          }
          if constexpr (!collect) m.forward();
        }
        float lead[3]{};
        for (int c = 0; c < 3; c++) {
          int k = g * 3 + c;
          int* p = &plane[k][i];
          int pred;
          if (in) {
            I sum = sums[c];
            for (int j = 0; j < c; ++j) sum += I(filters[id][c][n + j]) * v[n + j];
            pred = base[c] + int(sum >> 11);
          } else {
            int l = x ? p[-1] : 0, t = y ? p[-w] : l, tl = x && y ? p[-w - 1] : 0;
            pred = clamp(l + t - tl, min(l, t), max(l, t));
          }
          int estimate = pred, ctx = 16 * k + 15;
          float mul = 1, spread = 0;
          if (!collect && in) {
            float mu = m.z[c] + (c ? m.z[5 + c] * lead[0] : 0) + (c == 2 ? m.z[8] * lead[1] : 0);
            spread = c ? abs(lead[0]) - .65f : 0;
            float shift = clamp(m.z[3 + c] + (c ? m.z[8 + c] * spread : 0), -4.f, 4.f);
            mul = MmaxNet::ex(-shift);
            estimate += int(round(scale[c] * clamp(mu, -8.f, 8.f)));
            ctx = 16 * k + clamp(int((logval[c] + shift) * 1.85f - 6.8f), 0, 14);
          }
          int e;
          if constexpr (encode) {
            e = wrap(*p - estimate);
            if constexpr (!collect) code(ctx, zigzag(e));
          } else {
            e = unzigzag(code(ctx, 0));
            int offset = c ? plane[3 * g][i] : 0;
            int z = estimate + e + offset;
            *p = (g ? wrap(z) : (z & mask)) - offset;
          }
          // Extend a completed row only from reconstructed samples, including at corners.
          if (!x) p[-1] = p[-2] = p[0];
          if (x == cols - 1) p[1] = p[2] = p[0];
          if (!y && x == cols - 1) {
            copy_n(p - cols - 1, w, p - cols - 1 - w);
            copy_n(p - cols - 1, w, p - cols - 1 - 2 * w);
          }
          err[i][c] = wrap(*p - pred);
          int hist = x && y ? (3 * avg[i - 1][c] + 3 * avg[i - w][c] + 2 * avg[i - w + 1][c] + 4) >> 3 : 0;
          avg[i][c] = (hist + abs(err[i][c])) >> 1;
          if (in) {
            v[n + c] = *p - base[c];
            if constexpr (collect) {
              if (selected) target[c] = e / scale[c];
              continue;
            }
            float z = e * mul / scale[c];
            float wgt = 5.f / (3.f + z * z);
            lead[c] = clamp(z, -3.f, 3.f);
            float delta = clamp(wgt * z * mul, -3.f, 3.f);
            m.d[c] = delta;
            m.d[3 + c] = (wgt * z * z - 1) * .7f;
            if (c) {
              m.d[5 + c] = delta * lead[0];
              m.d[8 + c] = m.d[3 + c] * spread;
            }
            if (c == 2) m.d[8] = delta * lead[1];
          }
        }
        if constexpr (collect) {
          if (selected) {
            // Permute the stratified samples before batching. Count is a power of two.
            unsigned shuffled = ((start + idx) * 40503u + 37u) & (count - 1);
            unsigned chunk = min(65536u, count);
            auto* dst = samples[shuffled / chunk].data() + (g * chunk + shuffled % chunk) * mmax::stride;
            for (int j = 0; j < 192; j += 8)
              _mm_storeu_si128((__m128i*)(dst + j), _mm256_cvtps_ph(_mm256_loadu_ps(m.a + j), 0));
            _mm_storel_epi64((__m128i*)(dst + 192), _mm_cvtps_ph(_mm_loadu_ps(target), 0));
            ++idx;
          }
        } else if (in)
          m.update(.25f);
      }
    for (int c = 0; c < 3; c++) {
      auto p = plane[3 * g + c].data() + (rows + 1) * w;
      copy_n(p, w, p + w);
      copy_n(p, w, p + 2 * w);
    }
    err.swap(prev);
  }
  if constexpr (!encode)
    for (auto& a : plane)
      for (int y = 0; y < rows; y++) memmove(a.data() + y * cols, a.data() + (y + 2) * w + 2, sizeof(int) * cols);
  w = cols;
  h = rows;
}
