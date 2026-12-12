// Online causal MLP with adaptive colour coupling. One independent learner per band and tile.
struct MmaxNet {
  static constexpr int N = 192, O = 11, H = 8;
  __m256 w[N][H], u[O][H], h[H], dh[H];
  __m256 mid[8 * H][H]{}, slope[H];
  float feature[8 * H];
  __m256 pending[H]{};
  float previous[N]{};
  float a[N]{}, z[O], d[O];
  MmaxNet() {
    unsigned r = 41541;
    for (auto& row : w)
      for (auto& v : row) {
        float x[8];
        for (float& t : x) {
          r = r * 1664525u + 1013904223u;
          t = (int(r) >> 16) * 0.000005f;
        }
        v = _mm256_loadu_ps(x);
      }
    for (auto& row : u)
      for (auto& v : row) v = _mm256_setzero_ps();
  }
  static float total(__m256 v) {
    auto s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
  }
  void forward() {
    __m256 s[H]{};
    // Apply the previous sample's gradient on the next read of the first layer.
    for (int j = 0; j < N; j++) {
      const auto last = _mm256_set1_ps(previous[j]);
      const auto current = _mm256_set1_ps(a[j]);
      for (int b = 0; b < H; b++) {
        w[j][b] = _mm256_fmadd_ps(pending[b], last, w[j][b]);
        s[b] = _mm256_fmadd_ps(w[j][b], current, s[b]);
      }
      previous[j] = a[j];
    }
    auto v = _mm256_set1_ps(1.f);
    for (int b = 0; b < H; b++) {
      auto f = _mm256_div_ps(v, _mm256_sqrt_ps(_mm256_fmadd_ps(s[b], s[b], v)));
      h[b] = _mm256_mul_ps(f, s[b]);
      dh[b] = _mm256_mul_ps(f, _mm256_mul_ps(f, f));
    }
    __m256 y[H]{};
    for (int b = 0; b < H; b++) _mm256_storeu_ps(feature + 8 * b, h[b]);
    for (int k = 0; k < 8 * H; k++)
      for (int b = 0; b < H; b++) y[b] = _mm256_fmadd_ps(mid[k][b], _mm256_set1_ps(feature[k]), y[b]);
    for (int b = 0; b < H; b++) {
      auto t = _mm256_add_ps(h[b], y[b]);
      auto f = _mm256_div_ps(v, _mm256_sqrt_ps(_mm256_fmadd_ps(t, t, v)));
      h[b] = _mm256_mul_ps(f, t);
      slope[b] = _mm256_mul_ps(f, _mm256_mul_ps(f, f));
    }
    for (int j = 0; j < O; j++) {
      auto sum = _mm256_setzero_ps();
      for (int b = 0; b < H; b++) sum = _mm256_fmadd_ps(h[b], u[j][b], sum);
      z[j] = total(sum);
    }
  }
  void update(float rate) {
    __m256 grad[H]{};
    for (int j = 0; j < O; j++) {
      auto v = _mm256_set1_ps(d[j]);
      for (int b = 0; b < H; b++) {
        grad[b] = _mm256_fmadd_ps(u[j][b], v, grad[b]);
        u[j][b] = _mm256_fmadd_ps(_mm256_mul_ps(v, _mm256_set1_ps(.0005f * rate)), h[b], u[j][b]);
      }
    }
    __m256 dy[H];
    float extra[8 * H];
    for (int b = 0; b < H; b++) dy[b] = _mm256_mul_ps(grad[b], slope[b]);
    for (int j = 0; j < 8 * H; j++) {
      auto q = _mm256_setzero_ps();
      for (int b = 0; b < H; b++) {
        q = _mm256_fmadd_ps(dy[b], mid[j][b], q);
        mid[j][b] = _mm256_fmadd_ps(dy[b], _mm256_set1_ps(.004f * rate * feature[j]), mid[j][b]);
      }
      extra[j] = total(q);
    }
    for (int b = 0; b < H; b++) grad[b] = _mm256_add_ps(dy[b], _mm256_loadu_ps(extra + 8 * b));
    for (int b = 0; b < H; b++) grad[b] = _mm256_mul_ps(_mm256_mul_ps(grad[b], dh[b]), _mm256_set1_ps(.002f * rate));
    for (int b = 0; b < H; b++) pending[b] = grad[b];
  }
  static float lg(float x) {
    int u;
    memcpy(&u, &x, 4);
    return float(u - (127 << 23)) * (1.f / (1 << 23));
  }
  static float ex(float x) {
    int u = int(x * (1 << 23)) + (127 << 23);
    float f;
    memcpy(&f, &u, 4);
    return f;
  }
  static float squash(float x) { return x / (1.f + abs(x)); }
  static constexpr unsigned bytes = (N + 64 + O) * 64;
  __m256& item(int k) {
    if (k < N * H) return w[k / H][k % H];
    k -= N * H;
    if (k < 64 * H) return mid[k / H][k % H];
    k -= 64 * H;
    return u[k / H][k % H];
  }
  // Store signed companded deltas from a fixed, reproducible initialization.
  static void save(V& table, const float* fitted) {
    MmaxNet initial;
    for (unsigned i = 0; i < bytes / 8; i++) {
      float x[8];
      _mm256_storeu_ps(x, _mm256_sub_ps(_mm256_loadu_ps(fitted + 8 * i), initial.item(i)));
      for (float f : x) {
        ck(isfinite(f));
        const float a = abs(f);
        float q = a < .25f ? a * 256 : a < 1 ? 64 + (a - .25f) * 64 : 112 + (a - 1) * 16;
        table.push_back(uint8_t(clamp(int(round(copysignf(q, f))), -127, 127)));
      }
    }
  }
  void load(const uint8_t* data) {
    for (unsigned i = 0; i < bytes / 8; i++) {
      float x[8];
      for (int j = 0; j < 8; j++) {
        const int q = int8_t(data[i * 8 + j]), a = abs(q);
        float val = a < 64 ? a / 256.f : a < 112 ? .25f + (a - 64) / 64.f : 1.f + (a - 112) / 16.f;
        x[j] = q < 0 ? -val : val;
      }
      item(i) = _mm256_add_ps(item(i), _mm256_loadu_ps(x));
    }
  }
};
