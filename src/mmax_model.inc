struct NativeMath {
  using Vec = __m256;
  static float total(Vec v) {
    auto s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
  }
  static Vec op_fmadd(Vec a, Vec b, Vec c) { return _mm256_fmadd_ps(a, b, c); }
  static Vec op_loadu(const float* a) { return _mm256_loadu_ps(a); }
  static Vec op_setzero() { return _mm256_setzero_ps(); }
  static Vec op_set1(float a) { return _mm256_set1_ps(a); }
  static Vec op_add(Vec a, Vec b) { return _mm256_add_ps(a, b); }
  static Vec op_sub(Vec a, Vec b) { return _mm256_sub_ps(a, b); }
  static Vec op_mul(Vec a, Vec b) { return _mm256_mul_ps(a, b); }
  static Vec op_div(Vec a, Vec b) { return _mm256_div_ps(a, b); }
  static Vec op_sqrt(Vec a) { return _mm256_sqrt_ps(a); }
  static void op_storeu(float* a, Vec b) { return _mm256_storeu_ps(a, b); }
};

// Same lane order, fused multiply-add and pairwise reduction as the ILM1 model.
struct PortableMath {
  using Vec = array<float,8>;
  static float total(const Vec& v) {
    return ((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
  }
  static Vec op_setzero() { return {}; }
  static Vec op_set1(float a) { Vec v; v.fill(a); return v; }
  static Vec op_loadu(const float* p) { Vec v; copy_n(p,8,v.begin()); return v; }
  static void op_storeu(float* p, const Vec& a) { copy_n(a.begin(),8,p); }
  static Vec op_fmadd(Vec a, const Vec& b, const Vec& c) {
    for (int i=0;i<8;++i) a[i]=std::fma(a[i],b[i],c[i]);
    return a;
  }
  static Vec op_add(Vec a, const Vec& b) {
    for (int i=0;i<8;++i) a[i]=a[i]+b[i];
    return a;
  }
  static Vec op_sub(Vec a, const Vec& b) {
    for (int i=0;i<8;++i) a[i]=a[i]-b[i];
    return a;
  }
  static Vec op_mul(Vec a, const Vec& b) {
    for (int i=0;i<8;++i) a[i]=a[i]*b[i];
    return a;
  }
  static Vec op_div(Vec a, const Vec& b) {
    for (int i=0;i<8;++i) a[i]=a[i]/b[i];
    return a;
  }
  static Vec op_sqrt(Vec a) {
    for (int i=0;i<8;++i) a[i]=sqrt(a[i]);
    return a;
  }
};

// Online causal MLP with adaptive colour coupling. One independent learner per band and tile.
template<class Math>
struct CausalNet {
  using Vec = typename Math::Vec;
  static constexpr int N = 192, O = 11, H = 8;
  Vec w[N][H], u[O][H], h[H], dh[H];
  Vec mid[8 * H][H]{}, slope[H];
  float feature[8 * H];
  Vec pending[H]{};
  float previous[N]{};
  float a[N]{}, z[O], d[O];
  CausalNet() {
    unsigned r = 41541;
    for (auto& row : w)
      for (auto& v : row) {
        float x[8];
        for (float& t : x) {
          r = r * 1664525u + 1013904223u;
          t = (int(r) >> 16) * 0.000005f;
        }
        v = Math::op_loadu(x);
      }
    for (auto& row : u)
      for (auto& v : row) v = Math::op_setzero();
  }
  void forward() {
    Vec s[H]{};
    // Apply the previous sample's gradient on the next read of the first layer.
    for (int j = 0; j < N; j++) {
      const auto last = Math::op_set1(previous[j]);
      const auto current = Math::op_set1(a[j]);
      for (int b = 0; b < H; b++) {
        w[j][b] = Math::op_fmadd(pending[b], last, w[j][b]);
        s[b] = Math::op_fmadd(w[j][b], current, s[b]);
      }
      previous[j] = a[j];
    }
    auto v = Math::op_set1(1.f);
    for (int b = 0; b < H; b++) {
      auto f = Math::op_div(v, Math::op_sqrt(Math::op_fmadd(s[b], s[b], v)));
      h[b] = Math::op_mul(f, s[b]);
      dh[b] = Math::op_mul(f, Math::op_mul(f, f));
    }
    Vec y[H]{};
    for (int b = 0; b < H; b++) Math::op_storeu(feature + 8 * b, h[b]);
    for (int k = 0; k < 8 * H; k++)
      for (int b = 0; b < H; b++) y[b] = Math::op_fmadd(mid[k][b], Math::op_set1(feature[k]), y[b]);
    for (int b = 0; b < H; b++) {
      auto t = Math::op_add(h[b], y[b]);
      auto f = Math::op_div(v, Math::op_sqrt(Math::op_fmadd(t, t, v)));
      h[b] = Math::op_mul(f, t);
      slope[b] = Math::op_mul(f, Math::op_mul(f, f));
    }
    for (int j = 0; j < O; j++) {
      auto sum = Math::op_setzero();
      for (int b = 0; b < H; b++) sum = Math::op_fmadd(h[b], u[j][b], sum);
      z[j] = Math::total(sum);
    }
  }
  void update(float rate) {
    Vec grad[H]{};
    for (int j = 0; j < O; j++) {
      auto v = Math::op_set1(d[j]);
      for (int b = 0; b < H; b++) {
        grad[b] = Math::op_fmadd(u[j][b], v, grad[b]);
        u[j][b] = Math::op_fmadd(Math::op_mul(v, Math::op_set1(.0005f * rate)), h[b], u[j][b]);
      }
    }
    Vec dy[H];
    float extra[8 * H];
    for (int b = 0; b < H; b++) dy[b] = Math::op_mul(grad[b], slope[b]);
    for (int j = 0; j < 8 * H; j++) {
      auto q = Math::op_setzero();
      for (int b = 0; b < H; b++) {
        q = Math::op_fmadd(dy[b], mid[j][b], q);
        mid[j][b] = Math::op_fmadd(dy[b], Math::op_set1(.004f * rate * feature[j]), mid[j][b]);
      }
      extra[j] = Math::total(q);
    }
    for (int b = 0; b < H; b++) grad[b] = Math::op_add(dy[b], Math::op_loadu(extra + 8 * b));
    for (int b = 0; b < H; b++) grad[b] = Math::op_mul(Math::op_mul(grad[b], dh[b]), Math::op_set1(.002f * rate));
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
  Vec& item(int k) {
    if (k < N * H) return w[k / H][k % H];
    k -= N * H;
    if (k < 64 * H) return mid[k / H][k % H];
    k -= 64 * H;
    return u[k / H][k % H];
  }
  // Store signed companded deltas from a fixed, reproducible initialization.
  static void save(V& table, const float* fitted) {
    CausalNet initial;
    for (unsigned i = 0; i < bytes / 8; i++) {
      float x[8];
      Math::op_storeu(x, Math::op_sub(Math::op_loadu(fitted + 8 * i), initial.item(i)));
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
      item(i) = Math::op_add(item(i), Math::op_loadu(x));
    }
  }
};

using MmaxNet = CausalNet<NativeMath>;
