namespace palette {
// ILP1 sorts the exact source colors in Morton order over G, R-G, B-G.
// 20 index bits leave at most 19 low bits after zigzag and tokenization.
constexpr uint32_t cap = 1 << 20;
constexpr uint32_t modelCount = 64;
uint64_t spread(unsigned c) {
  uint64_t x = c & 65535;
  x = (x | (x << 16)) & 0x0000ff0000ffULL;
  x = (x | (x << 8)) & 0x00f00f00f00fULL;
  x = (x | (x << 4)) & 0x0c30c30c30c3ULL;
  return (x | (x << 2)) & 0x249249249249ULL;
}
uint64_t order(uint64_t rgb) {
  unsigned g = unsigned(rgb >> 16) & 65535;
  return spread(g) << 2 | spread(unsigned(rgb) - g + 32768) << 1 | spread(unsigned(rgb >> 32) - g + 32768);
}
template <bool encode, class Code>
void walk(int w, int h, vector<int>& ids, const vector<uint64_t>& colors, uint8_t* pixels, Code code) {
  vector<int> horizontal(colors.size(), -1), vertical(colors.size(), -1);
  for (int y = 0; y < h; y++) {
    // The decoder can emit RGB immediately and keep just one row of indices.
    int d = 0;
    for (int x = 0; x < w; x++) {
      int i = encode ? y * w + x : x, above = encode ? i - w : i;
      int l = x ? ids[i - 1] : 0, u = y ? ids[above] : 0, r = y && x + 1 < w ? ids[above + 1] : u;
      int ctx = (l == u) + 2 * (l == d) + 4 * (u == d) + 8 * (r == u) + 16 * (x & 1) + 32 * (y & 1);
      int pred = clamp(l + u - d, min(l, u), max(l, u));
      // Direct neighbors, then the last different right/bottom successor of a color.
      int cand[6] = {l, u, d, r, horizontal[l], vertical[u]};
      if constexpr (encode) {
        unsigned v = 6 + zigzag(ids[i] - pred);
        for (int k = 5; k >= 0; --k) if (ids[i] == cand[k]) v = k;
        int n = max(0, logFloor(v | 7) - 2);
        code(ctx, 4 * n + (v >> n), v & ((1u << n) - 1), n);
      } else {
        unsigned v = code(ctx, 0, 0, 0);
        ids[i] = v < 6 ? cand[v] : pred + unzigzag(v - 6);
        ck(unsigned(ids[i]) < colors.size());
        memcpy(pixels + 6 * (y * w + x), &colors[ids[i]], 6);
      }
      if (x && ids[i] != l) horizontal[l] = ids[i];
      if (y && ids[i] != u) vertical[u] = ids[i];
      d = u;
    }
  }
}
V pack(const V& raw, int w, int h, int bits) {
  ck(raw.size() == size_t(w) * h * 6);
  // Do not require adjacent duplicates. Alternating colors and narrow edge
  // tiles can have a small dictionary even when every neighbor differs.
  const unsigned pixels = unsigned(w * h);
  const unsigned limit = min(cap, min(pixels, max(256u, pixels / (bits == 8 ? 3 : 6))));
  const unsigned shift = 63 - logFloor(2 * limit - 1);
  const unsigned slots = 1u << (64 - shift);
  vector<int> hash(slots, -1), ids;
  ids.reserve(pixels);
  vector<uint64_t> colors;
  auto slot = [&](uint64_t v) {
    unsigned t = unsigned((v * 0x9e3779b97f4a7c15ULL) >> shift);
    while (hash[t] >= 0 && colors[hash[t]] != v) t = (t + 1) & (slots - 1);
    return t;
  };
  for (int i = 0; i < w * h; i++) {
    uint64_t v = 0;
    memcpy(&v, raw.data() + 6 * i, 6);
    int& id = hash[slot(v)];
    if (id < 0) {
      if (colors.size() == limit) return {};
      id = int(colors.size());
      colors.push_back(v);
    }
    ids.push_back(id);
  }
  // Convert encounter indices to palette ranks without a second hash lookup.
  vector<pair<uint64_t, int>> orderings;
  orderings.reserve(colors.size());
  for (int i = 0; i < int(colors.size()); i++) orderings.emplace_back(order(colors[i]), i);
  sort(orderings.begin(), orderings.end());
  V table;
  putLE(table, uint32_t(colors.size()), 4);
  uint64_t prev = 0;
  for (int i = 0; i < int(colors.size()); i++) {
    int id = orderings[i].second;
    hash[id] = i;
    auto v = colors[id];
    for (int j = 0; j < 3; j++) putLE(table, uint16_t((v >> (16 * j)) - (prev >> (16 * j))), bits == 8 ? 1 : 2);
    prev = v;
  }
  for (int& v : ids) v = hash[v];
  vector<int>().swap(hash);
  vector<pair<uint64_t, int>>().swap(orderings);
  vector<Counts> counts(modelCount);
  vector<uint32_t> events;
  events.reserve(ids.size());
  walk<true>(w, h, ids, colors, nullptr, [&](int ctx, unsigned s, unsigned tail, int) {
    counts[ctx][s]++;
    events.push_back((unsigned(ctx) << 26) | (s << 19) | tail);
  });
  vector<Model> models(modelCount);
  for (unsigned i = 0; i < modelCount; i++) {
    auto hist = normalize(counts[i]);
    models[i].set(hist, false);
    for (unsigned f : hist) putLE(table, f, 2);
  }
  V out{'I', 'L', 'P', '1'};
  putLE(out, w, 2);
  putLE(out, h, 2);
  putLE(out, bits, 1);
  putLE(out, 1, 1);
  putLE(out, checksum(raw), 4);
  uLongf len = compressBound(uLong(table.size()));
  out.resize(18 + len);
  ck(compress2(out.data() + 18, &len, table.data(), uLong(table.size()), 1) == Z_OK);
  out.resize(18 + len);
  memcpy(out.data() + 14, &len, 4);
  AnsWriter ans;
  for (auto p = events.rbegin(); p != events.rend(); p++) {
    unsigned s = (*p >> 19) & 127, tail = *p & 0x7ffff;
    int n = int(s / 4) - 1;
    auto& m = models[*p >> 26];
    if (n > 0) ans.put(tail, 1, n);
    ans.put(m.cdf[s], m.cdf[s + 1] - m.cdf[s], scaleBits);
  }
  append(out, ans.bytes);
  putLE(out, ans.state, 4);
  return out;
}

V unpack(const V& packet) {
  ck(packet.size() >= 22 && !memcmp(packet.data(), "ILP1", 4) && packet[9] == 1);
  int w = getLE(packet, 4, 2), h = getLE(packet, 6, 2);
  const int bits = packet[8], bytes = bits == 8 ? 1 : 2;
  checkBlockFrame(w, h, bits);
  unsigned len = getLE(packet, 14, 4);
  ck(len <= packet.size() - 22);
  V table(4 + 3 * bytes * min(cap, unsigned(w * h)) + modelCount * alphabet * 2);
  uLongf size = uLong(table.size());
  uLong used = len;
  ck(uncompress2(table.data(), &size, packet.data() + 18, &used) == Z_OK && used == len && size >= 4);
  uint32_t n = getLE(table, 0, 4);
  ck(n > 0 && n <= cap && n <= unsigned(w * h) && size == 4 + 3 * bytes * n + modelCount * alphabet * 2);
  vector<uint64_t> colors(n);
  size_t pos = 4;
  uint16_t sums[3]{};
  for (auto& c : colors)
    for (int j = 0; j < 3; j++) {
      sums[j] += uint16_t(getLE(table, pos, bytes));
      if (bits == 8) sums[j] &= 255;
      ck(sums[j] < (1u << bits));
      pos += bytes;
      c |= uint64_t(sums[j]) << (16 * j);
    }
  vector<Model> models(modelCount);
  for (auto& m : models) {
    Counts freq;
    for (auto& f : freq) {
      f = getLE(table, pos, 2);
      pos += 2;
    }
    m.set(freq, true);
  }
  AnsReader ans(packet, 18 + len);
  vector<int> ids(w);
  V raw(size_t(w) * h * 6);
  walk<false>(w, h, ids, colors, raw.data(), [&](int ctx, int, int, int) {
    auto& m = models[ctx];
    ck(m.cdf.back() == scale);
    int s = m.symbol[ans.get(scaleBits)];
    ans.advance(m.cdf[s], m.cdf[s + 1] - m.cdf[s], scaleBits);
    int n = int(s / 4) - 1;
    if (n <= 0) return unsigned(s);
    ck(n <= 19);
    unsigned tail = ans.get(n);
    ans.state >>= n;
    ans.renormalize();
    return ((4 + (s & 3)) << n) | tail;
  });
  ck(ans.state == ansFloor && ans.pos == ans.start);
  ck(checksum(raw) == getLE(packet, 10, 4));
  return raw;
}
}  // namespace palette
