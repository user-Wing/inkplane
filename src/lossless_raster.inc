// ILR1 caps a tile at its packed sample size plus a 14-byte header.
// Flags: 1 = median-edge residuals + zlib, 2 = replicated bytes in a 16-bit input.
namespace raster {
constexpr size_t header = 14;
size_t packedSize(size_t count, int bits) { return (count * bits + 7) / 8; }

template<bool decode>
void filter(V& data, int w, int h) {
  vector<int> above(3 * w);
  for (int y = 0; y < h; ++y) {
    int left[3]{}, corner[3]{};
    for (int x = 0; x < 3 * w; x += 3) {
      auto* p = data.data() + 3 * w * y + x;
      if constexpr (!decode) {
        p[0] -= p[1];
        p[2] -= p[1];
      }
      for (int c = 0; c < 3; ++c) {
        const int l = left[c], t = above[x + c];
        const int pred = l + t - clamp(corner[c], min(l, t), max(l, t));
        corner[c] = t;
        if constexpr (decode) p[c] += pred;
        left[c] = above[x + c] = p[c];
        if constexpr (!decode) p[c] -= pred;
      }
      if constexpr (decode) {
        p[0] += p[1];
        p[2] += p[1];
      }
    }
  }
}

V choose(V best, const V& raw, int w, int h, int bits, bool thorough) {
  const size_t count = raw.size() / 2;
  const auto* samples = reinterpret_cast<const uint16_t*>(raw.data());
  int flags = 0;
  if (bits == 16 && best.size() > count / 2) {
    size_t i = 0;
    while (i < count && raw[2*i] == raw[2*i+1]) ++i;
    if (i == count) flags = 2;
  }
  const int depth = flags ? 8 : bits;
  const size_t size = packedSize(count, depth);
  const bool predict = depth == 8 && thorough && (w * h < 1048576 || best.size() > size * 4 / 5);
  if (!predict && best.size() <= header + size) return best;

  V data(depth == 16 ? 0 : size);
  if (depth == 8) {
    for (size_t i = 0; i < count; ++i) data[i] = uint8_t(samples[i]);
    if (predict) {
      filter<false>(data, w, h);
      uLongf n = uLongf(min(size, best.size()));
      V deflated(n);
      int status = compress2(deflated.data(), &n, data.data(), uLong(size), 3);
      ck(status == Z_OK || status == Z_BUF_ERROR);
      if (status == Z_OK && n < size && header + n < best.size()) {
        deflated.resize(n);
        data.swap(deflated);
        flags |= 1;
      } else if (header + size >= best.size()) return best;
      else for (size_t i = 0; i < count; ++i) data[i] = uint8_t(samples[i]);
    }
  } else if (depth == 16) data = raw;
  else {
    unsigned acc = 0, used = 0;
    size_t pos = 0;
    for (size_t i = 0; i < count; ++i) {
      acc |= unsigned(samples[i]) << used;
      used += 10;
      while (used >= 8) {
        data[pos++] = uint8_t(acc);
        acc >>= 8;
        used -= 8;
      }
    }
    if (used) data[pos] = uint8_t(acc);
  }
  V packet{'I','L','R','1'};
  packet.reserve(header + data.size());
  putLE(packet, w, 2);
  putLE(packet, h, 2);
  packet.push_back(uint8_t(bits));
  packet.push_back(uint8_t(flags));
  putLE(packet, checksum(raw), 4);
  append(packet, data);
  return packet;
}

V unpack(const V& packet) {
  ck(packet.size() > header);
  const int w = getLE(packet, 4, 2), h = getLE(packet, 6, 2);
  const int bits = packet[8], flags = packet[9];
  checkBlockFrame(w, h, bits);
  ck(flags == 0 || (bits == 8 && flags == 1) || (bits == 16 && (flags == 2 || flags == 3)));
  const size_t count = 3 * size_t(w) * h, bytes = packet.size() - header;
  const int depth = flags & 2 ? 8 : bits;
  const auto* data = packet.data() + header;
  V filtered;
  if (flags & 1) {
    uLongf n = uLongf(count);
    uLong used = uLong(bytes);
    filtered.resize(n);
    ck(uncompress2(filtered.data(), &n, data, &used) == Z_OK && n == count && used == bytes);
    filter<true>(filtered, w, h);
    data = filtered.data();
  } else ck(bytes == packedSize(count, depth));
  V raw(2 * count);
  auto* samples = reinterpret_cast<uint16_t*>(raw.data());
  if (depth == 8) {
    for (size_t i = 0; i < count; ++i) samples[i] = uint16_t(data[i] * (flags & 2 ? 257 : 1));
  } else if (depth == 16) memcpy(raw.data(), data, raw.size());
  else {
    for (size_t i = 0; i < count; ++i) {
      const size_t at = i * 10 / 8;
      samples[i] = uint16_t(((data[at] | (data[at + 1] << 8)) >> (i * 10 % 8)) & 1023);
    }
    if (count % 4) ck(!(data[bytes - 1] >> (count * 10 % 8)));
  }
  ck(checksum(raw) == getLE(packet, 10, 4));
  return raw;
}
}  // namespace raster
