// ILA1 carries a complete single-frame color stream and an independent A16 plane.
// No alpha means no envelope. Samples are straight (never premultiplied).
namespace frameAlpha {
constexpr size_t header = 14;
bool is(const V& p, const char* tag) { return p.size() >= 4 && !memcmp(p.data(), tag, 4); }

bool neural(const V& p) {
  return is(p, "N17L") || is(p, "N17B") || is(p, "N17F") ||
         is(p, "IPN1") || is(p, "IPJ1") || is(p, "IPJ2");
}

void validate(const V& color, int w, int h) {
  lossless::checkFrame(w, h, 16, 0);
  if (lossless::blockMagic(color) || is(color, "ILL1")) {
    ck(color.size() >= 12 && getLE(color, 4, 2) == unsigned(w) && getLE(color, 6, 2) == unsigned(h));
#ifndef IPL_ILB_ONLY
  } else if (isCompactHeader(color)) {
    validate(compactPacket(color, false), w, h);
#endif
  } else if (neural(color)) {
    size_t pos = 0, bytes = color.size();
    if (is(color, "IPN1") || is(color, "IPJ1") || is(color, "IPJ2")) {
      ck(w <= 3840 && h <= 2160 && color.size() >= 16 &&
         getLE(color, 4, 2) == unsigned(w) && getLE(color, 6, 2) == unsigned(h));
      pos = 12;
      bytes = getLE(color, 8, 4);
      const size_t end = pos + bytes + (is(color, "IPN1") ? 0 : 468);
      if (is(color, "IPJ2")) {
        ck(color.size() > end + 4);
        V residual(color.begin() + end, color.end() - 4);
        ck(is(residual, "ICR3") || is(residual, "ICR4"));
        validate(residual, w, h);
      } else ck(color.size() == end + 4);
      ck(::crc32(0, color.data() + 4, uInt(color.size() - 8)) == getLE(color, color.size() - 4, 4));
    } else ck(w == 3840 && h == 2160);
    ck(bytes >= 428 && bytes <= (128u << 20) &&
       (!memcmp(color.data() + pos, "N17L", 4) || !memcmp(color.data() + pos, "N17B", 4) ||
        !memcmp(color.data() + pos, "N17F", 4) ||
        (pos && (!memcmp(color.data() + pos, "N17R", 4) || !memcmp(color.data() + pos, "N17C", 4)))));
    const uint32_t z = getLE(color, pos + 4, 4), step = z >> 22;
    ck(!step || (step >= 25 && step <= 800));
    ck(bytes == 428ull + (z & ((1u << 22) - 1)) + getLE(color, pos + 8, 4));
  } else {
    // Follow the optional lossy side data to the IC3S dimensions, even on split-only paths.
    size_t pos = 0;
    auto at = [&](const char* tag, int n = 4) {
      return pos + 4 <= color.size() && !memcmp(color.data() + pos, tag, n);
    };
    const bool patch = is(color, "ICR3") || is(color, "ICR4");
    if (is(color, "ICR1") || patch) {
      // ICR3/4 use 16 classes of 20 signed luma taps. Chroma stays 128 bytes.
      pos = 12 + (patch ? 16 * 20 : 4 * 8 * 2) + 2 * 4 * 8 * 2;
      ck(color.size() >= pos && getLE(color, 4, 4) == color.size() - 12);
      if (at("IXR1") || at("IXR7") || at("IXR8")) pos += 8;
      if (at("IRU1")) pos += 8ull + getLE(color, pos + 4, 4);
      if (at("ISF", 3)) pos += 8ull + getLE(color, pos + 4, 4);
      if (at("IPG1")) pos += 8ull + getLE(color, pos + 4, 4);
      if (at("ICF1")) pos += 16ull + getLE(color, pos + 8, 4);
    }
    ck((at("IC3S") || at("IC3L")) && color.size() >= pos + 28 &&
       getLE(color, pos + 8, 2) == unsigned(w) && getLE(color, pos + 10, 2) == unsigned(h));
  }
}

// Reversible horizontal differences, stored as byte planes for DEFLATE.
// Use one bit for masks and eight bits only for exactly replicated bytes.
V pack(V color, int w, int h, const V& a) {
  if (a.empty()) return color;
  validate(color, w, h);
  const size_t n = size_t(w) * h;
  ck(a.size() == 2 * n);
  bool constant = true, binary = true, byte = true;
  for (size_t i = 0; i < a.size(); i += 2) {
    constant &= a[i] == a[0] && a[i + 1] == a[1];
    byte &= a[i] == a[i + 1];
    binary &= a[i] == 0 || a[i] == 255;
  }
  int bits = !byte ? 16 : binary ? 1 : 8;
  uint8_t mode = 2;
  V data;
  if (constant) {
    bits = 16;
    data.assign(a.begin(), a.begin() + 2);
  } else {
    data.resize((n * bits + 7) / 8);
    int last = 0;
    for (size_t i = 0; i < n; ++i) {
      int v = a[2 * i] | (a[2 * i + 1] << 8);
      if (bits == 1) {
        if (v) data[i / 8] |= uint8_t(1 << (i % 8));
      } else {
        if (i % w == 0) last = 0;
        const auto d = uint16_t(v - last);
        data[i] = uint8_t(d);
        if (bits == 16) data[n + i] = uint8_t(d >> 8);
        last = v;
      }
    }
    mode = 0;
    uLongf size = compressBound(uLong(data.size()));
    V compressed(size);
    ck(compress2(compressed.data(), &size, data.data(), uLong(data.size()), 6) == Z_OK);
    if (size < data.size()) {
      mode = 1;
      compressed.resize(size);
      data.swap(compressed);
    }
  }
  V out{'I','L','A','1'};
  out.reserve(header + color.size() + data.size() + 4);
  putLE(out, w, 2);
  putLE(out, h, 2);
  out.push_back(uint8_t(bits));
  out.push_back(mode);
  putLE(out, uint32_t(color.size()), 4);
  append(out, color);
  append(out, data);
  putLE(out, uint32_t(::crc32(0, out.data(), uInt(out.size()))), 4);
  return out;
}

// Remove the envelope in place, leaving the original color packet intact.
V split(V& packet, int& w, int& h) {
  if (!is(packet, "ILA1")) return {};
  ck(packet.size() > header + 4);
  const size_t end = packet.size() - 4;
  ck(::crc32(0, packet.data(), uInt(end)) == getLE(packet, end, 4));
  w = getLE(packet, 4, 2);
  h = getLE(packet, 6, 2);
  const int bits = packet[8], mode = packet[9];
  const size_t len = getLE(packet, 10, 4);
  ck(len < end - header && (bits == 1 || bits == 8 || bits == 16) && mode <= 2);
  V color(packet.begin() + header, packet.begin() + header + len);
  validate(color, w, h);
  const size_t n = size_t(w) * h;
  const auto* data = packet.data() + header + len;
  const size_t size = end - header - len;
  const size_t expected = (n * bits + 7) / 8;
  V decoded;
  if (mode == 1) {
    decoded.resize(expected);
    uLongf count = uLongf(expected);
    uLong used = uLong(size);
    ck(uncompress2(decoded.data(), &count, data, &used) == Z_OK && count == expected && used == size);
    data = decoded.data();
  } else {
    ck(mode == 2 ? bits == 16 && size == 2 : size == expected);
  }
  if (bits == 1 && (n % 8)) ck(!(data[n / 8] >> (n % 8)));
  V a(2 * n);
  int last = 0;
  for (size_t i = 0; i < n; ++i) {
    if (mode == 2) last = data[0] | (data[1] << 8);
    else if (bits == 1) last = ((data[i / 8] >> (i % 8)) & 1) * 65535;
    else {
      if (i % w == 0) last = 0;
      last = (last + data[i] + (bits == 16 ? data[n + i] << 8 : 0)) & 65535;
    }
    a[2 * i] = uint8_t(last);
    a[2 * i + 1] = bits == 8 ? uint8_t(last) : uint8_t(last >> 8);
  }
  packet.swap(color);
  return a;
}

V interleave(const V& rgb, const V& a) {
  ck(rgb.size() == 3 * a.size());
  V out(4 * a.size());
  for (size_t i = 0; i < a.size(); i += 2) {
    memcpy(out.data() + 4 * i, rgb.data() + 3 * i, 6);
    memcpy(out.data() + 4 * i + 6, a.data() + i, 2);
  }
  return out;
}

template<class Write>
bool command(int argc, char** argv, Write write) {
  if (argc == 7 && string(argv[1]) == "alpha-pack") {
    ck(strcmp(argv[4], argv[6]) != 0 && strcmp(argv[5], argv[6]) != 0);
    V a = lossless::readFile(argv[5]);
    ck(!a.empty());
    write(argv[6], pack(lossless::readFile(argv[4]), stoi(argv[2]), stoi(argv[3]), a));
    return true;
  }
  if (argc == 5 && string(argv[1]) == "alpha-split") {
    V color = lossless::readFile(argv[2]);
    int w, h;
    V a = split(color, w, h);
    if (a.empty()) throw runtime_error("Frame has no alpha plane");
    ck(strcmp(argv[3], argv[4]) != 0 && strcmp(argv[2], argv[3]) != 0 && strcmp(argv[2], argv[4]) != 0);
    write(argv[3], color);
    write(argv[4], a);
    return true;
  }
  return false;
}
}  // namespace frameAlpha
