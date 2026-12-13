// IPG2 uses the same raster order and seeded CRC as progressive.py.
constexpr int tileW = 3840, tileH = 2160;
uint32_t tileCrc(const V& packet, unsigned index, const V& tile) {
  return crc32(crc32(index, packet.data(), 16), tile.data(), uInt(tile.size()));
}

V encodeTiles(const IplImage& image, int preset, const wstring& api, bool whole = false) {
  V out{'I', 'P', 'G', '2'};
  int w = image.width, h = image.height;
  putLE(out, w, 4);
  putLE(out, h, 4);
  putLE(out, image.alpha.empty() ? 1 : 3, 4);
  vector<Job> tiles;
  const int dx = whole ? w : tileW, dy = whole ? h : tileH;
  for (int y = 0; y < h; y += dy)
    for (int x = 0; x < w; x += dx) {
      tiles.push_back({{x, y, min(w - x, dx), min(h - y, dy)}, 0});
    }
  // Keep more rows in each entropy model and distribute independent tiles.
  runJobs(
      tiles, image.sx && (preset == 1 || preset == 4) ? 3 : 1,
      [&](Job& job) {
        const auto [x, y, tw, th] = job.rect;
        auto& tile = job.bitstream;
        if (image.sx) {
          tile = {'I', 'L', 'J', uint8_t(whole ? '2' : '1')};
          putLE(tile, tw, 2);
          putLE(tile, th, 2);
          int layout = preset == 1 || preset == 4 ? preset | 0x80 : preset;
          if (whole && preset == 4) layout = 0x94;
          tile.insert(tile.end(), {8, uint8_t(image.sx), uint8_t(image.sy), uint8_t(layout)});
          lossless::jpeg::Source src[3];
          for (int c = 0; c < 3; ++c) {
            auto& plane = image.jpeg[c];
            for (auto q : plane.quant) putLE(tile, q, 2);
            src[c] = {plane.rows.data() + y / 8 / (c ? image.sy : 1), x / 8 / (c ? image.sx : 1)};
          }
          lossless::jpeg::process<true>(tile, whole ? 30 : 16, src, image.rgb.data() + (size_t(y) * w + x) * 3,
                                        w * 3, image.jpegReady);
          if (tile.size() > size_t(tw) * th * 3 + lossless::raster::header || tw * th < 4096) {
            V raw(tw * th * 6);
            for (int i = 0; i < th; ++i) {
              auto row = image.rgb.data() + (size_t(y + i) * w + x) * 3;
              for (int j = 0; j < tw * 3; ++j) raw[2 * (i * tw * 3 + j)] = row[j];
            }
            tile = lossless::raster::choose(move(tile), raw, tw, th, 8, true);
          }
        } else {
          IplImage part{tw, th, image.bits};
          auto crop = [&](const V& src, V& dst, int b) {
            if (src.empty()) return;
            dst.resize(tw * th * b);
            for (int i = 0; i < th; ++i)
              memcpy(dst.data() + i * tw * b, src.data() + (size_t(y + i) * w + x) * b, tw * b);
          };
          crop(image.rgb, part.rgb, 6);
          crop(image.alpha, part.alpha, 2);
          tile = encode(part, preset, api == L"auto" ? L"cpu" : api);
        }
      },
      0, int(tiles.size()));
  if (tiles.size() == 1) return move(tiles[0].bitstream);
  unsigned index = 0;
  for (const auto& job : tiles) {
    const auto& tile = job.bitstream;
    putLE(out, uint32_t(tile.size()), 4);
    putLE(out, tileCrc(out, index++, tile), 4);
    append(out, tile);
  }
  return out;
}

IplImage decodeTiles(V& packet) {
  if (memcmp(packet.data(), "IPG2", 4)) {
    IplImage image;
    image.alpha = frameAlpha::split(packet, image.width, image.height);
    ck(lossless::blockMagic(packet));
    image.width = getLE(packet, 4, 2);
    image.height = getLE(packet, 6, 2);
    image.bits = lossless::blockDepth(packet);
    image.rgb = lossless::unpackBlocks(packet, 16);
    return image;
  }
  int w = getLE(packet, 4, 4), h = getLE(packet, 8, 4), flags = getLE(packet, 12, 4);
  ck(w > 0 && h > 0 && w <= 262144 && h <= 262144 && (flags == 1 || flags == 3));
  IplImage image{w, h};
  unsigned index = 0;
  size_t pos = 16;
  for (int y = 0; y < h; y += tileH)
    for (int x = 0; x < w; x += tileW) {
      int tw = min(w - x, tileW), th = min(h - y, tileH);
      size_t len = getLE(packet, pos, 4);
      auto crc = getLE(packet, pos + 4, 4);
      pos += 8;
      ck(len >= 12 && len <= (256u << 20) && len <= packet.size() - pos);
      V tile(packet.begin() + pos, packet.begin() + pos + len);
      pos += len;
      ck(tileCrc(packet, index, tile) == crc && memcmp(tile.data(), "IPG2", 4));
      ck(getLE(tile, 4, 2) == unsigned(tw) && getLE(tile, 6, 2) == unsigned(th));
      auto part = decodeTiles(tile);
      ck((flags == 3) == !part.alpha.empty());
      if (!index++) {
        image.bits = part.bits;
        image.rgb.resize(size_t(w) * h * 6);
        if (flags == 3) image.alpha.resize(size_t(w) * h * 2);
      }
      ck(part.bits == image.bits);
      for (int i = 0; i < th; ++i) {
        size_t start = size_t(y + i) * w + x;
        memcpy(image.rgb.data() + start * 6, part.rgb.data() + i * tw * 6, tw * 6);
        if (flags == 3) memcpy(image.alpha.data() + start * 2, part.alpha.data() + i * tw * 2, tw * 2);
      }
    }
  ck(pos == packet.size());
  return image;
}
