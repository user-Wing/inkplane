using V = vector<uint8_t>;
using I = int64_t;
void ck(bool valid) {
  if (!valid) throw runtime_error("invalid lossless data or arguments");
}
void putLE(V& v, uint32_t a, int n) {
  while (n--) {
    v.push_back(uint8_t(a));
    a >>= 8;
  }
}
uint32_t getLE(const V& v, size_t offset, int n) {
  uint32_t val = 0;
  while (n--) val = (val << 8) | v.at(offset + n);
  return val;
}
void append(V& out, const V& data) { out.insert(out.end(), data.begin(), data.end()); }
#include "image_jobs.inc"
#define IPL_ILB_ONLY
#include "lossless.inc"
#include "lossless_blocks.inc"
#include "frame_alpha.inc"
