// Minimal Vulkan compute test: isolates the Vulkan plumbing (descriptors, barriers,
// buffers, dispatch, built-in thread ids) from the convt/gemm kernels.
//
// The kernel writes its own thread index, so the expected output is known exactly and
// a mismatch points at the built-in mapping rather than at the arithmetic.
#include "vk_ctx.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ipl;

int main(int argc, char** argv) {
  const int mode = (argc > 1) ? atoi(argv[1]) : 0;
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::fprintf(stderr, "[probe] start mode=%d\n", mode);

  Context ctx;
  if (!ctx.create(true)) return 1;
  std::fprintf(stderr, "[probe] context created\n");
  if (!ctx.create_set_layout()) return 1;
  std::fprintf(stderr, "[probe] set layout created\n");

  const uint32_t N = 256;
  const VkDeviceSize bytes = N * 4;

  VkBuf in_dev, in_stg, out_dev, out_stg, ubo;
  std::fprintf(stderr, "[probe] creating buffers...\n");
  if (!ctx.create_buffer(bytes, Mem::DeviceLocal, in_dev)) return 2;
  if (!ctx.create_buffer(bytes, Mem::HostVisible, in_stg)) return 2;
  if (!ctx.create_buffer(bytes, Mem::DeviceLocal, out_dev)) return 2;
  if (!ctx.create_buffer(bytes, Mem::HostVisible, out_stg)) return 2;
  if (!ctx.create_uniform_buffer(64, ubo)) return 2;
  std::fprintf(stderr, "[probe] buffers created\n");

  std::vector<float> src(N), dst(N, -1.0f);
  for (uint32_t i = 0; i < N; ++i) src[i] = (float)i + 0.5f;
  ctx.upload(in_stg, src.data(), bytes);

  uint32_t p[4] = {N, 0, 0, 0};
  ctx.upload(ubo, p, sizeof(p));

  VkDescriptorSet set = ctx.alloc_set();
  std::fprintf(stderr, "[probe] descriptor set allocated\n");
  ctx.write_set(set, in_dev, in_dev, out_dev, ubo);
  std::fprintf(stderr, "[probe] descriptor set written\n");

  VkPipeline pipe = VK_NULL_HANDLE;
  if (!ctx.create_pipeline("spv/probe_copy.spv", pipe, "main")) {
    std::fprintf(stderr, "cannot create pipeline from spv/probe_copy.spv\n");
    return 3;
  }
  std::printf("pipeline created\n");
  std::fflush(stdout);

  ctx.record_uploads({{in_dev.buf, in_stg.buf, bytes}});
  if (!ctx.submit_and_wait(nullptr)) return 4;

  const uint32_t gx = (N + 63) / 64;
  std::printf("dispatch: %u groups x 64 threads = %u threads (N=%u)\n", gx, gx * 64, N);
  ctx.record_frame(pipe, set, gx, 1, 1, {{out_stg.buf, out_dev.buf, bytes}}, ubo.buf);
  if (!ctx.submit_and_wait(nullptr)) return 5;

  ctx.download(out_stg, dst.data(), bytes);

  // How many elements actually differ from the initial fill value (-1)?
  uint32_t written = 0, first_written = 0xFFFFFFFF, last_written = 0;
  for (uint32_t i = 0; i < N; ++i) {
    if (dst[i] != -1.0f) {
      ++written;
      if (first_written == 0xFFFFFFFF) first_written = i;
      last_written = i;
    }
  }
  std::printf("non-(-1) elements: %u  range=[%u..%u]\n", written, first_written, last_written);

  int bad = 0;
  for (uint32_t i = 0; i < N; ++i) {
    float want;
    if (mode == 1 || mode == 2) {
      want = (float)i + 1000.0f;
    } else if (mode == 3) {
      want = (float)N;  // the UBO holds p_n = N
    } else if (mode == 4) {
      want = src[i];  // pass the input through unchanged
    } else {
      want = src[i] * 2.0f + 1.0f;
    }
    if (dst[i] != want) {
      if (bad < 8)
        std::printf("  MISMATCH i=%u got=%.6f want=%.6f\n", i, dst[i], want);
      ++bad;
    }
  }
  std::printf("copy kernel mode=%d: %u/%u mismatches -> %s\n", mode, bad, N,
              bad ? "FAIL" : "PASS");
  ctx.destroy();
  return bad ? 10 : 0;
}
