// Vulkan benchmark: the standalone counterpart of IPL17-d3d12/src/bench_convt.cpp and
// IPL17-d3d12/src/bench_gemm.cpp.
//
// The CPU reference checks below are copied VERBATIM from the D3D12 benchmarks, so the
// "maxerr" numbers printed here are directly comparable with the D3D12 numbers, and the
// GFLOP/s numbers are computed with the same formula and the same dispatch geometry.
//
// Usage:
//   bench_vulkan.exe [--convt] [--gemm] [--spv <dir>] [--json <path>]
//                    [--cin N --cout N --h N --w N --k N --reps N]
//                    [--m N --n N --kk N]
#include "vk_ctx.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

using namespace ipl;

struct ConvCtx {
  uint32_t p_cin, p_cout, p_h, p_w, p_oh, p_ow, p_kh, p_kw, p_stride, p_pad_h, p_pad_w,
      p_oc_groups, p_pad1;
};

static std::string g_spv_dir = "spv";

static bool file_exists(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
}

// Resolve "spv/convt_default.spv" relative to the executable's directory first, then the
// current directory, so the benchmark can be launched from anywhere.
static std::string resolve_spv(const std::string& name) {
  wchar_t wpath[MAX_PATH]{};
  GetModuleFileNameW(nullptr, wpath, MAX_PATH);
  char dir[MAX_PATH]{};
  WideCharToMultiByte(CP_UTF8, 0, wpath, -1, dir, sizeof(dir), nullptr, nullptr);
  std::string d(dir);
  const size_t p = d.find_last_of("\\/");
  if (p != std::string::npos) d = d.substr(0, p);

  const std::string candidates[] = {
      d + "\\" + g_spv_dir + "\\" + name,
      g_spv_dir + "\\" + name,
      d + "\\" + name,
      name};
  for (const std::string& c : candidates) {
    if (file_exists(c)) return c;
  }
  return candidates[0];
}

// ---------------------------------------------------------------------------
// convT
// ---------------------------------------------------------------------------

static int run_convt(Context& ctx, uint32_t cin, uint32_t cout, uint32_t h, uint32_t w,
                      uint32_t kh, uint32_t kw, uint32_t stride, uint32_t pad, int reps,
                      const std::string& json_path) {
  const uint32_t oh = h * stride, ow = w * stride;
  const uint32_t oc_groups = (cout + 3) / 4;

  const VkDeviceSize in_b = (VkDeviceSize)cin * h * w * 4;
  const VkDeviceSize wt_b = (VkDeviceSize)cout * cin * kh * kw * 4;
  const VkDeviceSize out_b = (VkDeviceSize)cout * oh * ow * 4;

  VkBuf bin, bwt, bout, up_in, up_wt, up_out;
  if (!ctx.create_buffer(in_b, Mem::DeviceLocal, bin)) return 2;
  if (!ctx.create_buffer(wt_b, Mem::DeviceLocal, bwt)) return 2;
  if (!ctx.create_buffer(out_b, Mem::DeviceLocal, bout)) return 2;
  if (!ctx.create_buffer(in_b, Mem::HostVisible, up_in)) return 2;
  if (!ctx.create_buffer(wt_b, Mem::HostVisible, up_wt)) return 2;
  if (!ctx.create_buffer(out_b, Mem::HostVisible, up_out)) return 2;

  std::vector<float> hin((size_t)cin * h * w), hwt((size_t)cout * cin * kh * kw);
  for (size_t i = 0; i < hin.size(); ++i) hin[i] = (float)((int)(i * 31 % 17) - 8) / 17.0f;
  for (size_t i = 0; i < hwt.size(); ++i) hwt[i] = (float)((int)(i * 19 % 13) - 6) / 13.0f;
  ctx.upload(up_in, hin.data(), in_b);
  ctx.upload(up_wt, hwt.data(), wt_b);

  // Constant buffer (uniform buffer in Vulkan; root-slot b0 in D3D12).
  VkBuf ubo;
  if (!ctx.create_uniform_buffer(64, ubo)) return 2;
  ConvCtx c{cin, cout, h, w, oh, ow, kh, kw, stride, pad, pad, oc_groups, 0};
  ctx.upload(ubo, &c, sizeof(c));

  VkDescriptorSet set = ctx.alloc_set();
  ctx.write_set(set, bin, bwt, bout, ubo);

  struct Variant {
    const char* name;
    const char* file;
    const char* entry;
  };
  const Variant variants[] = {
      {"default", "convt_default.spv", "conv_transpose2d"},
      {"det", "convt_det.spv", "conv_transpose2d"},
      {"detfix", "convt_detfix.spv", "conv_transpose2d"},
      {"fix", "convt_fix.spv", "conv_transpose2d"},
  };

  // Upload the inputs once (outside the timed region), then time dispatch + output
  // copy + fence wait -- exactly what the D3D12 benchmark times.
  const std::vector<Context::Copy> uploads = {
      {bin.buf, up_in.buf, in_b}, {bwt.buf, up_wt.buf, wt_b}};
  ctx.record_uploads(uploads);
  if (!ctx.submit_and_wait(nullptr)) return 5;

  const double macs = (double)cout * oh * ow * cin;
  const double flops = 2.0 * macs;

  std::vector<float> hout((size_t)cout * oh * ow);
  bool json_first = true;
  FILE* jf = json_path.empty() ? nullptr : std::fopen(json_path.c_str(), "w");
  if (jf && !json_first) std::fprintf(jf, ",\n");

  for (const Variant& v : variants) {
    VkPipeline pipe = VK_NULL_HANDLE;
    const std::string spv = resolve_spv(v.file);
    if (!ctx.create_pipeline(spv, pipe, v.entry)) {
      std::printf("convT %-8s : SKIPPED (no %s)\n", v.name, spv.c_str());
      continue;
    }
    // Same dispatch geometry as the D3D12 benchmark: (ow+15)/16 x (oh+3)/4 x oc_groups.
    const uint32_t gx = (ow + 15) / 16, gy = (oh + 3) / 4, gz = oc_groups;
    const std::vector<Context::Copy> downloads = {{up_out.buf, bout.buf, out_b}};
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
      ctx.record_frame(pipe, set, gx, gy, gz, downloads, ubo.buf);
      double ms = 0.0;
      if (!ctx.submit_and_wait(&ms)) return 6;
      best = std::min(best, ms);
    }
    ctx.download(up_out, hout.data(), out_b);

    // ---- CPU reference, copied verbatim from bench_convt.cpp ---------------
    double worst = 0.0;
    for (uint32_t oc = 0; oc < cout; oc += 7) {
      for (uint32_t oy = 0; oy < std::min(oh, 6u); ++oy) {
        for (uint32_t ox = 0; ox < std::min(ow, 6u); ++ox) {
          double s = 0.0;
          for (uint32_t ky = 0; ky < kh; ++ky) {
            const int iy = ((int)oy + (int)pad - (int)ky);
            if (iy < 0 || iy % (int)stride) continue;
            for (uint32_t kx = 0; kx < kw; ++kx) {
              const int ix = ((int)ox + (int)pad - (int)kx);
              if (ix < 0 || ix % (int)stride) continue;
              for (uint32_t ic = 0; ic < cin; ++ic) {
                s += (double)hin[(ic * h + (uint32_t)(iy / (int)stride)) * w +
                                 (uint32_t)(ix / (int)stride)] *
                     (double)hwt[((ic * cout + oc) * kh + ky) * kw + kx];
              }
            }
          }
          worst = std::max(worst, std::fabs(s - (double)hout[(oc * oh + oy) * ow + ox]));
        }
      }
    }
    std::printf("convT %ux%u x %u->%u k%ux%u s%u [%-7s]: %.3f ms  %.1f GFLOP/s  maxerr=%.3e\n",
                oh, ow, cin, cout, kh, kw, stride, v.name, best, flops / best / 1e6, worst);
    if (jf) {
      std::fprintf(jf,
                   "{\"kernel\":\"convt\",\"variant\":\"%s\",\"adapter\":\"%s\",\"cin\":%u,"
                   "\"cout\":%u,\"h\":%u,\"w\":%u,\"kh\":%u,\"kw\":%u,\"stride\":%u,"
                   "\"ms\":%.4f,\"gflops\":%.2f,\"maxerr\":%.6e}",
                   v.name, ctx.device_name.c_str(), cin, cout, h, w, kh, kw, stride, best,
                   flops / best / 1e6, worst);
    }
    ctx.api.DestroyPipeline(ctx.device, pipe, nullptr);
  }
  if (jf) {
    std::fprintf(jf, "\n");
    std::fclose(jf);
  }

  ctx.destroy_buffer(bin);
  ctx.destroy_buffer(bwt);
  ctx.destroy_buffer(bout);
  ctx.destroy_buffer(up_in);
  ctx.destroy_buffer(up_wt);
  ctx.destroy_buffer(up_out);
  ctx.destroy_buffer(ubo);
  return 0;
}

// ---------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------

static int run_gemm(Context& ctx, int M, int N, int K, int reps, const std::string& json_path) {
  const VkDeviceSize a_bytes = (VkDeviceSize)M * K * 4, b_bytes = (VkDeviceSize)N * K * 4,
                      c_bytes = (VkDeviceSize)M * N * 4;
  VkBuf a, b, c, au, bu, cu, ubo;
  if (!ctx.create_buffer(a_bytes, Mem::DeviceLocal, a)) return 2;
  if (!ctx.create_buffer(b_bytes, Mem::DeviceLocal, b)) return 2;
  if (!ctx.create_buffer(c_bytes, Mem::DeviceLocal, c)) return 2;
  if (!ctx.create_buffer(a_bytes, Mem::HostVisible, au)) return 2;
  if (!ctx.create_buffer(b_bytes, Mem::HostVisible, bu)) return 2;
  if (!ctx.create_buffer(c_bytes, Mem::HostVisible, cu)) return 2;
  if (!ctx.create_uniform_buffer(64, ubo)) return 2;

  std::vector<float> ha((size_t)M * K), hb((size_t)N * K), ref((size_t)M * N, 0.0f);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = (float)((int)(i * 37 % 19) - 9) / 19.0f;
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = (float)((int)(i * 53 % 23) - 11) / 23.0f;
  ctx.upload(au, ha.data(), a_bytes);
  ctx.upload(bu, hb.data(), b_bytes);

  uint32_t dims[4] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0};
  ctx.upload(ubo, dims, sizeof(dims));

  VkDescriptorSet set = ctx.alloc_set();
  ctx.write_set(set, a, b, c, ubo);

  const std::vector<Context::Copy> uploads = {
      {a.buf, au.buf, a_bytes}, {b.buf, bu.buf, b_bytes}};
  ctx.record_uploads(uploads);
  if (!ctx.submit_and_wait(nullptr)) return 5;

  struct Variant {
    const char* name;
    const char* file;
    const char* entry;
  };
  const Variant variants[] = {
      {"naive/default", "gemm_naive_default.spv", "gemm_naive"},
      {"naive/det", "gemm_naive_det.spv", "gemm_naive"},
      {"tiled/default", "gemm_tiled_default.spv", "gemm_tiled"},
      {"tiled/det", "gemm_tiled_det.spv", "gemm_tiled"},
  };

  const double flops = 2.0 * M * N * K;
  std::printf("GEMM %dx%dx%d (%.3f GFLOP)\n", M, N, K, flops / 1e9);
  bool wrote_json = false;
  FILE* jf = json_path.empty() ? nullptr : std::fopen(json_path.c_str(), "w");

  for (const Variant& v : variants) {
    VkPipeline pipe = VK_NULL_HANDLE;
    const std::string spv = resolve_spv(v.file);
    if (!ctx.create_pipeline(spv, pipe, v.entry)) {
      std::printf("  %-14s: SKIPPED (no %s)\n", v.name, spv.c_str());
      continue;
    }
    const uint32_t gx = (N + 15) / 16, gy = (M + 15) / 16;
    const std::vector<Context::Copy> downloads = {{cu.buf, c.buf, c_bytes}};
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
      ctx.record_frame(pipe, set, gx, gy, 1, downloads, ubo.buf);
      double ms = 0.0;
      if (!ctx.submit_and_wait(&ms)) return 6;
      best = std::min(best, ms);
    }
    ctx.download(cu, ref.data(), c_bytes);

    // ---- CPU reference, copied verbatim from bench_gemm.cpp ----------------
    double maxerr = 0.0;
    for (int i = 0; i < std::min(8, M); ++i) {
      for (int j = 0; j < std::min(8, N); ++j) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += (double)ha[(size_t)i * K + k] * hb[(size_t)j * K + k];
        maxerr = std::max(maxerr, std::fabs(s - (double)ref[(size_t)i * N + j]));
      }
    }
    std::printf("  %-14s: %8.3f ms  %8.1f GFLOP/s  maxerr=%.3e\n", v.name, best,
                flops / best / 1e6, maxerr);
    if (jf) {
      std::fprintf(jf,
                   "%s{\"kernel\":\"gemm\",\"variant\":\"%s\",\"adapter\":\"%s\",\"M\":%d,"
                   "\"N\":%d,\"K\":%d,\"ms\":%.4f,\"gflops\":%.2f,\"maxerr\":%.6e}",
                   wrote_json ? ",\n" : "", v.name, ctx.device_name.c_str(), M, N, K, best,
                   flops / best / 1e6, maxerr);
      wrote_json = true;
    }
    ctx.api.DestroyPipeline(ctx.device, pipe, nullptr);
  }
  if (jf) {
    std::fprintf(jf, "\n");
    std::fclose(jf);
  }

  ctx.destroy_buffer(a);
  ctx.destroy_buffer(b);
  ctx.destroy_buffer(c);
  ctx.destroy_buffer(au);
  ctx.destroy_buffer(bu);
  ctx.destroy_buffer(cu);
  ctx.destroy_buffer(ubo);
  return 0;
}

int wmain(int argc, wchar_t** argv) {
  uint32_t cin = 320, cout = 384, h = 144, w = 240, kh = 2, kw = 2, stride = 2, pad = 0;
  int M = 4096, N = 320, K = 5120, reps = 3;
  bool do_convt = true, do_gemm = true;
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    char buf[1024]{};
    WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, buf, sizeof(buf), nullptr, nullptr);
    std::string a = buf;
    if (a == "--json" && i + 1 < argc) {
      WideCharToMultiByte(CP_UTF8, 0, argv[++i], -1, buf, sizeof(buf), nullptr, nullptr);
      json_path = buf;
    } else if (a == "--spv" && i + 1 < argc) {
      WideCharToMultiByte(CP_UTF8, 0, argv[++i], -1, buf, sizeof(buf), nullptr, nullptr);
      g_spv_dir = buf;
    } else if (a == "--convt") {
      do_convt = true;
      do_gemm = false;
    } else if (a == "--gemm") {
      do_convt = false;
      do_gemm = true;
    } else if (a == "--cin" && i + 1 < argc) cin = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--cout" && i + 1 < argc) cout = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--h" && i + 1 < argc) h = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--w" && i + 1 < argc) w = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--k" && i + 1 < argc) { kh = kw = (uint32_t)wcstoul(argv[++i], nullptr, 10); }
    else if (a == "--stride" && i + 1 < argc) stride = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--reps" && i + 1 < argc) reps = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--m" && i + 1 < argc) M = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--n" && i + 1 < argc) N = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--kk" && i + 1 < argc) K = (int)wcstol(argv[++i], nullptr, 10);
  }

  Context ctx;
  if (!ctx.create(true)) return 1;
  if (!ctx.create_set_layout()) return 1;

  int rc = 0;
  if (do_convt)
    rc |= run_convt(ctx, cin, cout, h, w, kh, kw, stride, pad, reps, json_path);
  if (do_gemm) {
    const std::string saved = json_path;
    run_gemm(ctx, M, N, K, reps, saved.empty() ? saved : (saved + ".gemm.json"));
  }

  ctx.destroy();
  return rc;
}
