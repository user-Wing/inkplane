// Cross-device bit-exactness harness: D3D12 vs Vulkan vs CPU.
//
// This is the deliverable of the whole exercise. It runs the SAME kernel on both GPU
// backends, on identical inputs, and reports:
//
//   {CPU, D3D12, Vulkan} x {default, deterministic}
//       -> max abs diff vs CPU reference, and GFLOP/s
//
// Both backends are compiled from the SAME shared shader source
// (vulkan/shaders/convt.hlsl and vulkan/shaders/gemm.hlsl), so the only difference
// between them is the API (D3D12/DXBC vs Vulkan/SPIR-V) and the compiler
// (fxc vs dxc). The "deterministic" variant additionally forbids FMA contraction
// (`precise`), which removes the one remaining source of divergence.
//
// The D3D12 side reuses IPL17-d3d12/src/d3d12_ctx.h (read-only include; nothing outside
// vulkan/ is modified).
#include "d3d12_ctx.h"
#include "shared_kernels.h"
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

namespace {

std::string g_spv_dir = "spv";

bool file_exists(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
}

std::string resolve_spv(const std::string& name) {
  wchar_t wpath[MAX_PATH]{};
  GetModuleFileNameW(nullptr, wpath, MAX_PATH);
  char cdir[MAX_PATH]{};
  WideCharToMultiByte(CP_UTF8, 0, wpath, -1, cdir, sizeof(cdir), nullptr, nullptr);
  std::string dir(cdir);
  const size_t p = dir.find_last_of("\\/");
  if (p != std::string::npos) dir = dir.substr(0, p);
  const std::string cands[] = {dir + "\\" + g_spv_dir + "\\" + name,
                               g_spv_dir + "\\" + name, dir + "\\" + name, name};
  for (const std::string& c : cands)
    if (file_exists(c)) return c;
  return cands[0];
}

// Bit comparison of two float arrays.
struct BitDiff {
  double max_abs = 0.0;
  uint64_t n_diff = 0;      // number of elements whose bit patterns differ
  uint64_t n_total = 0;
  uint64_t n_nan = 0;       // elements that are NaN in either array
};

uint32_t f2b(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

BitDiff compare(const std::vector<float>& a, const std::vector<float>& b) {
  BitDiff d;
  d.n_total = std::min(a.size(), b.size());
  for (size_t i = 0; i < d.n_total; ++i) {
    if (std::isnan(a[i]) || std::isnan(b[i])) {
      ++d.n_nan;
      continue;
    }
    d.max_abs = std::max(d.max_abs, (double)std::fabs((double)a[i] - (double)b[i]));
    if (f2b(a[i]) != f2b(b[i])) ++d.n_diff;
  }
  return d;
}

// -------------------------------------------------------------------------
// D3D12 runner
// -------------------------------------------------------------------------

struct ConvCtx {
  uint32_t p_cin, p_cout, p_h, p_w, p_oh, p_ow, p_kh, p_kw, p_stride, p_pad_h, p_pad_w,
      p_oc_groups, p_pad1;
};

// Runs the D3D12 convt kernel; returns the output and the best wall time (ms).
bool d3d_convt(Device& d, const void* code, size_t len, uint32_t cin, uint32_t cout,
               uint32_t h, uint32_t w, uint32_t kh, uint32_t kw, uint32_t stride,
               uint32_t pad, const std::vector<float>& hin, const std::vector<float>& hwt,
               std::vector<float>& hout, double& best_ms) {
  const uint32_t oh = h * stride, ow = w * stride;
  const uint32_t oc_groups = (cout + 3) / 4;
  const UINT64 in_b = (UINT64)cin * h * w * 4;
  const UINT64 wt_b = (UINT64)cout * cin * kh * kw * 4;
  const UINT64 out_b = (UINT64)cout * oh * ow * 4;

  Buffer bin, bwt, bout, up_in, up_wt, up_out;
  if (!d.create_buffer(in_b, Heap::Default, bin)) return false;
  if (!d.create_buffer(wt_b, Heap::Default, bwt)) return false;
  if (!d.create_buffer(out_b, Heap::Default, bout)) return false;
  if (!d.create_buffer(in_b, Heap::Upload, up_in)) return false;
  if (!d.create_buffer(wt_b, Heap::Upload, up_wt)) return false;
  if (!d.create_buffer(out_b, Heap::Readback, up_out)) return false;
  d.upload(up_in, hin.data(), in_b);
  d.upload(up_wt, hwt.data(), wt_b);

  if (!make_root_signature(d, 2, 1, 12)) return false;
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 3;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ComPtr<ID3D12DescriptorHeap> heap;
  if (FAILED(d.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return false;
  const UINT inc = d.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE c0 = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_GPU_DESCRIPTOR_HANDLE g0 = heap->GetGPUDescriptorHandleForHeapStart();
  create_typed_srv(d.dev.Get(), bin.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(in_b / 4), c0);
  create_typed_srv(d.dev.Get(), bwt.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(wt_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + inc});
  create_typed_uav(d.dev.Get(), bout.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(out_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 2 * inc});

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = d.root.Get();
  pd.CS.pShaderBytecode = code;
  pd.CS.BytecodeLength = len;
  ComPtr<ID3D12PipelineState> pso;
  if (FAILED(d.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
    std::fprintf(stderr, "[d3d12] PSO failed\n");
    return false;
  }

  D3D12_RESOURCE_BARRIER bars[3]{};
  d.reset_and_open();
  d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
  for (int i = 0; i < 2; ++i) {
    bars[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bars[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    bars[i].Transition.pResource = (i == 0 ? bin.res.Get() : bwt.res.Get());
    bars[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    bars[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
  }
  bars[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  bars[2].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  bars[2].Transition.pResource = bout.res.Get();
  bars[2].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
  bars[2].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  d.list->ResourceBarrier(3, bars);
  d.list->CopyBufferRegion(bin.res.Get(), 0, up_in.res.Get(), 0, in_b);
  d.list->CopyBufferRegion(bwt.res.Get(), 0, up_wt.res.Get(), 0, wt_b);
  for (int i = 0; i < 2; ++i) {
    bars[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bars[i].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  }
  d.list->ResourceBarrier(2, bars);
  if (!d.submit_and_wait()) return false;

  ConvCtx c{cin, cout, h, w, oh, ow, kh, kw, stride, pad, pad, oc_groups, 0};
  best_ms = 1e30;
  for (int r = 0; r < 3; ++r) {
    d.reset_and_open();
    d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
    d.list->SetPipelineState(pso.Get());
    d.list->SetComputeRootSignature(d.root.Get());
    d.list->SetComputeRootDescriptorTable(0, g0);
    d.list->SetComputeRoot32BitConstants(1, 12, &c, 0);
    const double t0 = now_ms();
    d.list->Dispatch((ow + 15) / 16, (oh + 3) / 4, oc_groups);
    D3D12_RESOURCE_BARRIER bar{};
    bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    bar.Transition.pResource = bout.res.Get();
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    d.list->ResourceBarrier(1, &bar);
    d.list->CopyBufferRegion(up_out.res.Get(), 0, bout.res.Get(), 0, out_b);
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bar.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    d.list->ResourceBarrier(1, &bar);
    if (!d.submit_and_wait()) return false;
    best_ms = std::min(best_ms, now_ms() - t0);
  }
  hout.assign((size_t)cout * oh * ow, 0.0f);
  d.readback(up_out, hout.data(), out_b);
  return true;
}

// D3D12 GEMM runner. `entry` selects the DXBC symbol.
bool d3d_gemm(Device& d, const void* code, size_t len, int M, int N, int K,
              const std::vector<float>& ha, const std::vector<float>& hb,
              std::vector<float>& ref, double& best_ms) {
  const UINT64 a_bytes = (UINT64)M * K * 4, b_bytes = (UINT64)N * K * 4,
               c_bytes = (UINT64)M * N * 4;
  Buffer a, b, c, au, bu, cu;
  if (!d.create_buffer(a_bytes, Heap::Default, a)) return false;
  if (!d.create_buffer(b_bytes, Heap::Default, b)) return false;
  if (!d.create_buffer(c_bytes, Heap::Default, c)) return false;
  if (!d.create_buffer(a_bytes, Heap::Upload, au)) return false;
  if (!d.create_buffer(b_bytes, Heap::Upload, bu)) return false;
  if (!d.create_buffer(c_bytes, Heap::Readback, cu)) return false;
  d.upload(au, ha.data(), a_bytes);
  d.upload(bu, hb.data(), b_bytes);

  if (!make_root_signature(d, 2, 1, 4)) return false;
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 3;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ComPtr<ID3D12DescriptorHeap> heap;
  if (FAILED(d.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return false;
  const UINT inc = d.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE c0 = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_GPU_DESCRIPTOR_HANDLE g0 = heap->GetGPUDescriptorHandleForHeapStart();
  create_typed_srv(d.dev.Get(), a.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(a_bytes / 4), c0);
  create_typed_srv(d.dev.Get(), b.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(b_bytes / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + inc});
  create_typed_uav(d.dev.Get(), c.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(c_bytes / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 2 * inc});

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = d.root.Get();
  pd.CS.pShaderBytecode = code;
  pd.CS.BytecodeLength = len;
  ComPtr<ID3D12PipelineState> pso;
  if (FAILED(d.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) return false;

  D3D12_RESOURCE_BARRIER bar{};
  bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  d.reset_and_open();
  d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
  D3D12_RESOURCE_BARRIER bars[3]{};
  for (int i = 0; i < 2; ++i) {
    bars[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bars[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    bars[i].Transition.pResource = (i == 0 ? a.res.Get() : b.res.Get());
    bars[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    bars[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
  }
  bars[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  bars[2].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  bars[2].Transition.pResource = c.res.Get();
  bars[2].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
  bars[2].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  d.list->ResourceBarrier(3, bars);
  d.list->CopyBufferRegion(a.res.Get(), 0, au.res.Get(), 0, a_bytes);
  d.list->CopyBufferRegion(b.res.Get(), 0, bu.res.Get(), 0, b_bytes);
  for (int i = 0; i < 2; ++i) {
    bars[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bars[i].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  }
  d.list->ResourceBarrier(2, bars);
  if (!d.submit_and_wait()) return false;

  unsigned dims[4] = {(unsigned)M, (unsigned)N, (unsigned)K, 0};
  const UINT gx = (N + 15) / 16, gy = (M + 15) / 16;
  best_ms = 1e30;
  for (int r = 0; r < 3; ++r) {
    d.reset_and_open();
    d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
    d.list->SetPipelineState(pso.Get());
    d.list->SetComputeRootSignature(d.root.Get());
    d.list->SetComputeRootDescriptorTable(0, g0);
    d.list->SetComputeRoot32BitConstants(1, 4, dims, 0);
    const double t0 = now_ms();
    d.list->Dispatch(gx, gy, 1);
    bar.Transition.pResource = c.res.Get();
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    d.list->ResourceBarrier(1, &bar);
    d.list->CopyBufferRegion(cu.res.Get(), 0, c.res.Get(), 0, c_bytes);
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bar.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    d.list->ResourceBarrier(1, &bar);
    if (!d.submit_and_wait()) return false;
    best_ms = std::min(best_ms, now_ms() - t0);
  }
  ref.assign((size_t)M * N, 0.0f);
  d.readback(cu, ref.data(), c_bytes);
  return true;
}

// -------------------------------------------------------------------------
// Vulkan runner
// -------------------------------------------------------------------------

bool vk_convt(Context& ctx, const std::string& spv_name, uint32_t cin, uint32_t cout,
              uint32_t h, uint32_t w, uint32_t kh, uint32_t kw, uint32_t stride,
              uint32_t pad, const std::vector<float>& hin, const std::vector<float>& hwt,
              std::vector<float>& hout, double& best_ms) {  const uint32_t oh = h * stride, ow = w * stride;
  const uint32_t oc_groups = (cout + 3) / 4;
  const VkDeviceSize in_b = (VkDeviceSize)cin * h * w * 4;
  const VkDeviceSize wt_b = (VkDeviceSize)cout * cin * kh * kw * 4;
  const VkDeviceSize out_b = (VkDeviceSize)cout * oh * ow * 4;

  VkBuf bin, bwt, bout, up_in, up_wt, up_out, ubo;
  if (!ctx.create_buffer(in_b, Mem::DeviceLocal, bin)) return false;
  if (!ctx.create_buffer(wt_b, Mem::DeviceLocal, bwt)) return false;
  if (!ctx.create_buffer(out_b, Mem::DeviceLocal, bout)) return false;
  if (!ctx.create_buffer(in_b, Mem::HostVisible, up_in)) return false;
  if (!ctx.create_buffer(wt_b, Mem::HostVisible, up_wt)) return false;
  if (!ctx.create_buffer(out_b, Mem::HostVisible, up_out)) return false;
  if (!ctx.create_uniform_buffer(64, ubo)) return false;
  ctx.upload(up_in, hin.data(), in_b);
  ctx.upload(up_wt, hwt.data(), wt_b);

  ConvCtx c{cin, cout, h, w, oh, ow, kh, kw, stride, pad, pad, oc_groups, 0};
  ctx.upload(ubo, &c, sizeof(c));

  VkDescriptorSet set = ctx.alloc_set();
  ctx.write_set(set, bin, bwt, bout, ubo);

  VkPipeline pipe = VK_NULL_HANDLE;
  if (!ctx.create_pipeline(resolve_spv(spv_name), pipe, "conv_transpose2d")) return false;

  ctx.record_uploads({{bin.buf, up_in.buf, in_b}, {bwt.buf, up_wt.buf, wt_b}});
  if (!ctx.submit_and_wait(nullptr)) return false;

  best_ms = 1e30;
  const std::vector<Context::Copy> downloads = {{up_out.buf, bout.buf, out_b}};
  for (int r = 0; r < 3; ++r) {
    ctx.record_frame(pipe, set, (ow + 15) / 16, (oh + 3) / 4, oc_groups, downloads, ubo.buf);
    double ms = 0.0;
    if (!ctx.submit_and_wait(&ms)) return false;
    best_ms = std::min(best_ms, ms);
  }
  hout.assign((size_t)cout * oh * ow, 0.0f);
  ctx.download(up_out, hout.data(), out_b);
  ctx.api.DestroyPipeline(ctx.device, pipe, nullptr);

  ctx.destroy_buffer(bin);
  ctx.destroy_buffer(bwt);
  ctx.destroy_buffer(bout);
  ctx.destroy_buffer(up_in);
  ctx.destroy_buffer(up_wt);
  ctx.destroy_buffer(up_out);
  ctx.destroy_buffer(ubo);
  return true;
}

bool vk_gemm(Context& ctx, const std::string& spv_name, int M, int N, int K,
             const char* gemm_entry, const std::vector<float>& ha, const std::vector<float>& hb,
             std::vector<float>& ref, double& best_ms) {
  const VkDeviceSize a_bytes = (VkDeviceSize)M * K * 4, b_bytes = (VkDeviceSize)N * K * 4,
                      c_bytes = (VkDeviceSize)M * N * 4;
  VkBuf a, b, c, au, bu, cu, ubo;
  if (!ctx.create_buffer(a_bytes, Mem::DeviceLocal, a)) return false;
  if (!ctx.create_buffer(b_bytes, Mem::DeviceLocal, b)) return false;
  if (!ctx.create_buffer(c_bytes, Mem::DeviceLocal, c)) return false;
  if (!ctx.create_buffer(a_bytes, Mem::HostVisible, au)) return false;
  if (!ctx.create_buffer(b_bytes, Mem::HostVisible, bu)) return false;
  if (!ctx.create_buffer(c_bytes, Mem::HostVisible, cu)) return false;
  if (!ctx.create_uniform_buffer(64, ubo)) return false;
  ctx.upload(au, ha.data(), a_bytes);
  ctx.upload(bu, hb.data(), b_bytes);
  uint32_t dims[4] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0};
  ctx.upload(ubo, dims, sizeof(dims));

  VkDescriptorSet set = ctx.alloc_set();
  ctx.write_set(set, a, b, c, ubo);

  VkPipeline pipe = VK_NULL_HANDLE;
  if (!ctx.create_pipeline(resolve_spv(spv_name), pipe, gemm_entry)) return false;

  ctx.record_uploads({{a.buf, au.buf, a_bytes}, {b.buf, bu.buf, b_bytes}});
  if (!ctx.submit_and_wait(nullptr)) return false;

  best_ms = 1e30;
  const std::vector<Context::Copy> downloads = {{cu.buf, c.buf, c_bytes}};
  for (int r = 0; r < 3; ++r) {
    ctx.record_frame(pipe, set, (N + 15) / 16, (M + 15) / 16, 1, downloads, ubo.buf);
    double ms = 0.0;
    if (!ctx.submit_and_wait(&ms)) return false;
    best_ms = std::min(best_ms, ms);
  }
  ref.assign((size_t)M * N, 0.0f);
  ctx.download(cu, ref.data(), c_bytes);
  ctx.api.DestroyPipeline(ctx.device, pipe, nullptr);

  ctx.destroy_buffer(a);
  ctx.destroy_buffer(b);
  ctx.destroy_buffer(c);
  ctx.destroy_buffer(au);
  ctx.destroy_buffer(bu);
  ctx.destroy_buffer(cu);
  ctx.destroy_buffer(ubo);
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

struct Row {
  std::string kernel;
  std::string variant;
  std::string backend;   // cpu / d3d12 / vulkan
  double max_abs = 0.0;
  uint64_t n_diff = 0;
  uint64_t n_total = 0;
  double gflops = 0.0;
  double ms = 0.0;
};

static std::vector<Row> g_rows;
static std::string g_json_path;

static void emit_row(const Row& r) {
  std::printf("%-10s %-9s %-7s  maxabs=%.3e  bitdiff=%llu/%llu  %9.1f GFLOP/s  %8.3f ms\n",
              r.kernel.c_str(), r.variant.c_str(), r.backend.c_str(), r.max_abs,
              (unsigned long long)r.n_diff, (unsigned long long)r.n_total, r.gflops, r.ms);
}

static void flush_json() {
  if (g_json_path.empty()) return;
  FILE* f = std::fopen(g_json_path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "[\n");
  for (size_t i = 0; i < g_rows.size(); ++i) {
    const Row& r = g_rows[i];
    std::fprintf(f,
                 "  {\"kernel\":\"%s\",\"variant\":\"%s\",\"backend\":\"%s\",\"max_abs\":%.6e,"
                 "\"bit_diff\":%llu,\"n_total\":%llu,\"gflops\":%.2f,\"ms\":%.4f}%s\n",
                 r.kernel.c_str(), r.variant.c_str(), r.backend.c_str(), r.max_abs,
                 (unsigned long long)r.n_diff, (unsigned long long)r.n_total, r.gflops, r.ms,
                 (i + 1 < g_rows.size()) ? "," : "");
  }
  std::fprintf(f, "]\n");
  std::fclose(f);
}

static void push(const Row& r) {
  g_rows.push_back(r);
  emit_row(r);
}

// ---------------------------------------------------------------------------

static int run_convt_crossdev(Device& d3d, Context& vk, uint32_t cin, uint32_t cout, uint32_t h,
                              uint32_t w, uint32_t kh, uint32_t kw, uint32_t stride,
                              uint32_t pad) {
  const uint32_t oh = h * stride, ow = w * stride;
  std::vector<float> hin((size_t)cin * h * w), hwt((size_t)cout * cin * kh * kw);
  for (size_t i = 0; i < hin.size(); ++i) hin[i] = (float)((int)(i * 31 % 17) - 8) / 17.0f;
  for (size_t i = 0; i < hwt.size(); ++i) hwt[i] = (float)((int)(i * 19 % 13) - 6) / 13.0f;

  // CPU reference over the FULL output (not just the 6-row slice the D3D12 benchmark
  // uses) so that the comparison covers every output element.
  const size_t nout = (size_t)cout * oh * ow;
  std::vector<float> cpu(nout, 0.0f);
  std::vector<uint8_t> written(nout, 0);
  for (uint32_t oc = 0; oc < cout; ++oc) {
    for (uint32_t oy = 0; oy < oh; ++oy) {
      for (uint32_t ox = 0; ox < ow; ++ox) {
        double s = 0.0;
        for (uint32_t ky = 0; ky < kh; ++ky) {
          const int iy = (int)oy + (int)pad - (int)ky;
          if (iy < 0 || iy % (int)stride) continue;
          for (uint32_t kx = 0; kx < kw; ++kx) {
            const int ix = (int)ox + (int)pad - (int)kx;
            if (ix < 0 || ix % (int)stride) continue;
            for (uint32_t ic = 0; ic < cin; ++ic) {
              s += (double)hin[(ic * h + (uint32_t)(iy / (int)stride)) * w +
                               (uint32_t)(ix / (int)stride)] *
                   (double)hwt[((ic * cout + oc) * kh + ky) * kw + kx];
            }
          }
        }
        cpu[(oc * oh + oy) * ow + ox] = (float)s;
        written[(oc * oh + oy) * ow + ox] = 1;
      }
    }
  }
  const double flops = 2.0 * (double)cout * oh * ow * cin;

  struct V {
    const char* name;
    const void* dxbc;
    size_t dxbc_len;
    const char* spv;
  };
  const V variants[] = {
      {"default", g_convt_default, sizeof(g_convt_default), "convt_default.spv"},
      {"det", g_convt_det, sizeof(g_convt_det), "convt_det.spv"},
      {"detfix", g_convt_detfix, sizeof(g_convt_detfix), "convt_detfix.spv"},
      {"fix", g_convt_fix, sizeof(g_convt_fix), "convt_fix.spv"},
  };

  for (const V& v : variants) {
    std::vector<float> a_out, b_out;
    double a_ms = 0, b_ms = 0;
    if (!d3d_convt(d3d, v.dxbc, v.dxbc_len, cin, cout, h, w, kh, kw, stride, pad, hin, hwt,
                   a_out, a_ms)) {
      std::fprintf(stderr, "D3D12 convt [%s] failed\n", v.name);
      continue;
    }
    if (!vk_convt(vk, v.spv, cin, cout, h, w, kh, kw, stride, pad, hin, hwt, b_out, b_ms)) {
      std::fprintf(stderr, "Vulkan convt [%s] failed\n", v.name);
      continue;
    }

    // CPU row
    {
      Row r;
      r.kernel = "convt";
      r.variant = v.name;
      r.backend = "cpu";
      r.max_abs = 0.0;
      r.n_total = nout;
      r.gflops = 0.0;
      push(r);
    }
    // D3D12 row
    {
      BitDiff d = compare(cpu, a_out);
      Row r;
      r.kernel = "convt";
      r.variant = v.name;
      r.backend = "d3d12";
      r.max_abs = d.max_abs;
      r.n_diff = d.n_diff;
      r.n_total = d.n_total;
      r.gflops = flops / a_ms / 1e6;
      r.ms = a_ms;
      push(r);
    }
    // Vulkan row
    {
      BitDiff d = compare(cpu, b_out);
      Row r;
      r.kernel = "convt";
      r.variant = v.name;
      r.backend = "vulkan";
      r.max_abs = d.max_abs;
      r.n_diff = d.n_diff;
      r.n_total = d.n_total;
      r.gflops = flops / b_ms / 1e6;
      r.ms = b_ms;
      push(r);
    }
    // D3D12 vs Vulkan row (the cross-backend question)
    {
      BitDiff d = compare(a_out, b_out);
      Row r;
      r.kernel = "convt";
      r.variant = v.name;
      r.backend = "d3d12-vs-vk";
      r.max_abs = d.max_abs;
      r.n_diff = d.n_diff;
      r.n_total = d.n_total;
      push(r);
    }
  }
  return 0;
}

static int run_gemm_crossdev(Device& d3d, Context& vk, int M, int N, int K) {
  std::vector<float> ha((size_t)M * K), hb((size_t)N * K);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = (float)((int)(i * 37 % 19) - 9) / 19.0f;
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = (float)((int)(i * 53 % 23) - 11) / 23.0f;

  const size_t nc = (size_t)M * N;
  std::vector<float> cpu(nc, 0.0f);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) s += (double)ha[(size_t)i * K + k] * hb[(size_t)j * K + k];
      cpu[(size_t)i * N + j] = (float)s;
    }
  }
  const double flops = 2.0 * M * N * K;

  struct V {
    const char* name;
    const void* dxbc;
    size_t dxbc_len;
    const char* spv;
    const char* entry;
  };
  const V variants[] = {
      {"naive/default", g_gemm_naive_default, sizeof(g_gemm_naive_default),
       "gemm_naive_default.spv", "gemm_naive"},
      {"naive/det", g_gemm_naive_det, sizeof(g_gemm_naive_det), "gemm_naive_det.spv",
       "gemm_naive"},
      {"tiled/default", g_gemm_tiled_default, sizeof(g_gemm_tiled_default),
       "gemm_tiled_default.spv", "gemm_tiled"},
      {"tiled/det", g_gemm_tiled_det, sizeof(g_gemm_tiled_det), "gemm_tiled_det.spv",
       "gemm_tiled"},
  };

  for (const V& v : variants) {
    std::vector<float> a_out, b_out;
    double a_ms = 0, b_ms = 0;
    if (!d3d_gemm(d3d, v.dxbc, v.dxbc_len, M, N, K, ha, hb, a_out, a_ms)) {
      std::fprintf(stderr, "D3D12 gemm [%s] failed\n", v.name);
      continue;
    }
    if (!vk_gemm(vk, v.spv, M, N, K, v.entry, ha, hb, b_out, b_ms)) {
      std::fprintf(stderr, "Vulkan gemm [%s] failed\n", v.name);
      continue;
    }
    {
      Row r;
      r.kernel = "gemm";
      r.variant = v.name;
      r.backend = "cpu";
      r.n_total = nc;
      push(r);
    }
    {
      BitDiff d = compare(cpu, a_out);
      Row r;
      r.kernel = "gemm";
      r.variant = v.name;
      r.backend = "d3d12";
      r.max_abs = d.max_abs;
      r.n_diff = d.n_diff;
      r.n_total = d.n_total;
      r.gflops = flops / a_ms / 1e6;
      r.ms = a_ms;
      push(r);
    }
    {
      BitDiff d = compare(cpu, b_out);
      Row r;
      r.kernel = "gemm";
      r.variant = v.name;
      r.backend = "vulkan";
      r.max_abs = d.max_abs;
      r.n_diff = d.n_diff;
      r.n_total = d.n_total;
      r.gflops = flops / b_ms / 1e6;
      r.ms = b_ms;
      push(r);
    }
    {
      BitDiff d = compare(a_out, b_out);
      Row r;
      r.kernel = "gemm";
      r.variant = v.name;
      r.backend = "d3d12-vs-vk";
      r.max_abs = d.max_abs;
      r.n_diff = d.n_diff;
      r.n_total = d.n_total;
      push(r);
    }
  }
  return 0;
}

int wmain(int argc, wchar_t** argv) {
  uint32_t cin = 320, cout = 384, h = 144, w = 240, kh = 2, kw = 2, stride = 2, pad = 0;
  int M = 4096, N = 320, K = 5120;
  bool do_convt = true, do_gemm = true;
  for (int i = 1; i < argc; ++i) {
    char buf[1024]{};
    WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, buf, sizeof(buf), nullptr, nullptr);
    std::string a = buf;
    if (a == "--json" && i + 1 < argc) {
      WideCharToMultiByte(CP_UTF8, 0, argv[++i], -1, buf, sizeof(buf), nullptr, nullptr);
      g_json_path = buf;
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
    else if (a == "--m" && i + 1 < argc) M = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--n" && i + 1 < argc) N = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--kk" && i + 1 < argc) K = (int)wcstol(argv[++i], nullptr, 10);
  }

  std::printf("=== IPL17 cross-device bit-exactness: D3D12 vs Vulkan vs CPU ===\n\n");

  Device d3d;
  if (!d3d.create(true)) {
    std::fprintf(stderr, "D3D12 device creation failed\n");
    return 1;
  }
  std::printf("d3d12 adapter: %s wave_lanes=%u\n", d3d.adapter_name.c_str(), d3d.wave_lanes);

  Context vk;
  if (!vk.create(true)) {
    std::fprintf(stderr, "Vulkan device creation failed\n");
    return 1;
  }
  if (!vk.create_set_layout()) return 1;

  if (do_convt) run_convt_crossdev(d3d, vk, cin, cout, h, w, kh, kw, stride, pad);
  if (do_gemm) run_gemm_crossdev(d3d, vk, M, N, K);

  flush_json();
  d3d.dev.Reset();
  vk.destroy();
  return 0;
}
