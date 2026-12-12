// Diagnostic: per-row error profile of the convt kernel, on both backends.
//
// The D3D12 CPU reference in bench_convt.cpp only inspects output rows 0..5, so a
// kernel that leaves rows 6..N unwritten passes that check. This diagnostic reports
// the error as a function of the output row, which makes the coverage bug visible.
//
// Usage: diag_convt.exe [--cin N --cout N --h N --w N --k N --stride N]
#include "d3d12_ctx.h"
#include "shared_kernels.h"
#include "vk_ctx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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

static std::string resolve_spv(const std::string& name) {
  wchar_t wpath[MAX_PATH]{};
  GetModuleFileNameW(nullptr, wpath, MAX_PATH);
  char cdir[MAX_PATH]{};
  WideCharToMultiByte(CP_UTF8, 0, wpath, -1, cdir, sizeof(cdir), nullptr, nullptr);
  std::string dir(cdir);
  const size_t p = dir.find_last_of("\\/");
  if (p != std::string::npos) dir = dir.substr(0, p);
  const std::string cands[] = {dir + "\\spv\\" + name, "spv\\" + name, name};
  for (const std::string& c : cands) {
    FILE* f = std::fopen(c.c_str(), "rb");
    if (f) { std::fclose(f); return c; }
  }
  return cands[0];
}

// Row-wise error profile of `out` against the CPU reference.
static void row_profile(const char* tag, const std::vector<float>& out,
                        const std::vector<float>& cpu, uint32_t cout, uint32_t oh, uint32_t ow) {
  std::vector<double> row_max(oh, 0.0);
  std::vector<uint64_t> row_bad(oh, 0);
  for (uint32_t oc = 0; oc < cout; ++oc) {
    for (uint32_t oy = 0; oy < oh; ++oy) {
      for (uint32_t ox = 0; ox < ow; ++ox) {
        const size_t i = (oc * oh + oy) * ow + ox;
        const double e = std::fabs((double)cpu[i] - (double)out[i]);
        if (e > row_max[oy]) row_max[oy] = e;
        if (e > 1e-3) ++row_bad[oy];
      }
    }
  }
  std::printf("\n--- %s row error profile ---\n", tag);
  // Print a compressed view: group consecutive rows with identical bad-count.
  uint32_t run_start = 0;
  for (uint32_t r = 0; r <= oh; ++r) {
    const bool boundary = (r == oh) || (r > 0 && row_bad[r] != row_bad[r - 1]);
    if (!boundary) continue;
    const uint32_t run_end = r - 1;
    std::printf("  rows %4u..%-4u : bad=%llu/%u  maxabs=%.3e\n", run_start, run_end,
                (unsigned long long)row_bad[run_start], (unsigned)(cout * ow),
                row_max[run_start]);
    run_start = r;
  }
}

int wmain(int argc, wchar_t** argv) {
  uint32_t cin = 320, cout = 384, h = 144, w = 240, kh = 2, kw = 2, stride = 2, pad = 0;
  for (int i = 1; i < argc; ++i) {
    char b[1024]{};
    WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, b, sizeof(b), nullptr, nullptr);
    std::string a = b;
    if (a == "--cin" && i + 1 < argc) cin = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--cout" && i + 1 < argc) cout = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--h" && i + 1 < argc) h = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--w" && i + 1 < argc) w = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--k" && i + 1 < argc) { kh = kw = (uint32_t)wcstoul(argv[++i], nullptr, 10); }
    else if (a == "--stride" && i + 1 < argc) stride = (uint32_t)wcstoul(argv[++i], nullptr, 10);
  }
  const uint32_t oh = h * stride, ow = w * stride;
  const uint32_t oc_groups = (cout + 3) / 4;

  std::vector<float> hin((size_t)cin * h * w), hwt((size_t)cout * cin * kh * kw);
  for (size_t i = 0; i < hin.size(); ++i) hin[i] = (float)((int)(i * 31 % 17) - 8) / 17.0f;
  for (size_t i = 0; i < hwt.size(); ++i) hwt[i] = (float)((int)(i * 19 % 13) - 6) / 13.0f;

  const size_t nout = (size_t)cout * oh * ow;
  std::vector<float> cpu(nout, 0.0f);
  for (uint32_t oc = 0; oc < cout; ++oc)
    for (uint32_t oy = 0; oy < oh; ++oy)
      for (uint32_t ox = 0; ox < ow; ++ox) {
        double s = 0.0;
        for (uint32_t ky = 0; ky < kh; ++ky) {
          const int iy = (int)oy + (int)pad - (int)ky;
          if (iy < 0 || iy % (int)stride) continue;
          for (uint32_t kx = 0; kx < kw; ++kx) {
            const int ix = (int)ox + (int)pad - (int)kx;
            if (ix < 0 || ix % (int)stride) continue;
            for (uint32_t ic = 0; ic < cin; ++ic)
              s += (double)hin[(ic * h + (uint32_t)(iy / (int)stride)) * w +
                               (uint32_t)(ix / (int)stride)] *
                   (double)hwt[((ic * cout + oc) * kh + ky) * kw + kx];
          }
        }
        cpu[(oc * oh + oy) * ow + ox] = (float)s;
      }

  // ---------------- D3D12 ----------------
  Device d;
  d.create(true);
  const UINT64 in_b = (UINT64)cin * h * w * 4, wt_b = (UINT64)cout * cin * kh * kw * 4,
               out_b = (UINT64)cout * oh * ow * 4;
  Buffer bin, bwt, bout, up_in, up_wt, up_out;
  d.create_buffer(in_b, Heap::Default, bin);
  d.create_buffer(wt_b, Heap::Default, bwt);
  d.create_buffer(out_b, Heap::Default, bout);
  d.create_buffer(in_b, Heap::Upload, up_in);
  d.create_buffer(wt_b, Heap::Upload, up_wt);
  d.create_buffer(out_b, Heap::Readback, up_out);
  d.upload(up_in, hin.data(), in_b);
  d.upload(up_wt, hwt.data(), wt_b);
  make_root_signature(d, 2, 1, 12);
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 3;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ComPtr<ID3D12DescriptorHeap> heap;
  d.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
  const UINT inc = d.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE c0 = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_GPU_DESCRIPTOR_HANDLE g0 = heap->GetGPUDescriptorHandleForHeapStart();
  create_typed_srv(d.dev.Get(), bin.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(in_b / 4), c0);
  create_typed_srv(d.dev.Get(), bwt.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(wt_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + inc});
  create_typed_uav(d.dev.Get(), bout.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(out_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 2 * inc});

  struct V {
    const char* name;
    const void* code;
    size_t len;
    const char* spv;
  };
  const V vars[] = {
      {"default", g_convt_default, sizeof(g_convt_default), "convt_default.spv"},
      {"detfix", g_convt_detfix, sizeof(g_convt_detfix), "convt_detfix.spv"},
  };

  for (const V& v : vars) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = d.root.Get();
    pd.CS.pShaderBytecode = v.code;
    pd.CS.BytecodeLength = v.len;
    ComPtr<ID3D12PipelineState> pso;
    d.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));

    d.reset_and_open();
    d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
    D3D12_RESOURCE_BARRIER bars[3]{};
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
    d.submit_and_wait();

    ConvCtx c{cin, cout, h, w, oh, ow, kh, kw, stride, pad, pad, oc_groups, 0};
    d.reset_and_open();
    d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
    d.list->SetPipelineState(pso.Get());
    d.list->SetComputeRootSignature(d.root.Get());
    d.list->SetComputeRootDescriptorTable(0, g0);
    d.list->SetComputeRoot32BitConstants(1, 12, &c, 0);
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
    d.submit_and_wait();

    std::vector<float> out(nout, 0.0f);
    d.readback(up_out, out.data(), out_b);
    row_profile((std::string("D3D12 ") + v.name).c_str(), out, cpu, cout, oh, ow);
  }

  // ---------------- Vulkan ----------------
  Context vk;
  if (!vk.create(false)) return 1;
  if (!vk.create_set_layout()) return 1;
  for (const V& v : vars) {
    VkBuf bin2, bwt2, bout2, up_in2, up_wt2, up_out2, ubo;
    vk.create_buffer(in_b, Mem::DeviceLocal, bin2);
    vk.create_buffer(wt_b, Mem::DeviceLocal, bwt2);
    vk.create_buffer(out_b, Mem::DeviceLocal, bout2);
    vk.create_buffer(in_b, Mem::HostVisible, up_in2);
    vk.create_buffer(wt_b, Mem::HostVisible, up_wt2);
    vk.create_buffer(out_b, Mem::HostVisible, up_out2);
    vk.create_uniform_buffer(64, ubo);
    vk.upload(up_in2, hin.data(), in_b);
    vk.upload(up_wt2, hwt.data(), wt_b);
    ConvCtx c{cin, cout, h, w, oh, ow, kh, kw, stride, pad, pad, oc_groups, 0};
    vk.upload(ubo, &c, sizeof(c));
    VkDescriptorSet set = vk.alloc_set();
    vk.write_set(set, bin2, bwt2, bout2, ubo);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!vk.create_pipeline(resolve_spv(v.spv), pipe, "conv_transpose2d")) continue;

    vk.record_uploads({{bin2.buf, up_in2.buf, in_b}, {bwt2.buf, up_wt2.buf, wt_b}});
    vk.submit_and_wait(nullptr);
    vk.record_frame(pipe, set, (ow + 15) / 16, (oh + 3) / 4, oc_groups,
                    {{up_out2.buf, bout2.buf, out_b}}, ubo.buf);
    vk.submit_and_wait(nullptr);
    std::vector<float> out(nout, 0.0f);
    vk.download(up_out2, out.data(), out_b);
    row_profile((std::string("Vulkan ") + v.name).c_str(), out, cpu, cout, oh, ow);
    vk.api.DestroyPipeline(vk.device, pipe, nullptr);
  }
  vk.destroy();
  return 0;
}
