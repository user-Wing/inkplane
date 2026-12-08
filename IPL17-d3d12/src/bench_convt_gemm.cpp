// Benchmark for the GEMM-form D3D12 transposed convolution.
//
// The kernel computes one (ky,kx) phase per dispatch and accumulates into the output, so
// the host dispatches KH*KW times per layer. Correctness is checked against a CPU
// reference that uses the same phase decomposition.
#include "d3d12_ctx.h"
#include "shaders/kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

using namespace ipl;

struct Ctx {
  uint32_t p_cin, p_cout, p_h, p_w, p_oh, p_ow, p_ky, p_kx, p_stride, p_pad_h,
      p_pad_w, p_kh, p_kw, p_pad1;
};

// The GEMM kernel covers TILE*REG = 64 output pixels per group per axis.
static const uint32_t TILE_PX = 64;

int wmain(int argc, wchar_t** argv) {
  uint32_t cin = 320, cout = 384, h = 144, w = 240, kh = 2, kw = 2, stride = 2, pad = 0;
  int reps = 3;
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    char b[1024]{};
    WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, b, sizeof(b), nullptr, nullptr);
    std::string a = b;
    if (a == "--json" && i + 1 < argc) {
      WideCharToMultiByte(CP_UTF8, 0, argv[++i], -1, b, sizeof(b), nullptr, nullptr);
      json_path = b;
    } else if (a == "--cin" && i + 1 < argc) cin = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--cout" && i + 1 < argc) cout = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--h" && i + 1 < argc) h = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--w" && i + 1 < argc) w = (uint32_t)wcstoul(argv[++i], nullptr, 10);
    else if (a == "--k" && i + 1 < argc) { kh = kw = (uint32_t)wcstoul(argv[++i], nullptr, 10); }
    else if (a == "--reps" && i + 1 < argc) reps = (int)wcstol(argv[++i], nullptr, 10);
  }
  const uint32_t oh = h * stride, ow = w * stride;
  const uint32_t oc_groups = (cout + 3) / 4;
  // the GEMM kernel uses REG=4 channels per Z step and TILE*REG=64 pixels per tile
  const uint32_t tile_px = 64;

  Device d;
  if (!d.create(true)) return 1;
  std::printf("adapter: %s wave_lanes=%u\n", d.adapter_name.c_str(), d.wave_lanes);

  const UINT64 in_b = (UINT64)cin * h * w * 4;
  const UINT64 wt_b = (UINT64)cout * cin * kh * kw * 4;
  const UINT64 out_b = (UINT64)cout * oh * ow * 4;
  const UINT64 dbg_b = 512 * 4;
  Buffer bin, bwt, bout, bdbg, up_in, up_wt, up_out, up_dbg;
  if (!d.create_buffer(in_b, Heap::Default, bin)) return 2;
  if (!d.create_buffer(wt_b, Heap::Default, bwt)) return 2;
  if (!d.create_buffer(out_b, Heap::Default, bout)) return 2;
  if (!d.create_buffer(dbg_b, Heap::Default, bdbg)) return 2;
  if (!d.create_buffer(in_b, Heap::Upload, up_in)) return 2;
  if (!d.create_buffer(wt_b, Heap::Upload, up_wt)) return 2;
  if (!d.create_buffer(out_b, Heap::Readback, up_out)) return 2;
  if (!d.create_buffer(dbg_b, Heap::Readback, up_dbg)) return 2;

  std::vector<float> hin((size_t)cin * h * w), hwt((size_t)cout * cin * kh * kw);
  for (size_t i = 0; i < hin.size(); ++i) hin[i] = (float)((int)(i * 31 % 17) - 8) / 17.0f;
  for (size_t i = 0; i < hwt.size(); ++i) hwt[i] = (float)((int)(i * 19 % 13) - 6) / 13.0f;
  d.upload(up_in, hin.data(), in_b);
  d.upload(up_wt, hwt.data(), wt_b);

  if (!make_root_signature(d, 2, 2, 14)) return 3;
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 4;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ComPtr<ID3D12DescriptorHeap> heap;
  if (FAILED(d.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return 3;
  const UINT inc = d.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE c0 = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_GPU_DESCRIPTOR_HANDLE g0 = heap->GetGPUDescriptorHandleForHeapStart();
  create_typed_srv(d.dev.Get(), bin.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(in_b / 4), c0);
  create_typed_srv(d.dev.Get(), bwt.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(wt_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + inc});
  create_typed_uav(d.dev.Get(), bout.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(out_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 2 * inc});
  create_typed_uav(d.dev.Get(), bdbg.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(dbg_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 3 * inc});

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = d.root.Get();
  pd.CS.pShaderBytecode = g_conv_transpose2d_gemm2;
  pd.CS.BytecodeLength = sizeof(g_conv_transpose2d_gemm2);
  ComPtr<ID3D12PipelineState> pso;
  if (FAILED(d.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
    std::fprintf(stderr, "PSO failed\n");
    return 4;
  }

  // upload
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
  if (!d.submit_and_wait()) return 5;

  const UINT gx = (ow + TILE_PX - 1) / TILE_PX;
  const UINT gy = (oh + TILE_PX - 1) / TILE_PX;
  // The kernel accumulates across phases, so the output must start at zero.
  Buffer up_zero;
  if (!d.create_buffer(out_b, Heap::Upload, up_zero)) return 7;
  {
    std::vector<float> zeros((size_t)(out_b / 4), 0.0f);
    d.upload(up_zero, zeros.data(), out_b);
  }
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    d.reset_and_open();
    d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
    d.list->SetPipelineState(pso.Get());
    d.list->SetComputeRootSignature(d.root.Get());
    d.list->SetComputeRootDescriptorTable(0, g0);
    const double t0 = now_ms();
    D3D12_RESOURCE_BARRIER zb{};
    zb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    zb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    zb.Transition.pResource = bout.res.Get();
    zb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    zb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    d.list->ResourceBarrier(1, &zb);
    d.list->CopyBufferRegion(bout.res.Get(), 0, up_zero.res.Get(), 0, out_b);
    zb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    zb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    d.list->ResourceBarrier(1, &zb);
    for (uint32_t ky = 0; ky < kh; ++ky) {
      for (uint32_t kx = 0; kx < kw; ++kx) {
        Ctx c{cin, cout, h, w, oh, ow, ky, kx, stride, pad, pad, (uint32_t)kh,
              (uint32_t)kw, 0};
        d.list->SetComputeRoot32BitConstants(1, 14, &c, 0);
        d.list->Dispatch(gx, gy, (cout + 3) / 4);
      }
    }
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
    D3D12_RESOURCE_BARRIER dbar{};
    dbar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    dbar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    dbar.Transition.pResource = bdbg.res.Get();
    dbar.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    dbar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    d.list->ResourceBarrier(1, &dbar);
    d.list->CopyBufferRegion(up_dbg.res.Get(), 0, bdbg.res.Get(), 0, 128 * 4);
    dbar.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    dbar.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    d.list->ResourceBarrier(1, &dbar);
    if (!d.submit_and_wait()) return 6;
    best = std::min(best, now_ms() - t0);
  }

  std::vector<float> hout((size_t)cout * oh * ow);
  d.readback(up_out, hout.data(), out_b);
  std::vector<float> hdbg(128);
  d.readback(up_dbg, hdbg.data(), 128 * 4);
  {
    // Print the first thread's 4x4 block and the CPU reference for the same cells, so a
    // mismatch can be read off directly.
    std::printf("per-phase dump (slot = ky*2+kx):\n");
    for (uint32_t s = 0; s < kh * kw; ++s) {
      std::printf("  slot %u (ky=%g,kx=%g) oy0=%g ox0=%g: ", s, hdbg[72 + s], hdbg[73 + s],
                  hdbg[74 + s], hdbg[75 + s]);
      std::printf("iy=[%g %g %g %g] ix=[%g %g %g %g] acc[0][0]=%g acc[1][0]=%g acc[0][1]=%g\n",
                  hdbg[64 + s], hdbg[65 + s], hdbg[66 + s], hdbg[67 + s], hdbg[68 + s],
                  hdbg[69 + s], hdbg[70 + s], hdbg[71 + s], hdbg[76 + s], hdbg[77 + s],
                  hdbg[78 + s]);
    }
    std::printf("CPU reference:\n");
    for (uint32_t oc = 0; oc < 4; ++oc) {
      std::printf("  oc%d: ", oc);
      for (uint32_t oy = 0; oy < 4; ++oy) {
        for (uint32_t ox = 0; ox < 4; ++ox) {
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
          std::printf("%9.5f ", s);
        }
        std::printf("\n");
      }
      break;
    }
  }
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

  const double macs = (double)cout * oh * ow * cin;
  const double flops = 2.0 * macs;
  std::printf("convT-gemm %ux%u x %u->%u k%ux%u s%u : %.3f ms  %.1f GFLOP/s  maxerr=%.3e\n",
              oh, ow, cin, cout, kh, kw, stride, best, flops / best / 1e6, worst);
  if (!json_path.empty()) {
    FILE* f = std::fopen(json_path.c_str(), "w");
    if (f) {
      std::fprintf(f,
                   "{\"adapter\":\"%s\",\"cin\":%u,\"cout\":%u,\"h\":%u,\"w\":%u,\"kh\":%u,"
                   "\"kw\":%u,\"stride\":%u,\"ms\":%.4f,\"gflops\":%.2f,\"maxerr\":%.3e}\n",
                   d.adapter_name.c_str(), cin, cout, h, w, kh, kw, stride, best,
                   flops / best / 1e6, worst);
      std::fclose(f);
    }
  }
  return worst < 1e-3 ? 0 : 10;
}
