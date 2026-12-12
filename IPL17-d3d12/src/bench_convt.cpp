// D3D12 transposed-convolution benchmark: the decode synthesis (g_s) primitive.
//
// Verifies against a CPU reference, then reports GFLOP/s so we know whether moving g_s to
// the GPU is worth it. g_s is 20.1 s of a 57.0 s decode at 8 threads, and it is what OOMs
// at 16 threads (13.6 GB temporary for one transposed conv).
//
// FLOP accounting: for stride == kh == kw (the g_s case), each output pixel receives
// exactly one valid (ky,kx) per input channel, so MACs per output pixel = cin*cout.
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
  uint32_t p_cin, p_cout, p_h, p_w, p_oh, p_ow, p_kh, p_kw, p_stride,
      p_pad_h, p_pad_w, p_oc_groups, p_pad1;
};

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

  Device d;
  if (!d.create(true)) return 1;
  std::printf("adapter: %s wave_lanes=%u\n", d.adapter_name.c_str(), d.wave_lanes);

  const UINT64 in_b = (UINT64)cin * h * w * 4;
  const UINT64 wt_b = (UINT64)cout * cin * kh * kw * 4;
  const UINT64 out_b = (UINT64)cout * oh * ow * 4;
  Buffer bin, bwt, bout, up_in, up_wt, up_out;
  if (!d.create_buffer(in_b, Heap::Default, bin)) return 2;
  if (!d.create_buffer(wt_b, Heap::Default, bwt)) return 2;
  if (!d.create_buffer(out_b, Heap::Default, bout)) return 2;
  if (!d.create_buffer(in_b, Heap::Upload, up_in)) return 2;
  if (!d.create_buffer(wt_b, Heap::Upload, up_wt)) return 2;
  if (!d.create_buffer(out_b, Heap::Readback, up_out)) return 2;

  std::vector<float> hin((size_t)cin * h * w), hwt((size_t)cout * cin * kh * kw);
  for (size_t i = 0; i < hin.size(); ++i) hin[i] = (float)((int)(i * 31 % 17) - 8) / 17.0f;
  for (size_t i = 0; i < hwt.size(); ++i) hwt[i] = (float)((int)(i * 19 % 13) - 6) / 13.0f;
  d.upload(up_in, hin.data(), in_b);
  d.upload(up_wt, hwt.data(), wt_b);

  if (!make_root_signature(d, 2, 1, 12)) return 3;
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 3;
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

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = d.root.Get();
  pd.CS.pShaderBytecode = g_conv_transpose2d;
  pd.CS.BytecodeLength = sizeof(g_conv_transpose2d);
  ComPtr<ID3D12PipelineState> pso;
  if (FAILED(d.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
    std::fprintf(stderr, "PSO failed\n");
    return 4;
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
  if (!d.submit_and_wait()) return 5;

  Ctx c{cin, cout, h, w, oh, ow, kh, kw, stride, pad, pad, oc_groups, 0};
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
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
    if (!d.submit_and_wait()) return 6;
    best = std::min(best, now_ms() - t0);
  }

  // correctness over a slice that covers several channel groups
  std::vector<float> hout((size_t)cout * oh * ow);
  d.readback(up_out, hout.data(), out_b);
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
              // weight layout [ic][oc][ky][kx]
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

  // MACs per output pixel = cin*cout when stride == kh == kw
  const double macs = (double)cout * oh * ow * cin;
  const double flops = 2.0 * macs;
  std::printf("convT %ux%u x %u->%u k%ux%u s%u : %.3f ms  %.1f GFLOP/s  maxerr=%.3e\n",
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
