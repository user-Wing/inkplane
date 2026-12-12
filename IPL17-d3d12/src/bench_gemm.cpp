// D3D12 FP32 GEMM benchmark: measures the 780M's real floating-point throughput,
// which is the ceiling for every neural stage in the codec.
//
// C[M,N] = A[M,K] * B[K,N]; B is stored as weights[N,K] (row-major, B^T), the convention
// every conv layer in this project uses.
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

int wmain(int argc, wchar_t** argv) {
  int M = 1080, N = 320, K = 1920, reps = 3;
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    char buf[1024]{};
    WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, buf, sizeof(buf), nullptr, nullptr);
    std::string a = buf;
    if (a == "--json" && i + 1 < argc) {
      WideCharToMultiByte(CP_UTF8, 0, argv[++i], -1, buf, sizeof(buf), nullptr, nullptr);
      json_path = buf;
    } else if (a == "--m" && i + 1 < argc) M = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--n" && i + 1 < argc) N = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--k" && i + 1 < argc) K = (int)wcstol(argv[++i], nullptr, 10);
    else if (a == "--reps" && i + 1 < argc) reps = (int)wcstol(argv[++i], nullptr, 10);
  }

  Device d;
  if (!d.create(true)) return 1;
  std::printf("adapter: %s wave_lanes=%u\n", d.adapter_name.c_str(), d.wave_lanes);

  const UINT64 a_bytes = (UINT64)M * K * 4, b_bytes = (UINT64)N * K * 4,
               c_bytes = (UINT64)M * N * 4;
  Buffer a, b, c, au, bu, cu;
  if (!d.create_buffer(a_bytes, Heap::Default, a)) return 2;
  if (!d.create_buffer(b_bytes, Heap::Default, b)) return 2;
  if (!d.create_buffer(c_bytes, Heap::Default, c)) return 2;
  if (!d.create_buffer(a_bytes, Heap::Upload, au)) return 2;
  if (!d.create_buffer(b_bytes, Heap::Upload, bu)) return 2;
  if (!d.create_buffer(c_bytes, Heap::Readback, cu)) return 2;

  std::vector<float> ha((size_t)M * K), hb((size_t)N * K), ref((size_t)M * N, 0.0f);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = (float)((int)(i * 37 % 19) - 9) / 19.0f;
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = (float)((int)(i * 53 % 23) - 11) / 23.0f;
  if (!d.upload(au, ha.data(), a_bytes)) return 3;
  if (!d.upload(bu, hb.data(), b_bytes)) return 3;

  if (!make_root_signature(d, 2, 1, 4)) return 4;

  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 3;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ComPtr<ID3D12DescriptorHeap> heap;
  if (FAILED(d.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return 4;
  const UINT inc = d.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE c0 = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_GPU_DESCRIPTOR_HANDLE g0 = heap->GetGPUDescriptorHandleForHeapStart();
  // Typed R32_FLOAT views: UNKNOWN format with stride 0 is an invalid buffer view.
  create_typed_srv(d.dev.Get(), a.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(a_bytes / 4), c0);
  create_typed_srv(d.dev.Get(), b.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(b_bytes / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + inc});
  create_typed_uav(d.dev.Get(), c.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(c_bytes / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 2 * inc});

  D3D12_RESOURCE_BARRIER bar{};
  bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

  // Upload A and B once.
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
  if (!d.submit_and_wait()) return 5;

  auto run = [&](const char* entry, const void* code, size_t len) -> double {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = d.root.Get();
    pd.CS.pShaderBytecode = code;
    pd.CS.BytecodeLength = len;
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(d.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
      std::fprintf(stderr, "%s: PSO failed\n", entry);
      return -1.0;
    }
    unsigned dims[4] = {(unsigned)M, (unsigned)N, (unsigned)K, 0};
    const UINT gx = (N + 15) / 16, gy = (M + 15) / 16;
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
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
      if (!d.submit_and_wait()) return -1.0;
      best = std::min(best, now_ms() - t0);
    }
    std::memcpy(ref.data(), cu.mapped, (size_t)c_bytes);
    return best;
  };

  auto check = [&]() -> double {
    double maxerr = 0.0;
    for (int i = 0; i < std::min(8, M); ++i) {
      for (int j = 0; j < std::min(8, N); ++j) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += (double)ha[(size_t)i * K + k] * hb[(size_t)j * K + k];
        maxerr = std::max(maxerr, std::fabs(s - (double)ref[(size_t)i * N + j]));
      }
    }
    return maxerr;
  };

  const double flops = 2.0 * M * N * K;
  const double ms_naive = run("gemm_naive", g_gemm_naive, sizeof(g_gemm_naive));
  const double err_naive = check();
  const double ms_tiled = run("gemm_tiled", g_gemm_tiled, sizeof(g_gemm_tiled));
  const double err_tiled = check();
  const double ms_reg = run("gemm_reg4", g_gemm_reg4, sizeof(g_gemm_reg4));
  const double err_reg = check();

  std::printf("GEMM %dx%dx%d (%.3f GFLOP)\n", M, N, K, flops / 1e9);
  if (ms_naive > 0)
    std::printf("  gemm_naive: %8.3f ms  %8.1f GFLOP/s  maxerr=%.3e\n", ms_naive,
                flops / ms_naive / 1e6, err_naive);
  else
    std::printf("  gemm_naive: FAILED (maxerr=%.3e)\n", err_naive);
  if (ms_tiled > 0)
    std::printf("  gemm_tiled: %8.3f ms  %8.1f GFLOP/s  maxerr=%.3e\n", ms_tiled,
                flops / ms_tiled / 1e6, err_tiled);
  else
    std::printf("  gemm_tiled: FAILED (maxerr=%.3e)\n", err_tiled);
  if (ms_reg > 0)
    std::printf("  gemm_reg4:  %8.3f ms  %8.1f GFLOP/s  maxerr=%.3e\n", ms_reg,
                flops / ms_reg / 1e6, err_reg);
  else
    std::printf("  gemm_reg4:  FAILED (maxerr=%.3e)\n", err_reg);

  if (!json_path.empty()) {
    FILE* f = std::fopen(json_path.c_str(), "w");
    if (f) {
      std::fprintf(f,
                   "{\"adapter\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"gflop\":%.4f,"
                   "\"naive_ms\":%.4f,\"naive_gflops\":%.2f,\"naive_err\":%.3e,"
                   "\"tiled_ms\":%.4f,\"tiled_gflops\":%.2f,\"tiled_err\":%.3e}\n",
                   d.adapter_name.c_str(), M, N, K, flops / 1e9, ms_naive,
                   ms_naive > 0 ? flops / ms_naive / 1e6 : -1.0, err_naive, ms_tiled,
                   ms_tiled > 0 ? flops / ms_tiled / 1e6 : -1.0, err_tiled);
      std::fclose(f);
    }
  }
  return (err_naive < 1e-3 && ms_naive > 0) ? 0 : 10;
}
