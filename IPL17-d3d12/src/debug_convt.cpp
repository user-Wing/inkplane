// Debug harness: compare the GPU's per-phase contribution for output pixel (0,0) with the
// CPU reference, so a mismatch can be localised to the phase, the weight index, or the
// input read.
#include "d3d12_ctx.h"
#include "shaders/kernels.h"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace ipl;

struct Ctx {
  uint32_t p_cin, p_cout, p_h, p_w, p_oh, p_ow, p_ky, p_kx, p_stride, p_pad_h,
      p_pad_w, p_kh, p_kw, p_pad1;
};

int wmain(int argc, wchar_t** argv) {
  const uint32_t cin = 3, cout = 5, h = 4, w = 4, kh = 2, kw = 2, stride = 2, pad = 0;
  const uint32_t oh = h * stride, ow = w * stride;
  Device d;
  if (!d.create(true)) return 1;

  const UINT64 in_b = (UINT64)cin * h * w * 4;
  const UINT64 wt_b = (UINT64)cout * cin * kh * kw * 4;
  const UINT64 dbg_b = 64 * 4;
  Buffer bin, bwt, bdbg, up_in, up_wt, up_dbg;
  if (!d.create_buffer(in_b, Heap::Default, bin)) return 2;
  if (!d.create_buffer(wt_b, Heap::Default, bwt)) return 2;
  if (!d.create_buffer(dbg_b, Heap::Default, bdbg)) return 2;
  if (!d.create_buffer(in_b, Heap::Upload, up_in)) return 2;
  if (!d.create_buffer(wt_b, Heap::Upload, up_wt)) return 2;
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
  d.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap));
  const UINT inc = d.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE c0 = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_GPU_DESCRIPTOR_HANDLE g0 = heap->GetGPUDescriptorHandleForHeapStart();
  create_typed_srv(d.dev.Get(), bin.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(in_b / 4), c0);
  create_typed_srv(d.dev.Get(), bwt.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(wt_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + inc});
  create_typed_uav(d.dev.Get(), bdbg.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(dbg_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 2 * inc});
  create_typed_uav(d.dev.Get(), bdbg.res.Get(), DXGI_FORMAT_R32_FLOAT, 0, (UINT)(dbg_b / 4),
                   D3D12_CPU_DESCRIPTOR_HANDLE{c0.ptr + 3 * inc});

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = d.root.Get();
  pd.CS.pShaderBytecode = g_conv_transpose2d_debug;
  pd.CS.BytecodeLength = sizeof(g_conv_transpose2d_debug);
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
  bars[2].Transition.pResource = bdbg.res.Get();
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

  std::vector<float> hdbg(16);
  for (uint32_t ky = 0; ky < kh; ++ky) {
    for (uint32_t kx = 0; kx < kw; ++kx) {
      d.reset_and_open();
      d.list->SetDescriptorHeaps(1, heap.GetAddressOf());
      d.list->SetPipelineState(pso.Get());
      d.list->SetComputeRootSignature(d.root.Get());
      d.list->SetComputeRootDescriptorTable(0, g0);
      Ctx c{cin, cout, h, w, oh, ow, ky, kx, stride, pad, pad, kh, kw, 0};
      d.list->SetComputeRoot32BitConstants(1, 14, &c, 0);
      d.list->Dispatch(1, 1, 1);
      D3D12_RESOURCE_BARRIER rb{};
      rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      rb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
      rb.Transition.pResource = bdbg.res.Get();
      rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
      d.list->ResourceBarrier(1, &rb);
      d.list->CopyBufferRegion(up_dbg.res.Get(), 0, bdbg.res.Get(), 0, dbg_b);
      rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
      rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      d.list->ResourceBarrier(1, &rb);
      d.submit_and_wait();
      d.readback(up_dbg, hdbg.data(), dbg_b);
      // CPU reference for output pixel (0,0), channel 0..2, this phase only.
      double ref[3] = {0, 0, 0};
      const int iy = 0 - (int)ky, ix = 0 - (int)kx;
      if (iy >= 0 && ix >= 0 && (iy % (int)stride) == 0 && (ix % (int)stride) == 0) {
        for (uint32_t oc = 0; oc < 3; ++oc)
          for (uint32_t ic = 0; ic < cin; ++ic)
            ref[oc] += (double)hin[(ic * h + (uint32_t)(iy / (int)stride)) * w +
                                   (uint32_t)(ix / (int)stride)] *
                       (double)hwt[((ic * cout + oc) * kh + ky) * kw + kx];
      }
      std::printf("phase (ky=%u,kx=%u): GPU[0..2] = %.6f %.6f %.6f | CPU = %.6f %.6f %.6f\n",
                  ky, kx, hdbg[0], hdbg[1], hdbg[2], ref[0], ref[1], ref[2]);
    }
  }
  return 0;
}
