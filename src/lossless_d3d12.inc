#include "lossless_gpu.hpp"
#include "lift_shader.h"
#include "classify_shader.h"
#include "gather_shader.h"
#include "reweight_shader.h"
#include "gram_shader.h"
#include "reduceGram_shader.h"
#include "emit_shader.h"
#include "waveAvg_shader.h"
#include "activityMap_shader.h"
#include "tokens_shader.h"

void warmLosslessD3d12() {
  std::lock_guard<std::mutex> guard(queueLock);
  // A missing delay-loaded DLL would raise a loader exception before the
  // normal HRESULT fallback. Keep a reference until the first device exists.
  HMODULE runtime = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!runtime) throw std::runtime_error("D3D12 runtime not installed");
  std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> hold(runtime, FreeLibrary);
  prepareQueue12(deviceFor("d3d12"));
}

void losslessGpu(const uint8_t* src, int width, int height, int nx, int ny, const SolveLossless& solve,
                   std::vector<uint32_t>& outSymbols) {
  std::lock_guard<std::mutex> guard(queueLock);
  using namespace ilb;
  auto& s = deviceFor("d3d12");
  prepareQueue12(s);

  auto& cache = s.lossless;
  auto pipeline = [&](ComPtr<ID3D12PipelineState>& p, auto& code) {
    if (p) return;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = s.root.Get();
    pd.CS = {code, sizeof(code)};
    check(s.d12->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p)), "lossless PSO");
  };
  pipeline(cache.lift, liftShader);
  pipeline(cache.classify, classifyShader);
  pipeline(cache.gather, gatherShader);
  pipeline(cache.reweight, reweightShader);
  pipeline(cache.gram, gramShader);
  pipeline(cache.reduce, reduceGramShader);
  pipeline(cache.emit, emitShader);
  pipeline(cache.avg, waveAvgShader);
  pipeline(cache.activity, activityMapShader);
  pipeline(cache.tokens, tokensShader);
  using Buffer = ComPtr<ID3D12Resource>;
  auto buffer = [&](Buffer& b, size_t bytes, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT) {
    if (b && b->GetDesc().Width >= bytes) return;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (type == D3D12_HEAP_TYPE_DEFAULT) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    const auto state = type == D3D12_HEAP_TYPE_UPLOAD     ? D3D12_RESOURCE_STATE_GENERIC_READ
                       : type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST
                                                          : D3D12_RESOURCE_STATE_COMMON;
    b.Reset();
    // All ranges read by a kernel are produced within this frame.
    HRESULT hr = s.d12->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, &desc, state, nullptr,
                                                IID_PPV_ARGS(&b));
    if (hr == E_INVALIDARG)
      hr = s.d12->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&b));
    check(hr, "lossless buffer");
  };
  constexpr auto sampleLimit = ilb::maxSamples;
  const auto uploadHeap = D3D12_HEAP_TYPE_UPLOAD, readHeap = D3D12_HEAP_TYPE_READBACK;
#include "lossless_buffers.inc"
  void* mapped = nullptr;
  D3D12_RANGE empty{};
  check(upload->Map(0, &empty, &mapped), "map lossless upload");
  auto* list = s.list.Get();
  auto begin = [&] {
    check(s.allocator->Reset(), "reset allocator");
    check(list->Reset(s.allocator.Get(), nullptr), "reset list");
    list->SetComputeRootSignature(s.root.Get());
  };
  auto transition = [&](const Buffer& buf, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {buf.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    list->ResourceBarrier(1, &b);
  };
  const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  auto submit = [&](const Buffer& out, size_t bytes) {
    transition(out, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(staging.Get(), 0, out.Get(), 0, bytes);
    check(list->Close(), "close lossless commands");
    ID3D12CommandList* lists[] = {list};
    s.queue->ExecuteCommandLists(1, lists);
    check(s.queue->Signal(s.fence.Get(), ++s.serial), "signal lossless");
    check(s.fence->SetEventOnCompletion(s.serial, nullptr), "wait lossless");
    check(s.d12->GetDeviceRemovedReason(), "lossless device");
  };
  const auto copied = D3D12_RESOURCE_STATE_COPY_DEST;
  auto copyModels = [&](UINT offset) { list->CopyBufferRegion(models.Get(), 0, upload.Get(), offset, modelBytes); };
  auto dispatch = [&](const ComPtr<ID3D12PipelineState>& p, const Buffer& input, const Buffer& aux,
                      const Buffer& output, UINT x, UINT y = 1, UINT z = 1, UINT offset = 0) {
    list->SetPipelineState(p.Get());
    list->SetComputeRoot32BitConstants(2, 8, constants, 0);
    list->SetComputeRootShaderResourceView(0, input->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(4, aux->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(1, output->GetGPUVirtualAddress() + offset);
    list->Dispatch(x, y, z);
  };
  void* read = nullptr;
  check(staging->Map(0, nullptr, &read), "map lossless staging");

#include "lossless_dispatch.inc"
  upload->Unmap(0, nullptr);
  staging->Unmap(0, &empty);
}
