#include "mmax_gpu.hpp"
#include "mmForward_shader.h"
#include "mmLoss_shader.h"
#include "mmBackward_shader.h"
#include "mmAdam_shader.h"

static const D3D12_SHADER_BYTECODE mmaxShaders[] = {
    {mmForwardShader, sizeof(mmForwardShader)}, {mmLossShader, sizeof(mmLossShader)},
    {mmBackwardShader, sizeof(mmBackwardShader)}, {mmAdamShader, sizeof(mmAdamShader)}};

void trainMmax12(const std::vector<uint16_t>& samples, std::vector<float>& weights) {
  std::lock_guard<std::mutex> guard(queueLock);
  auto& s = losslessDevice12();
  prepareQueue12(s);
  ComPtr<ID3D12PipelineState> pipelines[4];
  for (UINT i = 0; i < 4; ++i) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = s.root.Get();
    pd.CS = mmaxShaders[i];
    check(s.d12->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipelines[i])), "mmax pipeline");
  }
  auto buffer = [&](size_t bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state, bool writable = false) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (writable) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> p;
    check(s.d12->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                         IID_PPV_ARGS(&p)), "mmax buffer");
    return p;
  };
  const size_t sampleBytes = samples.size() * sizeof(uint16_t), weightBytes = weights.size() * sizeof(float);
  auto upload = buffer(sampleBytes + mmax::scratchBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto input = buffer(sampleBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
  auto state = buffer(mmax::scratchBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
  auto staging = buffer(weightBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  void* mapped = nullptr;
  D3D12_RANGE empty{};
  check(upload->Map(0, &empty, &mapped), "map mmax upload");
  auto* initial = static_cast<uint8_t*>(mapped) + sampleBytes;
  std::memcpy(mapped, samples.data(), sampleBytes);
  std::memcpy(initial, weights.data(), weightBytes);
  std::memset(initial + weightBytes, 0, mmax::scratchBytes - weightBytes);
  upload->Unmap(0, nullptr);

  // Keep the allocator alive across short command lists. Buffer state decays
  // to COMMON between submissions, with just one CPU wait at final readback.
  auto* list = s.list.Get();
  check(s.allocator->Reset(), "reset mmax allocator");
  check(list->Reset(s.allocator.Get(), nullptr), "reset mmax commands");
  auto submit = [&] {
    check(list->Close(), "close mmax commands");
    ID3D12CommandList* lists[] = {list};
    s.queue->ExecuteCommandLists(1, lists);
  };
  auto flush = [&] {
    submit();
    check(list->Reset(s.allocator.Get(), nullptr), "reset mmax commands");
    list->SetComputeRootSignature(s.root.Get());
    list->SetComputeRootShaderResourceView(0, input->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(1, state->GetGPUVirtualAddress());
  };
  list->CopyBufferRegion(input.Get(), 0, upload.Get(), 0, sampleBytes);
  list->CopyBufferRegion(state.Get(), 0, upload.Get(), sampleBytes, mmax::scratchBytes);
  flush();
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.UAV.pResource = state.Get();
  auto dispatch = [&](UINT k, const uint32_t* params, UINT x, UINT y, UINT z) {
    list->SetPipelineState(pipelines[k].Get());
    list->SetComputeRoot32BitConstants(2, 8, params, 0);
    list->Dispatch(x, y, z);
    list->ResourceBarrier(1, &barrier);
  };
  mmax::train(samples.size(), dispatch, flush);
  list->CopyBufferRegion(staging.Get(), 0, state.Get(), 0, weightBytes);
  submit();
  check(s.queue->Signal(s.fence.Get(), ++s.serial), "signal mmax");
  check(s.fence->SetEventOnCompletion(s.serial, nullptr), "wait mmax");
  check(s.d12->GetDeviceRemovedReason(), "mmax device");
  check(staging->Map(0, nullptr, &mapped), "map mmax weights");
  std::memcpy(weights.data(), mapped, weightBytes);
  staging->Unmap(0, &empty);
}

void trainMmax11(const std::vector<uint16_t>& samples, std::vector<float>& weights) {
  warmLosslessD3d11();
  auto* d = gpu11->session.d11.Get();
  auto* ctx = gpu11->session.ctx.Get();
  ComPtr<ID3D11ComputeShader> shaders[4];
  for (UINT i = 0; i < 4; ++i)
    check(d->CreateComputeShader(mmaxShaders[i].pShaderBytecode, mmaxShaders[i].BytecodeLength, nullptr,
                                 &shaders[i]), "mmax compute shader");
  auto buffer = [&](UINT bytes, UINT bind, D3D11_USAGE usage = D3D11_USAGE_DEFAULT, const void* data = nullptr) {
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = bytes;
    desc.Usage = usage;
    desc.BindFlags = bind;
    if (usage == D3D11_USAGE_STAGING) desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (bind & (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS))
      desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    D3D11_SUBRESOURCE_DATA initial{data};
    ComPtr<ID3D11Buffer> p;
    check(d->CreateBuffer(&desc, data ? &initial : nullptr, &p), "mmax buffer");
    return p;
  };
  const UINT sampleBytes = UINT(samples.size() * sizeof(uint16_t)), weightBytes = UINT(weights.size() * sizeof(float));
  auto input = buffer(sampleBytes, D3D11_BIND_SHADER_RESOURCE, D3D11_USAGE_IMMUTABLE, samples.data());
  auto state = buffer(mmax::scratchBytes, D3D11_BIND_UNORDERED_ACCESS);
  auto staging = buffer(weightBytes, 0, D3D11_USAGE_STAGING);
  auto constants = gpu11->params;
  if (!constants) constants = buffer(32, D3D11_BIND_CONSTANT_BUFFER);
  D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = DXGI_FORMAT_R32_TYPELESS;
  sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
  sd.BufferEx.NumElements = sampleBytes / 4;
  sd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
  ComPtr<ID3D11ShaderResourceView> srv;
  check(d->CreateShaderResourceView(input.Get(), &sd, &srv), "mmax SRV");
  D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = DXGI_FORMAT_R32_TYPELESS;
  ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
  ud.Buffer.NumElements = mmax::scratchBytes / 4;
  ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
  ComPtr<ID3D11UnorderedAccessView> uav;
  check(d->CreateUnorderedAccessView(state.Get(), &ud, &uav), "mmax UAV");
  const UINT zero[4]{};
  ctx->ClearUnorderedAccessViewUint(uav.Get(), zero);
  const D3D11_BOX range{0, 0, 0, weightBytes, 1, 1};
  ctx->UpdateSubresource(state.Get(), 0, &range, weights.data(), 0, 0);
  ctx->CSSetShaderResources(0, 1, srv.GetAddressOf());
  ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
  ctx->CSSetConstantBuffers(0, 1, constants.GetAddressOf());
  auto dispatch = [&](UINT k, const uint32_t* params, UINT x, UINT y, UINT z) {
    ctx->UpdateSubresource(constants.Get(), 0, nullptr, params, 0, 0);
    ctx->CSSetShader(shaders[k].Get(), nullptr, 0);
    ctx->Dispatch(x, y, z);
  };
  mmax::train(samples.size(), dispatch, [] {});
  ID3D11ShaderResourceView* noInput = nullptr;
  ID3D11UnorderedAccessView* noOutput = nullptr;
  ctx->CSSetShaderResources(0, 1, &noInput);
  ctx->CSSetUnorderedAccessViews(0, 1, &noOutput, nullptr);
  ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, state.Get(), 0, &range);
  D3D11_MAPPED_SUBRESOURCE mapped{};
  check(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped), "read mmax weights");
  std::memcpy(weights.data(), mapped.pData, weightBytes);
  ctx->Unmap(staging.Get(), 0);
}

void trainMmaxAuto(const std::vector<uint16_t>& samples, std::vector<float>& weights) {
  if (!gpu11) {
    try {
      warmLosslessD3d12();
      trainMmax12(samples, weights);
      return;
    } catch (const std::runtime_error& e) {
      std::fprintf(stderr, "D3D12 training unavailable, trying D3D11: %s\n", e.what());
      releaseLosslessD3d();
    }
  }
  trainMmax11(samples, weights);
}
