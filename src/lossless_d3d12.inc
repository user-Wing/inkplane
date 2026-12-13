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

#ifdef INK_LINALG
#include "gramMatrix_shader.h"
#include "reducePacked_shader.h"
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
__declspec(dllexport) const char* D3D12SDKPath = ".\\agility\\";
}
#endif

static DeviceSession gpu12;
static DeviceSession& losslessDevice12() {
  if (gpu12.name.empty()) {
    gpu12 = openDevice("d3d12", true);
    std::fprintf(stderr, "D3D12: %s\n", gpu12.name.c_str());
  }
  return gpu12;
}

void warmLosslessD3d12() {
  std::lock_guard<std::mutex> guard(queueLock);
  // A missing delay-loaded DLL would raise a loader exception before the
  // normal HRESULT fallback. Keep a reference until the first device exists.
  HMODULE runtime = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!runtime) throw std::runtime_error("D3D12 runtime not installed");
  std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> hold(runtime, FreeLibrary);
  prepareQueue12(losslessDevice12());
}

void losslessGpu(const uint8_t* src, int width, int height, int bits, int nx, int ny, const SolveLossless& solveDense,
                   std::vector<uint32_t>& outSymbols) {
  std::lock_guard<std::mutex> guard(queueLock);
  using namespace ilb;
  auto& s = losslessDevice12();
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
  if (!cache.gram) {
    char mode[8]{};
    const DWORD n = GetEnvironmentVariableA("INK_D3D12_LINALG", mode, sizeof(mode));
    if (n >= sizeof(mode) || (n && strcmp(mode, "auto") && strcmp(mode, "0") && strcmp(mode, "1")))
      throw std::invalid_argument("INK_D3D12_LINALG expects auto, 0 or 1");
#ifdef INK_LINALG
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT caps{};
    if (mode[0] != '0' && SUCCEEDED(s.d12->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT,
                                                             &caps, sizeof(caps))) &&
        caps.LinearAlgebraTier >= D3D12_LINEAR_ALGEBRA_TIER_1_0) {
      try {
        pipeline(cache.gram, gramMatrixShader);
        pipeline(cache.reduce, reducePackedShader);
        cache.matrix = true;
      } catch (const std::runtime_error&) {
        cache.gram.Reset();
        cache.reduce.Reset();
      }
    }
#endif
    if (!cache.matrix) {
      if (mode[0] == '1') throw std::invalid_argument("D3D12 LinAlg unavailable in this build or on this device");
      pipeline(cache.gram, gramShader);
      pipeline(cache.reduce, reduceGramShader);
    }
    std::fprintf(stderr, "D3D12 Gram: %s\n", cache.matrix ? "LinAlg" : "CS 5.0");
  }
  if (nx || ny) {
    pipeline(cache.emit, emitShader);
    pipeline(cache.avg, waveAvgShader);
    pipeline(cache.activity, activityMapShader);
    pipeline(cache.tokens, tokensShader);
  }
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
    if (out.Get() == moments.Get()) {
      for (UINT b = 0; b < 4; ++b) {
        const UINT d = pitch[b], count = cache.matrix ? d * (d + 4) / 2 : d * d;
        list->CopyBufferRegion(staging.Get(), b * matrix, out.Get(), b * matrix, classes * count * 4);
      }
    } else list->CopyBufferRegion(staging.Get(), 0, out.Get(), 0, bytes);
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
    if (cache.matrix && p.Get() == cache.gram.Get()) { x *= 2; y *= 2; }
    list->Dispatch(x, y, z);
  };
  void* read = nullptr;
  check(staging->Map(0, nullptr, &read), "map lossless staging");

  // Keep the common solver's original pitches. Only its upper triangle is read.
  auto solve = [&](const float* gram, int* coef) {
    if (!cache.matrix) return solveDense(gram, coef);
    auto& dense = cache.dense;
    dense.resize(matrix);
    for (UINT b = 0; b < 4; ++b) {
      const UINT d = pitch[b], base = b * (matrix / 4);
      const float* packed = gram + base;
      for (UINT r = 0; r < classes * d; ++r) {
        const UINT first = (r % d) & ~3u;
        memcpy(dense.data() + base + r * d + first, packed, (d - first) * sizeof(float));
        packed += d - first;
      }
    }
    solveDense(dense.data(), coef);
  };
#include "lossless_dispatch.inc"
  upload->Unmap(0, nullptr);
  staging->Unmap(0, &empty);
}
