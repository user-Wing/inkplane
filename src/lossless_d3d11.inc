#include "lift11_shader.h"
#include "gather11_shader.h"

namespace {
struct Lossless11 {
  struct Buffer {
    ComPtr<ID3D11Buffer> resource;
    ComPtr<ID3D11ShaderResourceView> view;
    ComPtr<ID3D11UnorderedAccessView> targets[4];
  };
  struct {
    Buffer upload, staging, planes, result, partial, models, moments, weights, samples[4];
  } buffers;
  ComPtr<ID3D11ComputeShader> lift, classify, gather, reweight, gram, reduce, emit, avg, activity, tokens;
  ComPtr<ID3D11Buffer> params;
  DeviceSession session = openDevice("d3d11", true);
};
std::unique_ptr<Lossless11> gpu11;
}  // namespace

void warmLosslessD3d11() {
  if (!gpu11) {
    gpu11 = std::make_unique<Lossless11>();
    std::fprintf(stderr, "D3D11: %s\n", gpu11->session.name.c_str());
  }
}

void releaseLosslessD3d() {
  gpu11.reset();
  std::lock_guard<std::mutex> guard(queueLock);
  gpu12 = DeviceSession{};
}

void losslessD3d11(const uint8_t* src, int width, int height, int bits, int nx, int ny, const SolveLossless& solve,
                   std::vector<uint32_t>& outSymbols) {
  using namespace ilb;
  using Buffer = Lossless11::Buffer;
  warmLosslessD3d11();
  auto& cache = *gpu11;
  auto* d = cache.session.d11.Get();
  auto* ctx = cache.session.ctx.Get();
  if (!cache.params) {
    auto shader = [&](auto& p, const auto& code) {
      check(d->CreateComputeShader(code, sizeof(code), nullptr, &p), "lossless D3D11 shader");
    };
    shader(cache.lift, lift11Shader);
    shader(cache.classify, classifyShader);
    shader(cache.gather, gather11Shader);
    shader(cache.reweight, reweightShader);
    shader(cache.gram, gramShader);
    shader(cache.reduce, reduceGramShader);
    shader(cache.emit, emitShader);
    shader(cache.avg, waveAvgShader);
    shader(cache.activity, activityMapShader);
    shader(cache.tokens, tokensShader);
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = 32;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    check(d->CreateBuffer(&desc, nullptr, &cache.params), "D3D11 parameters");
    ctx->CSSetConstantBuffers(0, 1, cache.params.GetAddressOf());
  }

  constexpr auto uploadHeap = D3D11_USAGE_DYNAMIC, readHeap = D3D11_USAGE_STAGING;
  constexpr auto sampleLimit = ilb::maxSamples;
  auto buffer = [&](Buffer& b, UINT bytes, D3D11_USAGE usage = D3D11_USAGE_DEFAULT) {
    if (b.resource) {
      D3D11_BUFFER_DESC current{};
      b.resource->GetDesc(&current);
      if (current.ByteWidth >= bytes) return;
      b = Buffer{};
    }
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = bytes;
    desc.Usage = usage;
    if (usage == readHeap) {
      desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    } else if (usage == uploadHeap) {
      desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    } else {
      desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
      desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    }
    check(d->CreateBuffer(&desc, nullptr, &b.resource), "D3D11 lossless buffer");
    if (usage == readHeap) return;
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    sd.Format = usage == uploadHeap ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R32_TYPELESS;
    sd.BufferEx.NumElements = bytes / 4;
    sd.BufferEx.Flags = usage == uploadHeap ? 0 : D3D11_BUFFEREX_SRV_FLAG_RAW;
    check(d->CreateShaderResourceView(b.resource.Get(), &sd, &b.view), "D3D11 lossless SRV");
    if (usage == uploadHeap) return;
    const UINT slices = &b == &cache.buffers.moments ? 4 : 1;
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = DXGI_FORMAT_R32_TYPELESS;
    ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    ud.Buffer.NumElements = bytes / (4 * slices);
    ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    for (UINT i = 0; i < slices; ++i) {
      ud.Buffer.FirstElement = i * ud.Buffer.NumElements;
      check(d->CreateUnorderedAccessView(b.resource.Get(), &ud, &b.targets[i]), "D3D11 lossless UAV");
    }
  };
#include "lossless_buffers.inc"

  auto map = [&](Buffer& b, D3D11_MAP mode) {
    D3D11_MAPPED_SUBRESOURCE m{};
    check(ctx->Map(b.resource.Get(), 0, mode, 0, &m), "D3D11 lossless map");
    return m.pData;
  };
  // Stream the RGB frame and indices straight into a typed SRV. Only the small
  // coefficient tables are copied to a default buffer for repeated GPU reads.
  void* mapped = map(upload, D3D11_MAP_WRITE_DISCARD);
  void* read = nullptr;
  std::vector<uint32_t> scratch(64 * cap + modelBytes / 4);
  auto begin = [&] {
    if (read) {
      ctx->Unmap(staging.resource.Get(), 0);
      read = nullptr;
    }
    if (mapped != scratch.data()) {
      ctx->Unmap(upload.resource.Get(), 0);
      mapped = scratch.data();
    }
  };
  auto copyModels = [&](UINT offset) {
    ctx->UpdateSubresource(models.resource.Get(), 0, nullptr, scratch.data() + offset / 4, 0, 0);
  };
  enum { srv, uav, copied };
  auto transition = [](const Buffer&, int, int) {};  // Immediate context orders unbound resources.
  auto dispatch = [&](const ComPtr<ID3D11ComputeShader>& p, const Buffer& a, const Buffer& b, const Buffer& out,
                      UINT x, UINT y = 1, UINT z = 1, UINT offset = 0) {
    ctx->UpdateSubresource(cache.params.Get(), 0, nullptr, constants, 0, 0);
    ctx->CSSetShader(p.Get(), nullptr, 0);
    ID3D11ShaderResourceView* inputs[] = {a.view.Get(), b.view.Get(), &b == &upload ? upload.view.Get() : nullptr};
    ctx->CSSetShaderResources(0, 3, inputs);
    ctx->CSSetUnorderedAccessViews(0, 1, out.targets[offset / matrix].GetAddressOf(), nullptr);
    ctx->Dispatch(x, y, z);
    ID3D11ShaderResourceView* noInputs[3]{};
    ID3D11UnorderedAccessView* noOutput = nullptr;
    ctx->CSSetShaderResources(0, 3, noInputs);
    ctx->CSSetUnorderedAccessViews(0, 1, &noOutput, nullptr);
  };
  auto submit = [&](const Buffer& out, UINT bytes) {
    auto copy = [&](UINT offset, UINT length) {
      D3D11_BOX range{offset, 0, 0, offset + length, 1, 1};
      ctx->CopySubresourceRegion(staging.resource.Get(), 0, offset, 0, 0, out.resource.Get(), 0, &range);
    };
    if (&out == &moments) {
      for (UINT b = 0; b < 4; ++b) copy(b * matrix, classes * pitch[b] * pitch[b] * 4);
    } else {
      copy(0, bytes);
    }
    read = map(staging, D3D11_MAP_READ);
    if (&out == &result) mapped = map(upload, D3D11_MAP_WRITE_DISCARD);
  };
  constexpr bool packedGram = false;
#include "lossless_dispatch.inc"
  ctx->Unmap(staging.resource.Get(), 0);
}

void losslessAutoD3d(const uint8_t* src, int width, int height, int bits, int nx, int ny, const SolveLossless& solve,
                     std::vector<uint32_t>& symbols) {
  try {
    losslessGpu(src, width, height, bits, nx, ny, solve, symbols);
  } catch (const std::runtime_error& e) {
    std::fprintf(stderr, "D3D12 unavailable, trying D3D11: %s\n", e.what());
    releaseLosslessD3d();
    losslessD3d11(src, width, height, bits, nx, ny, solve, symbols);
  }
}
