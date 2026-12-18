#define NOMINMAX
#include <d3d11.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <immintrin.h>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <string>
#include <vector>
#ifndef IPL_MINI
#include "activity.hpp"
#include "activity_shader.h"
#include "fine_shader.h"
#include "oriented_fit_shader.h"
#include "oriented_reduce_shader.h"
#ifdef INK_LINALG
#include "intra_matrix_shader.h"
#endif
#include "viewport_shader.h"
#include "viewport.hpp"
#endif

using Microsoft::WRL::ComPtr;

// One serialized submission queue per lane. Destroy devices outside thread detach.
struct DeviceSession {
  std::string name;
  ComPtr<ID3D11Device> d11;
  ComPtr<ID3D11DeviceContext> ctx;
  ComPtr<ID3D11ComputeShader> shader, fineShader11;
  ComPtr<ID3D12Device> d12;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12RootSignature> root;
  ComPtr<ID3D12PipelineState> pipeline, finePipeline, viewportPipeline, orientedPipeline, reducePipeline;
  ComPtr<ID3D12PipelineState> intraPipeline;
  bool matrixIntra=false;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  ComPtr<ID3D12Fence> fence;
  ComPtr<ID3D12QueryHeap> ticks;
  ComPtr<ID3D12Resource> upload, output, staging, localSource;
  ComPtr<ID3D12Resource> colored, horizontal, resized;
  UINT64 serial = 0, frequency = 0;
  void* mappedUpload = nullptr;
  ComPtr<ID3D11Buffer> input11, output11, staging11;
  ComPtr<ID3D11ShaderResourceView> srv11;
  ComPtr<ID3D11UnorderedAccessView> uav11;
  UINT bytes11=0, result11=0;

};

static void check(HRESULT hr, const char* where) {
  if (FAILED(hr)) {
    char message[128];
    std::snprintf(message, sizeof(message), "%s failed (HRESULT 0x%08lx)", where, static_cast<unsigned long>(hr));
    throw std::runtime_error(message);
  }
}

#ifndef IPL_MINI
static void run11(DeviceSession& session, const uint8_t* src, size_t bytes,
                  Activity& out, uint8_t* native, FrontTimes& times, FrameClock::time_point start) {
  auto* d = session.d11.Get();
  auto* ctx = session.ctx.Get();
  if (!session.shader)
    check(d->CreateComputeShader(activityShader, sizeof(activityShader), nullptr, &session.shader), "CreateComputeShader");
  if (out.lineBytes()!=0 && !session.fineShader11)
    check(d->CreateComputeShader(fineShader, sizeof(fineShader), nullptr, &session.fineShader11), "Create fine shader");
  const UINT outBytes = UINT(out.readBytes(native != nullptr));
  auto buffer = [&](UINT size, D3D11_USAGE usage, UINT bind, UINT cpu, UINT misc, const void* initial = nullptr) {
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = size; desc.Usage = usage; desc.BindFlags = bind;
    desc.CPUAccessFlags = cpu; desc.MiscFlags = misc;
    D3D11_SUBRESOURCE_DATA data{}; data.pSysMem = initial;
    ComPtr<ID3D11Buffer> b;
    check(d->CreateBuffer(&desc, initial ? &data : nullptr, &b), "CreateBuffer");
    return b;
  };
  const bool cold=std::getenv("INK_D11_COLD")!=nullptr;
  auto& output=session.output11;
  auto& staging=session.staging11;
  auto& uav=session.uav11;
  if (cold || session.result11!=outBytes) {
    uav.Reset();
    output = buffer(outBytes, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS);
    staging = buffer(outBytes, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0);
    session.result11=outBytes;
  }
  auto constants = buffer(32, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0);
  auto shape = buffer(16, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0);
  D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = DXGI_FORMAT_R32_TYPELESS; ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
  ud.Buffer.NumElements = outBytes / 4; ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
  if (!uav) check(d->CreateUnorderedAccessView(output.Get(), &ud, uav.ReleaseAndGetAddressOf()), "CreateUnorderedAccessView");
  auto query = [&](D3D11_QUERY type) {
    D3D11_QUERY_DESC desc{type,0};
    ComPtr<ID3D11Query> q;
    check(d->CreateQuery(&desc, &q), "CreateQuery");
    return q;
  };
  auto freq = query(D3D11_QUERY_TIMESTAMP_DISJOINT), before = query(D3D11_QUERY_TIMESTAMP);
  auto after = query(D3D11_QUERY_TIMESTAMP), fitted = query(D3D11_QUERY_TIMESTAMP);
  times.init = msSince(start);
  auto t = FrameClock::now();
  const UINT aligned = UINT((bytes + 3) & ~size_t(3));
  std::vector<uint8_t> padded;
  if (aligned != bytes) { padded.assign(src, src + bytes); padded.resize(aligned); src = padded.data(); }
  auto& input=session.input11;
  auto& srv=session.srv11;
  if (cold || session.bytes11!=aligned) {
    input=buffer(aligned,D3D11_USAGE_DEFAULT,D3D11_BIND_SHADER_RESOURCE,0,D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS);
    session.bytes11=aligned;
    srv.Reset();
  }
  ctx->UpdateSubresource(input.Get(),0,nullptr,src,0,0);
  D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = DXGI_FORMAT_R32_TYPELESS; sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
  sd.BufferEx.NumElements = aligned / 4; sd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
  if (!srv) check(d->CreateShaderResourceView(input.Get(), &sd, &srv), "CreateShaderResourceView");
  times.upload = msSince(t);
  ctx->CSSetShader(session.shader.Get(), nullptr, 0);
  ctx->CSSetShaderResources(0, 1, srv.GetAddressOf());
  ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
  ctx->CSSetConstantBuffers(0, 1, constants.GetAddressOf());
  ctx->Begin(freq.Get()); ctx->End(before.Get());
  for (int i=0; i<3; ++i) {
    auto p=out.planes[i];
    auto args=out.constants(i,native != nullptr);
    ctx->UpdateSubresource(constants.Get(), 0, nullptr, args.data(), 0, 0);
    ctx->Dispatch(p.cols(), p.rows(), 1);
  }
  ctx->End(after.Get());
  if (out.lineBytes()!=0) {
    ctx->CSSetShader(session.fineShader11.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(1, 1, shape.GetAddressOf());
    for (int i=0; i<3; ++i) {
      auto plane=out.constants(i,native!=nullptr);
      ctx->UpdateSubresource(constants.Get(),0,nullptr,plane.data(),0,0);
      for (const auto& g:out.grids[i]) if (g.cols && g.rows) {
        auto args=out.fitConstants(i,g,native!=nullptr);
        ctx->UpdateSubresource(shape.Get(),0,nullptr,args.data(),0,0);
        ctx->Dispatch(g.cols,g.rows,1);
      }
    }
  }
  ctx->End(fitted.Get()); ctx->End(freq.Get());
  ctx->CopyResource(staging.Get(), output.Get());
  t = FrameClock::now();
  D3D11_MAPPED_SUBRESOURCE mapped{};
  check(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped), "Map readback");
  times.wait=msSince(t);
  out.unpack(mapped.pData,native);
  ctx->Unmap(staging.Get(), 0);
  times.read = msSince(t);
  times.unpack=times.read-times.wait;
  auto result = [&](ID3D11Query* q, void* value, UINT size) {
    HRESULT hr;
    while ((hr = ctx->GetData(q, value, size, 0)) == S_FALSE) SwitchToThread();
    check(hr, "GetData");
  };
  UINT64 t0 = 0, t1 = 0, t2 = 0;
  D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{};
  result(freq.Get(), &clock, sizeof(clock)); result(before.Get(), &t0, 8); result(after.Get(), &t1, 8);
  result(fitted.Get(), &t2, 8);
  times.kernel = clock.Disjoint || !clock.Frequency ? -1 : 1000.0 * (t1-t0) / clock.Frequency;
  times.fit = clock.Disjoint || !clock.Frequency ? -1 : 1000.0 * (t2-t1) / clock.Frequency;
  ctx->ClearState();
}

#endif

static void prepareQueue12(DeviceSession& session) {
  if (session.fence) return;
  auto* d = session.d12.Get();
  D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  check(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&session.queue)), "CreateCommandQueue");
  D3D12_ROOT_PARAMETER params[5]{};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[2].Constants.Num32BitValues = 8;
  params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[3].Constants = {1,0,4};
  params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  params[4].Descriptor.ShaderRegister = 1;
  D3D12_ROOT_SIGNATURE_DESC rd{}; rd.NumParameters = 5; rd.pParameters = params;
  ComPtr<ID3DBlob> blob;
  check(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr), "SerializeRootSignature");
  check(d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&session.root)), "CreateRootSignature");
  check(d->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&session.allocator)), "CreateCommandAllocator");
  check(d->CreateCommandList(0, qd.Type, session.allocator.Get(), nullptr, IID_PPV_ARGS(&session.list)), "CreateCommandList");
  check(session.list->Close(), "Close new command list");
  check(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&session.fence)), "CreateFence");
}

#ifndef IPL_MINI
static void prepare12(DeviceSession& session) {
  prepareQueue12(session);
  auto* d = session.d12.Get();
  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = session.root.Get(); pd.CS = {activityShader, sizeof(activityShader)};
  check(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&session.pipeline)), "CreateComputePipelineState");
  pd.CS = {fineShader, sizeof(fineShader)};
  check(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&session.finePipeline)), "Create fine pipeline");
  pd.CS = {viewportShader, sizeof(viewportShader)};
  check(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&session.viewportPipeline)), "Create viewport pipeline");
  D3D12_QUERY_HEAP_DESC hd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,9,0};
  check(d->CreateQueryHeap(&hd, IID_PPV_ARGS(&session.ticks)), "CreateQueryHeap");
  check(session.queue->GetTimestampFrequency(&session.frequency), "GetTimestampFrequency");
}

// Invalidate the resident source on every submission, including a failed one.
// Access to this generation and all reusable resources is under queueLock.
static uint64_t sourceGeneration = 0;
static constexpr size_t fitGroups = 128, fitResultBytes = sizeof(OrientedSums);
static size_t packedYBytes(size_t n) { return (n+2)/3*4; }
static size_t packedYStart(size_t n) { return (2*n+15)&~size_t(15); }

static void run12(DeviceSession& session, const uint8_t* src, size_t bytes, Activity& out,
                  uint8_t* native, FrontTimes& times, FrameClock::time_point start, const RgbViewport* view) {
  auto* d = session.d12.Get();
  ++sourceGeneration;
  if (!session.pipeline) prepare12(session);
  const bool rank=out.rankIntra && session.matrixIntra && !native && !view;
#ifdef INK_LINALG
  if (rank && !session.intraPipeline) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature=session.root.Get();
    pd.CS={intraMatrixShader,sizeof(intraMatrixShader)};
    check(d->CreateComputePipelineState(&pd,IID_PPV_ARGS(&session.intraPipeline)),"Create intra matrix pipeline");
  }
#endif
  auto* queue = session.queue.Get();
  auto& list = session.list;
  auto& timestamps = session.ticks;
  auto& fence = session.fence;
  // The preceding call waited for this slot's serial before returning.
  check(session.allocator->Reset(), "Reset command allocator");
  check(list->Reset(session.allocator.Get(),session.pipeline.Get()), "Reset command list");
  auto reserve = [&](ComPtr<ID3D12Resource>& resource, size_t size, D3D12_HEAP_TYPE type,
                     D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags) {
    if (resource && resource->GetDesc().Width >= size) return false;
    D3D12_HEAP_PROPERTIES heap{}; heap.Type = type; heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; desc.Width = (size+65535) & ~size_t(65535); desc.Height = 1; desc.DepthOrArraySize = 1;
    desc.MipLevels = 1; desc.SampleDesc.Count = 1; desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; desc.Flags = flags;
    ComPtr<ID3D12Resource> b;
    check(d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&b)), "CreateCommittedResource");
    resource = std::move(b);
    return true;
  };
  const size_t outBytes = out.readBytes(native != nullptr), aligned = (bytes + 3) & ~size_t(3);
  D3D12_FEATURE_DATA_ARCHITECTURE1 architecture{};
  const char* useUma=std::getenv("INKPLANE_SPEED_UMA");
  const bool shared=(!useUma || *useUma=='1') && !native && !view &&
    SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1,&architecture,sizeof(architecture))) && architecture.UMA;
  const bool copyInput=(!native || view) && !shared;
  const bool keep=out.keepLuma && !native && !view && !shared;
  const size_t resultCapacity=keep ? std::max(outBytes,fitGroups*fitResultBytes) : outBytes;
  const size_t timestampOffset = (outBytes+7) & ~size_t(7);
  auto& input = session.upload;
  auto& output = session.output;
  auto& staging = session.staging;
  D3D12_RANGE noRead{};
  const uint32_t w=out.planes[0].width, h=out.planes[0].height;
  const bool color=view && (view->alpha || view->correction);
  const bool horizontal=view && view->w!=view->contentW;
  const bool vertical=view && (view->h!=view->contentH || w!=view->contentW || h!=view->contentH);
  const bool yFirst=horizontal && vertical && view->h>view->contentH &&
                    int(view->h-view->contentH)>2*(int(view->w)-int(view->contentW));
  std::vector<uint32_t> weights;
  uint32_t xStride=0, yStride=0, yOffset=0;
  if (horizontal || vertical) {
    auto clock=FrameClock::now();
    if (horizontal) xStride=axisWeights(weights,view->w,view->contentW);
    yOffset=uint32_t(weights.size());
    if (vertical) yStride=axisWeights(weights,view->h,view->contentH);
    times.coefficients=msSince(clock);
  }
  const size_t tablesAt=(aligned+15)&~size_t(15), lutBytes=view && view->correction ? 65536*4 : 0;
  const size_t uploadBytes=tablesAt+weights.size()*4+std::max<size_t>(4,lutBytes);
  if (reserve(input,uploadBytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,D3D12_RESOURCE_FLAG_NONE))
    check(input->Map(0,&noRead,&session.mappedUpload), "Map upload");
  // DEFAULT buffers decay to COMMON on completion of ExecuteCommandLists.
  reserve(output,resultCapacity,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  UINT64 ticks[9];
  reserve(staging,(keep ? std::max(timestampOffset,fitResultBytes) : timestampOffset)+sizeof(ticks),D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_FLAG_NONE);
  if (copyInput) {
    const size_t n=size_t(w)*h;
    const size_t capacity=keep ? std::max(aligned,packedYStart(n)+packedYBytes(n)) : view ? uploadBytes : aligned;
    reserve(session.localSource,capacity,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_FLAG_NONE);
  }
  auto scratch=[&](ComPtr<ID3D12Resource>& r,size_t n) {
    reserve(r,n,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  };
  if (color) scratch(session.colored,bytes);
  if (horizontal) scratch(session.horizontal,yFirst ? size_t(w)*h*4 : size_t(view->contentW)*view->h*4);
  if (vertical) scratch(session.resized,yFirst ? size_t(view->w)*view->contentH*4 : size_t(w)*h*4);
  times.init = msSince(start)-times.coefficients;
  auto t = FrameClock::now();
  void* ptr = session.mappedUpload;
  std::memcpy(ptr, src, bytes); std::memset(static_cast<uint8_t*>(ptr) + bytes, 0, aligned - bytes);
  auto* tables=static_cast<uint8_t*>(ptr)+tablesAt;
  if (!weights.empty()) std::memcpy(tables,weights.data(),weights.size()*4);
  if (lutBytes) std::memcpy(tables+weights.size()*4,view->correction,lutBytes);
  else std::memset(tables+weights.size()*4,0,4);
  times.upload = msSince(t);
  t = FrameClock::now();
  list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
  if (copyInput) {
    list->CopyBufferRegion(session.localSource.Get(),0,input.Get(),0,view ? uploadBytes : aligned);
    D3D12_RESOURCE_BARRIER ready{};
    ready.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    ready.Transition = {session.localSource.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    list->ResourceBarrier(1,&ready);
  }
  list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
  list->SetComputeRootSignature(session.root.Get());
  auto* current=copyInput ? session.localSource.Get() : input.Get();
  auto pass=[&](uint32_t mode,ID3D12Resource* target,uint32_t srcW,uint32_t dstW,uint32_t dstH,uint32_t offset,uint32_t stride) {
    const uint32_t args[]={srcW,yFirst && mode==1 ? view->contentH : view->h,dstW,dstH,
                           yFirst && mode==2 ? view->w : view->contentW,view->contentH,mode,
                           uint32_t(bool(view->correction)) | (uint32_t(view->alpha)<<1)};
    const uint32_t layout[]={offset,stride,uint32_t(weights.size()),view->correction ? 65535u : 0u};
    list->SetPipelineState(session.viewportPipeline.Get());
    list->SetComputeRootShaderResourceView(0,current->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(1,target->GetGPUVirtualAddress());
    list->SetComputeRoot32BitConstants(2,8,args,0);
    list->SetComputeRoot32BitConstants(3,4,layout,0);
    list->SetComputeRootShaderResourceView(4,session.localSource->GetGPUVirtualAddress()+tablesAt);
    list->Dispatch((dstW+15)/16,(dstH+7)/8,1);
    D3D12_RESOURCE_BARRIER ready{};
    ready.Transition={target,D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    list->ResourceBarrier(1,&ready);
    current=target;
  };
  if (color) pass(0,session.colored.Get(),view->w,view->w,view->h,0,0);
  list->EndQuery(timestamps.Get(),D3D12_QUERY_TYPE_TIMESTAMP,5);
  if (yFirst) pass(2,session.resized.Get(),view->w,view->w,view->contentH,yOffset,yStride);
  else if (horizontal) pass(1,session.horizontal.Get(),view->w,view->contentW,view->h,0,xStride);
  list->EndQuery(timestamps.Get(),D3D12_QUERY_TYPE_TIMESTAMP,6);
  if (yFirst) pass(1,session.horizontal.Get(),view->w,w,h,0,xStride);
  else if (vertical) pass(2,session.resized.Get(),view->contentW,w,h,yOffset,yStride);
  list->EndQuery(timestamps.Get(),D3D12_QUERY_TYPE_TIMESTAMP,7);
  list->SetPipelineState(session.pipeline.Get());
  list->SetComputeRootShaderResourceView(0,current->GetGPUVirtualAddress());
  list->SetComputeRootUnorderedAccessView(1, output->GetGPUVirtualAddress());
  for (int i=0; i<3; ++i) {
    auto p=out.planes[i];
    auto args=out.constants(i,native != nullptr);
    list->SetComputeRoot32BitConstants(2, 8, args.data(), 0);
    list->Dispatch(p.cols(), p.rows(), 1);
  }
  list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
  if (out.lineBytes()!=0) {
    D3D12_RESOURCE_BARRIER ready{}; ready.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    ready.UAV.pResource=output.Get(); list->ResourceBarrier(1,&ready);
    list->SetPipelineState(session.finePipeline.Get());
    for (int i=0; i<3; ++i) {
      auto plane=out.constants(i,native!=nullptr);
      list->SetComputeRoot32BitConstants(2,8,plane.data(),0);
      for (const auto& g:out.grids[i]) if (g.cols && g.rows) {
        auto args=out.fitConstants(i,g,native!=nullptr);
        list->SetComputeRoot32BitConstants(3,4,args.data(),0);
        list->Dispatch(g.cols,g.rows,1);
      }
    }
  }
  list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);
  if (rank) {
    D3D12_RESOURCE_BARRIER order{};
    order.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    order.UAV.pResource=output.Get();
    list->ResourceBarrier(1,&order);
    list->SetPipelineState(session.intraPipeline.Get());
    const auto args=out.constants(0,false);
    list->SetComputeRoot32BitConstants(2,8,args.data(),0);
    list->Dispatch(out.planes[0].cols(),out.planes[0].rows(),1);
  }
  list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 8);
  D3D12_RESOURCE_BARRIER barrier{}; barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Transition = {output.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
  list->ResourceBarrier(1, &barrier);
  list->CopyBufferRegion(staging.Get(), 0, output.Get(), 0, outBytes);
  list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4);
  list->ResolveQueryData(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 9, staging.Get(), timestampOffset);
  check(list->Close(), "Close command list");
  ID3D12CommandList* submit[] = {list.Get()}; queue->ExecuteCommandLists(1, submit);
  check(queue->Signal(fence.Get(), ++session.serial), "Signal");
  times.submit = msSince(t);
  t = FrameClock::now();
  // A null event makes this a synchronous wait without a polling thread.
  check(fence->SetEventOnCompletion(session.serial, nullptr), "Wait for compute fence");
  check(d->GetDeviceRemovedReason(), "D3D12 device");
  times.wait = msSince(t);
  t = FrameClock::now();
  D3D12_RANGE range{0,timestampOffset+sizeof(ticks)};
  check(staging->Map(0, &range, &ptr), "Map readback");
  out.unpack(ptr,native);
  std::memcpy(ticks, static_cast<uint8_t*>(ptr) + timestampOffset, sizeof(ticks));
  staging->Unmap(0, &noRead);
  times.unpack = msSince(t);
  times.read = times.wait + times.unpack;
  auto elapsed = [&](int i) { return 1000.0 * (ticks[i+1]-ticks[i]) / session.frequency; };
  times.copyIn = copyInput ? elapsed(0) : 0;
  auto duration=[&](int a,int b) { return 1000.0*(ticks[b]-ticks[a])/session.frequency; };
  times.color=color ? duration(1,5) : 0;
  times.horizontal=horizontal ? (yFirst ? duration(6,7) : duration(5,6)) : 0;
  times.vertical=vertical ? (yFirst ? duration(5,6) : duration(6,7)) : 0;
  times.kernel = duration(7,2);
  times.fit = elapsed(2);
  times.intraMatrix=rank ? duration(3,8) : 0;
  times.copyOut = duration(8,4);
  if (keep) times.sourceId=sourceGeneration;
}

#endif

static DeviceSession openDevice(const std::string& backend, bool lossless = false) {
  wchar_t filter[128]{};
  const DWORD length = GetEnvironmentVariableW(L"INK_GPU_ADAPTER", filter, 128);
  if (length >= 128) throw std::invalid_argument("INK_GPU_ADAPTER name too long");
  bool matched = false;
  ComPtr<IDXGIFactory1> factory;
  check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
  ComPtr<IDXGIFactory6> preferred;
  factory.As(&preferred);
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> adapter;
    HRESULT hr = preferred ? preferred->EnumAdapterByGpuPreference(i,DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,IID_PPV_ARGS(&adapter))
                           : factory->EnumAdapters1(i, &adapter);
    if (hr == DXGI_ERROR_NOT_FOUND) break;
    check(hr, "EnumAdapters1");
    DXGI_ADAPTER_DESC1 desc{}; check(adapter->GetDesc1(&desc), "GetDesc1");
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    if (length && FindNLSStringEx(LOCALE_NAME_INVARIANT, FIND_FROMSTART | NORM_IGNORECASE, desc.Description, -1,
                                  filter, -1, nullptr, nullptr, nullptr, 0) < 0) continue;
    matched = true;
    char name[512]{};
    WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof(name), nullptr, nullptr);
    DeviceSession s; s.name = name;
    if (backend == "d3d11") {
      D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
      if (FAILED(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &level, 1,
                                   D3D11_SDK_VERSION, &s.d11, nullptr, &s.ctx))) continue;
    } else {
      if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&s.d12)))) continue;
      // The traditional front end shares D3D12 shaders across both modes.
      // An explicit LinAlg device must still meet the neural path's tier.
      char mode[2]{};
      if (!lossless && GetEnvironmentVariableA("INK_D3D12_LINALG", mode, sizeof(mode)) == 1 && mode[0] == '1') {
#ifdef INK_LINALG
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT caps{};
        if (FAILED(s.d12->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &caps, sizeof(caps))) ||
            caps.LinearAlgebraTier < D3D12_LINEAR_ALGEBRA_TIER_1_0) continue;
        s.matrixIntra=true;
#else
        throw std::runtime_error("D3D12 LinAlg unavailable in this build");
#endif
      }
    }
    return s;
  }
  if (length && !matched) throw std::invalid_argument("No hardware adapter matches INK_GPU_ADAPTER");
  throw std::runtime_error("No hardware adapter supports " + backend);
}

static std::mutex queueLock;
#ifndef IPL_MINI
static DeviceSession d11;
static DeviceSession d12;
static unsigned warmClients=0;
static DeviceSession& deviceFor(const std::string& backend) {
  auto& session = backend == "d3d11" ? d11 : d12;
  if (session.name.empty()) session = openDevice(backend);
  return session;
}

void warmD3d(const std::string& backend) {
  std::lock_guard<std::mutex> guard(queueLock);
  auto& session = deviceFor(backend);
  if (backend=="d3d12" && !session.pipeline) prepare12(session);
  if (backend=="d3d12") ++warmClients;
}

void releaseD3d() {
  std::lock_guard<std::mutex> guard(queueLock);
  if (warmClients) --warmClients;
  if (!warmClients) { ++sourceGeneration; d12=DeviceSession{}; }
}

#include "oriented_d3d12.inc"

double processCpuMs() {
  FILETIME create,exit,kernel,user;
  if (!GetProcessTimes(GetCurrentProcess(),&create,&exit,&kernel,&user))
    throw std::runtime_error("GetProcessTimes failed");
  auto ticks=[](FILETIME t) { return (UINT64(t.dwHighDateTime)<<32) | t.dwLowDateTime; };
  return (ticks(kernel)+ticks(user))*0.0001;
}

FrontTimes analyzeD3d(const std::string& backend, const uint8_t* source, size_t bytes, Activity& out, uint8_t* native,
                      const RgbViewport* viewport) {
  const auto start = FrameClock::now();
  std::lock_guard<std::mutex> guard(queueLock);
  const auto acquired=FrameClock::now();
  auto& session = deviceFor(backend);
  FrontTimes times; times.device = session.name;
  if (backend == "d3d11") run11(session, source, bytes, out, native, times, start);
  else {
    times.queueWait=std::chrono::duration<double,std::milli>(acquired-start).count();
    run12(session, source, bytes, out, native, times, acquired, viewport);
  }
  return times;
}

#endif

#ifdef INK_LINALG
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
__declspec(dllexport) const char* D3D12SDKPath = ".\\agility\\";
}
#endif
