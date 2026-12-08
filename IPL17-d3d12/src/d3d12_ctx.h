// Shared D3D12 compute harness for IPL17.
// One context type, one kernel-dispatch helper, explicit timing. Every GPU stage of the
// encoder is a dispatch through this header.
#pragma once
#include <windows.h>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

#define IPL_CHECK(expr) do { HRESULT _hr = (expr); if (FAILED(_hr)) { \
  std::fprintf(stderr, "%s failed hr=0x%08lx at %s:%d\n", #expr, (unsigned long)_hr, \
               __FILE__, __LINE__); return false; } } while (0)

#define IPL_CHECK_VOID(expr) do { HRESULT _hr = (expr); if (FAILED(_hr)) { \
  std::fprintf(stderr, "%s failed hr=0x%08lx at %s:%d\n", #expr, (unsigned long)_hr, \
               __FILE__, __LINE__); return; } } while (0)

namespace ipl {

inline double now_ms() {
  using clock = std::chrono::high_resolution_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline const char* hr_name(HRESULT hr) {
  switch ((unsigned long)hr) {
    case 0x00000000ul: return "S_OK";
    case 0x887a0001ul: return "DXGI_ERROR_INVALID_CALL";
    case 0x887a0005ul: return "DXGI_ERROR_DEVICE_REMOVED";
    case 0x887a0006ul: return "DXGI_ERROR_DEVICE_HUNG";
    case 0x887a0007ul: return "DXGI_ERROR_DEVICE_RESET";
    case 0x887a0020ul: return "DXGI_ERROR_DRIVER_INTERNAL_ERROR";
    case 0x887a0004ul: return "DXGI_ERROR_UNSUPPORTED";
    case 0x80070057ul: return "E_INVALIDARG";
    default: return "";
  }
}

// A GPU buffer that is persistently mapped when it lives in UPLOAD/READBACK heap.
struct Buffer {
  ComPtr<ID3D12Resource> res;
  void* mapped = nullptr;
  UINT64 bytes = 0;
  UINT64 gpu_va = 0;
};

enum class Heap { Default, Upload, Readback };

class Device {
 public:
  bool create(bool prefer_high_perf = true);
  bool create_buffer(UINT64 bytes, Heap heap, Buffer& out) const;
  bool upload(const Buffer& dst, const void* data, UINT64 bytes, UINT64 offset = 0);
  bool readback(const Buffer& src, void* data, UINT64 bytes);
  bool submit_and_wait(double* out_ms = nullptr);
  bool reset_and_open();
  bool close_and_execute();

  // Surface a latched device error as early and as specifically as possible. A single
  // DXGI_ERROR_INVALID_CALL stays latched and every later call reports DEVICE_REMOVED;
  // checking after each stage attributes the fault to the call that actually caused it.
  HRESULT removed_reason() const { return dev ? dev->GetDeviceRemovedReason() : E_FAIL; }
  bool check_stage(const char* what) const;

  ComPtr<IDXGIFactory6> factory;
  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> alloc;
  ComPtr<ID3D12GraphicsCommandList> list;
  ComPtr<ID3D12Fence> fence;
  ComPtr<ID3D12RootSignature> root;
  UINT64 fence_value = 0;
  bool closed_ = true;  // the command list is closed and ready for alloc->Reset()/list->Reset()
  HANDLE event = nullptr;
  UINT32 wave_lanes = 32;
  std::string adapter_name;
  UINT64 dedicated_vram = 0;
  UINT64 shared_mem = 0;
};

inline bool Device::check_stage(const char* what) const {
  const HRESULT rr = removed_reason();
  if (rr == S_OK) {
    if (std::getenv("IPL_D3D12_DEBUG"))
      std::fprintf(stderr, "[stage] %-28s ok\n", what);
    return true;
  }
  std::fprintf(stderr, "[stage] %-28s DEVICE ERROR 0x%08lx %s (first bad stage)\n", what,
               (unsigned long)rr, hr_name(rr));
  return false;
}

inline bool Device::create(bool prefer_high_perf) {
  if (std::getenv("IPL_D3D12_DEBUG")) {
    // The validation layer turns silent device removals into a named error message.
    ComPtr<ID3D12Debug> dbg;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
      dbg->EnableDebugLayer();
      std::printf("[d3d12 debug layer enabled]\n");
    }
  }
  IPL_CHECK(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
  ComPtr<IDXGIAdapter1> chosen;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> ad;
    HRESULT hr = factory->EnumAdapterByGpuPreference(
        i, prefer_high_perf ? DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE
                            : DXGI_GPU_PREFERENCE_MINIMUM_POWER,
        IID_PPV_ARGS(&ad));
    if (hr == DXGI_ERROR_NOT_FOUND || FAILED(hr)) break;
    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(ad->GetDesc1(&desc))) continue;
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    if (SUCCEEDED(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) {
      chosen = ad;
      char name[256]{};
      WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof(name), nullptr, nullptr);
      adapter_name = name;
      dedicated_vram = desc.DedicatedVideoMemory;
      shared_mem = desc.SharedSystemMemory;
      break;
    }
  }
  if (!chosen) {
    std::fprintf(stderr, "no D3D12 adapter found\n");
    return false;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{};
  if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1))))
    wave_lanes = o1.WaveLaneCountMin;

  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  IPL_CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
  IPL_CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc)));
  IPL_CHECK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr,
                                   IID_PPV_ARGS(&list)));
  IPL_CHECK(list->Close());
  closed_ = true;
  IPL_CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  return event != nullptr;
}

inline bool Device::create_buffer(UINT64 bytes, Heap heap, Buffer& out) const {
  D3D12_HEAP_PROPERTIES hp{};
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Alignment = 0;  // default (64 KiB for textures, 0 = driver default for buffers)
  rd.Width = bytes;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = DXGI_FORMAT_UNKNOWN;
  rd.SampleDesc.Count = 1;
  rd.SampleDesc.Quality = 0;
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (heap == Heap::Default) {
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    IPL_CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                           D3D12_RESOURCE_STATE_COMMON, nullptr,
                                           IID_PPV_ARGS(&out.res)));
  } else {
    hp.Type = heap == Heap::Upload ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK;
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    const D3D12_RESOURCE_STATES st = heap == Heap::Upload ? D3D12_RESOURCE_STATE_GENERIC_READ
                                                          : D3D12_RESOURCE_STATE_COPY_DEST;
    IPL_CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr,
                                           IID_PPV_ARGS(&out.res)));
    void* p = nullptr;
    IPL_CHECK(out.res->Map(0, nullptr, &p));
    out.mapped = p;
  }
  out.bytes = bytes;
  out.gpu_va = out.res->GetGPUVirtualAddress();
  return true;
}

inline bool Device::upload(const Buffer& dst, const void* data, UINT64 bytes, UINT64 offset) {
  if (!dst.mapped) return false;
  std::memcpy((uint8_t*)dst.mapped + offset, data, (size_t)bytes);
  return true;
}

inline bool Device::readback(const Buffer& src, void* data, UINT64 bytes) {
  if (!src.mapped) return false;
  std::memcpy(data, src.mapped, (size_t)bytes);
  return true;
}

// Execute the recorded list and time the submit -> fence-signal-complete window. The
// clock spans exactly ExecuteCommandLists + Signal + GPU completion, so the number is
// the honest end-to-end cost of the recorded work, not the CPU record time.
inline bool Device::submit_and_wait(double* out_ms) {
  if (!closed_) {
    IPL_CHECK(list->Close());
    closed_ = true;
  }
  ID3D12CommandList* lists[] = {list.Get()};
  const double t0 = now_ms();
  queue->ExecuteCommandLists(1, lists);
  const UINT64 v = ++fence_value;
  IPL_CHECK(queue->Signal(fence.Get(), v));
  if (fence->GetCompletedValue() < v) {
    IPL_CHECK(fence->SetEventOnCompletion(v, event));
    if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) {
      std::fprintf(stderr, "fence wait timed out (v=%llu completed=%llu)\n",
                   (unsigned long long)v,
                   (unsigned long long)fence->GetCompletedValue());
      return false;
    }
  }
  const double t1 = now_ms();
  if (out_ms) *out_ms = t1 - t0;
  closed_ = true;  // list must be Reset() before it can record again
  return true;
}

inline bool Device::reset_and_open() {
  // Reset() is only legal on a closed list; close a stray open one first (its recording
  // is intentionally discarded).
  if (!closed_) {
    IPL_CHECK(list->Close());
    closed_ = true;
  }
  IPL_CHECK(alloc->Reset());
  IPL_CHECK(list->Reset(alloc.Get(), nullptr));
  closed_ = false;
  return true;
}

inline bool Device::close_and_execute() {
  if (!closed_) {
    IPL_CHECK(list->Close());
    closed_ = true;
  }
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  return true;
}

// Buffer views.
//
// IMPORTANT (this is the bug this harness used to hit): a buffer SRV/UAV whose Format is
// DXGI_FORMAT_UNKNOWN MUST carry a non-zero StructureByteStride. Passing UNKNOWN with
// stride 0 is an invalid descriptor; CreateShaderResourceView/CreateUnorderedAccessView
// are void and only latch DXGI_ERROR_INVALID_CALL on the device, which the AMD RDNA3
// driver then reports as DEVICE_REMOVED on the *next* call (here CreateComputePipelineState).
// For Buffer<uint>/RWBuffer<uint> the shader declares a typed resource, so use R32_UINT.
inline void create_typed_srv(ID3D12Device* dev, ID3D12Resource* res, DXGI_FORMAT fmt,
                             UINT first_elem, UINT num_elem,
                             D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = fmt;
  sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Buffer.FirstElement = first_elem;
  sd.Buffer.NumElements = num_elem;
  sd.Buffer.StructureByteStride = 0;
  dev->CreateShaderResourceView(res, &sd, dst);
}

inline void create_typed_uav(ID3D12Device* dev, ID3D12Resource* res, DXGI_FORMAT fmt,
                             UINT first_elem, UINT num_elem,
                             D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = fmt;
  ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  ud.Buffer.FirstElement = first_elem;
  ud.Buffer.NumElements = num_elem;
  ud.Buffer.StructureByteStride = 0;
  dev->CreateUnorderedAccessView(res, nullptr, &ud, dst);
}

inline void create_structured_srv(ID3D12Device* dev, ID3D12Resource* res, UINT stride,
                                  UINT first_elem, UINT num_elem,
                                  D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
  sd.Format = DXGI_FORMAT_UNKNOWN;  // legal here: stride is non-zero
  sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sd.Buffer.FirstElement = first_elem;
  sd.Buffer.NumElements = num_elem;
  sd.Buffer.StructureByteStride = stride;
  dev->CreateShaderResourceView(res, &sd, dst);
}

inline void create_structured_uav(ID3D12Device* dev, ID3D12Resource* res, UINT stride,
                                  UINT first_elem, UINT num_elem,
                                  D3D12_CPU_DESCRIPTOR_HANDLE dst) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
  ud.Format = DXGI_FORMAT_UNKNOWN;  // legal here: stride is non-zero
  ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  ud.Buffer.FirstElement = first_elem;
  ud.Buffer.NumElements = num_elem;
  ud.Buffer.StructureByteStride = stride;
  dev->CreateUnorderedAccessView(res, nullptr, &ud, dst);
}

// Helper: build a root signature with a descriptor range (SRVs then UAVs) and one 32-bit
// constant block at b0. Sufficient for every stage in IPL17.
inline bool make_root_signature(Device& d, UINT num_srv, UINT num_uav, UINT num_constants) {
  D3D12_DESCRIPTOR_RANGE ranges[2]{};
  UINT nrange = 0;
  if (num_srv) {
    ranges[nrange].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[nrange].NumDescriptors = num_srv;
    ranges[nrange].BaseShaderRegister = 0;
    ranges[nrange].RegisterSpace = 0;
    ranges[nrange].OffsetInDescriptorsFromTableStart = 0;
    ++nrange;
  }
  if (num_uav) {
    ranges[nrange].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[nrange].NumDescriptors = num_uav;
    ranges[nrange].BaseShaderRegister = 0;
    ranges[nrange].RegisterSpace = 0;
    ranges[nrange].OffsetInDescriptorsFromTableStart = num_srv;
    ++nrange;
  }
  D3D12_ROOT_PARAMETER params[2]{};
  UINT n = 0;
  params[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[n].DescriptorTable.NumDescriptorRanges = nrange;
  params[n].DescriptorTable.pDescriptorRanges = ranges;
  params[n].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  ++n;
  if (num_constants) {
    params[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[n].Constants.Num32BitValues = num_constants;
    params[n].Constants.ShaderRegister = 0;
    params[n].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    ++n;
  }
  D3D12_ROOT_SIGNATURE_DESC rsd{};
  rsd.NumParameters = n;
  rsd.pParameters = params;
  ComPtr<ID3DBlob> sig, err;
  if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1_0, &sig, &err))) {
    if (err) std::fprintf(stderr, "%s\n", (const char*)err->GetBufferPointer());
    return false;
  }
  return SUCCEEDED(d.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
                                              IID_PPV_ARGS(&d.root)));
}

inline std::string shader_target(const char* stage) {
  return std::string("cs_6_0");
}

}  // namespace ipl
