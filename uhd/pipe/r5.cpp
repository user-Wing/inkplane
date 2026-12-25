// Bind the optional R5 model to the same D3D12 queue and buffers as the
// integer filters. The caller owns the two ONNX Runtime distribution DLLs.
#define NOMINMAX
#define ORT_API_MANUAL_INIT
#include <windows.h>
#include <wrl/client.h>
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>
#include <algorithm>
#include <optional>
#include "r5_patchY.h"
#include "r5_patchUV.h"
#include "r5_compose.h"
#include "r5_horizontal.h"
#include "r5_finish.h"
#include "r5_offsets.h"
#include "r5_pack.h"

namespace {
using Microsoft::WRL::ComPtr;
using Buffer=ComPtr<ID3D12Resource>;
constexpr int Y=3840*2160, bytes=3*Y, inputBytes=bytes+384*sizeof(int);
constexpr int H=392, band=H*1920, seedBytes=Y/32*4;
constexpr auto ua=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto compute=D3D12_COMMAND_LIST_TYPE_COMPUTE;
void check(HRESULT hr) {
  if (FAILED(hr)) throw std::runtime_error("R5 D3D12 failure "+std::to_string(hr));
}

struct Allocation {
  const OrtDmlApi* api=nullptr;
  void* ptr=nullptr;
  ~Allocation() {
    if (ptr) Ort::GetApi().ReleaseStatus(api->FreeGPUAllocation(ptr));
  }
  Ort::Value bind(const OrtDmlApi* dml,ID3D12Resource* resource,int channels,int height,int width) {
    api=dml;
    Ort::ThrowOnError(api->CreateGPUAllocationFromD3DResource(resource,&ptr));
    const int64_t dims[]={1,channels,height,width};
    Ort::MemoryInfo info("DML",OrtDeviceAllocator,0,OrtMemTypeDefault);
    return Ort::Value::CreateTensor(info,ptr,resource->GetDesc().Width,dims,4,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  }
};

// Even empty ORT wrappers call the runtime on destruction. Construct these
// only for IPR5, so an integer-only decode needs no ONNX Runtime DLL.
struct Model {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"ipl-r5"};
  Ort::Session session{nullptr};
  Allocation alloc[3];
  float scale=0;
  Ort::Value inputs[3]={{nullptr},{nullptr},{nullptr}},output{nullptr};
};

struct Restore {
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> cmd;
  ComPtr<ID3D12Fence> fence;
  UINT64 serial=0;
  ComPtr<ID3D12RootSignature> root;
  ComPtr<ID3D12PipelineState> shaders[7];
  Buffer upload,readback,gpu[8];
  std::optional<Model> net;

  Buffer buffer(UINT bytes,D3D12_HEAP_TYPE heap,D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES props{heap};
    D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_BUFFER,0,bytes,1,1,1,DXGI_FORMAT_UNKNOWN,
                             {1,0},D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    if (heap==D3D12_HEAP_TYPE_DEFAULT) desc.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    Buffer res;
    check(device->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&desc,state,nullptr,IID_PPV_ARGS(&res)));
    return res;
  }

  Restore(HMODULE directml,const void* model,size_t size) {
    check(D3D12CreateDevice(nullptr,D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device)));
    D3D12_COMMAND_QUEUE_DESC desc{compute};
    check(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue)));
    check(device->CreateCommandAllocator(compute,IID_PPV_ARGS(&allocator)));
    check(device->CreateCommandList(0,compute,allocator.Get(),nullptr,IID_PPV_ARGS(&cmd)));
    check(cmd->Close());
    check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
    D3D12_ROOT_PARAMETER params[9]{};
    params[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants={0,0,4};
    for(int i=0;i<8;++i) {
      params[i+1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
      params[i+1].Descriptor.ShaderRegister=i;
    }
    D3D12_ROOT_SIGNATURE_DESC sig{9,params};
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&sig,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr));
    check(device->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
    const D3D12_SHADER_BYTECODE code[]={{r5_patchY,sizeof r5_patchY},{r5_patchUV,sizeof r5_patchUV},
      {r5_compose,sizeof r5_compose},{r5_horizontal,sizeof r5_horizontal},{r5_finish,sizeof r5_finish},
      {r5_offsets,sizeof r5_offsets},{r5_pack,sizeof r5_pack}};
    for(int i=0;i<7;++i) {
      if (!model && i>=2 && i!=6) continue;
      D3D12_COMPUTE_PIPELINE_STATE_DESC pso{root.Get(),code[i]};
      check(device->CreateComputePipelineState(&pso,IID_PPV_ARGS(&shaders[i])));
    }
    upload=buffer(inputBytes+(model?seedBytes:0),D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
    readback=buffer(bytes,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
    const UINT sizes[]={inputBytes,16*band,8*band,24*band,6*Y,12*Y,4*Y/256,seedBytes};
    for(int i=0;i<8;++i) {
      // Without inference, keep just the input and reconstructed samples.
      const UINT sizeInBytes=model || i==0 || i==4 ? sizes[i] : 4;
      gpu[i]=buffer(sizeInBytes,D3D12_HEAP_TYPE_DEFAULT,ua);
    }
    if (!model) return;
    auto& m=net.emplace();
    auto create=reinterpret_cast<decltype(&DMLCreateDevice)>(GetProcAddress(directml,"DMLCreateDevice"));
    if (!create) throw std::runtime_error("Missing DMLCreateDevice");
    ComPtr<IDMLDevice> dml;
    check(create(device.Get(),DML_CREATE_DEVICE_FLAG_NONE,IID_PPV_ARGS(&dml)));
    const OrtDmlApi* api=nullptr;
    Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML",ORT_API_VERSION,(const void**)&api));
    Ort::SessionOptions opts;
    opts.DisableMemPattern().SetIntraOpNumThreads(4);
    opts.AddFreeDimensionOverrideByName("h",H).AddFreeDimensionOverrideByName("h2",2*H);
    Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_DML1(opts,dml.Get(),queue.Get()));
    m.session=Ort::Session(m.env,model,size,opts);
    m.inputs[0]=m.alloc[0].bind(api,gpu[1].Get(),1,2*H,3840);
    m.inputs[1]=m.alloc[1].bind(api,gpu[2].Get(),2,H,1920);
    m.output=m.alloc[2].bind(api,gpu[3].Get(),6,H,1920);
    const int64_t dims[]={1,1,1,1};
    auto cpu=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    m.inputs[2]=Ort::Value::CreateTensor(cpu,&m.scale,1,dims,4);
  }

  ~Restore() {
    // A failed inference may leave a previously submitted band in flight.
    if (SUCCEEDED(queue->Signal(fence.Get(),++serial))) fence->SetEventOnCompletion(serial,nullptr);
  }

  void transition(int slot,D3D12_RESOURCE_STATES before,D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition={gpu[slot].Get(),0,before,after};
    cmd->ResourceBarrier(1,&b);
  }
  void barrier() {
    D3D12_RESOURCE_BARRIER b{};
    b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    cmd->ResourceBarrier(1,&b);
  }
  void begin() {
    check(cmd->Reset(allocator.Get(),nullptr));
    cmd->SetComputeRootSignature(root.Get());
    for(int i=0;i<8;++i)cmd->SetComputeRootUnorderedAccessView(i+1,gpu[i]->GetGPUVirtualAddress());
  }
  void dispatch(int shader,int x,int y=1,int z=1) {
    cmd->SetPipelineState(shaders[shader].Get());
    cmd->Dispatch(x,y,z);
  }
  void submit() {
    check(cmd->Close());
    ID3D12CommandList* lists[]={cmd.Get()};
    queue->ExecuteCommandLists(1,lists);
  }

  void infer(int q) {
    net->scale=std::clamp(q/8.f,2.f,20.f);
    const char* names[]={"y","uv","s"};
    const char* result[]={"delta"};
    // Preserve 8-row phase and 24 rows on each internal side.
    for(int top:{0,344,688}) {
      const int args[]={top,top?top+24:0,top==688?1080:top+H-24,q/2};
      cmd->SetComputeRoot32BitConstants(0,4,args,0);
      dispatch(0,3840/16,2*H/8);
      dispatch(1,1920/16,H/8,2);
      barrier();
      submit();
      net->session.Run(Ort::RunOptions{nullptr},names,net->inputs,3,result,&net->output,1);
      begin();
      barrier();
      cmd->SetComputeRoot32BitConstants(0,4,args,0);
      dispatch(2,1920/16,H/8);
      barrier();
    }
    dispatch(3,Y/256);barrier();
    dispatch(4,Y/256);barrier();
    dispatch(5,1);barrier();
  }

  void run(const void* src,int q,void* dst) {
    check(allocator->Reset());
    void* p;
    D3D12_RANGE empty{};
    check(upload->Map(0,&empty,&p));
    memcpy(p,src,inputBytes);
    if (q && !serial) {
      auto* seeds=(uint32_t*)((char*)p+inputBytes);
      uint32_t rng=0x61c88647u;
      for(int i=0;i<Y;++i) {
        if (!(i&31)) seeds[i/32]=rng;
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
      }
    }
    upload->Unmap(0,nullptr);
    begin();
    transition(0,ua,D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyBufferRegion(gpu[0].Get(),0,upload.Get(),0,inputBytes);
    transition(0,D3D12_RESOURCE_STATE_COPY_DEST,ua);
    if (q && !serial) {
      transition(7,ua,D3D12_RESOURCE_STATE_COPY_DEST);
      cmd->CopyBufferRegion(gpu[7].Get(),0,upload.Get(),inputBytes,seedBytes);
      transition(7,D3D12_RESOURCE_STATE_COPY_DEST,ua);
    }
    if (q) infer(q);
    else {
      const int args[]={0,0,1080,0};
      cmd->SetComputeRoot32BitConstants(0,4,args,0);
      dispatch(0,3840/16,2160/8);
      dispatch(1,1920/16,1080/8,2);
      barrier();
    }
    dispatch(6,bytes/4/256);
    transition(0,ua,D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyBufferRegion(readback.Get(),0,gpu[0].Get(),0,bytes);
    transition(0,D3D12_RESOURCE_STATE_COPY_SOURCE,ua);
    submit();
    check(queue->Signal(fence.Get(),++serial));
    check(fence->SetEventOnCompletion(serial,nullptr));
    check(device->GetDeviceRemovedReason());
    check(readback->Map(0,nullptr,&p));
    memcpy(dst,p,bytes);
    readback->Unmap(0,&empty);
  }
};
}

extern "C" __declspec(dllexport) Restore* r5Create(HMODULE ort,HMODULE dml,const void* model,size_t size) {
  try {
    if (!model) return new Restore(nullptr,nullptr,0);
    auto base=reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(ort,"OrtGetApiBase"));
    const OrtApi* api=base?base()->GetApi(ORT_API_VERSION):nullptr;
    if (!api) return nullptr;
    Ort::InitApi(api);
    return new Restore(dml,model,size);
  } catch (const std::exception& e) {fprintf(stderr,"R5 init: %s\n",e.what());return nullptr;}
}
extern "C" __declspec(dllexport) int r5Run(Restore* r,const void* src,int q,void* dst) {
  try {r->run(src,q,dst);return 1;}
  catch (const std::exception& e) {fprintf(stderr,"R5 run: %s\n",e.what());return 0;}
}
extern "C" __declspec(dllexport) void r5Destroy(Restore* r) {delete r;}
