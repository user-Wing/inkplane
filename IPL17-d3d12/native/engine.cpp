#define NOMINMAX
#include "d3d12_ctx.h"
#include "matmul.h"
#include "depthwise.h"
#include "permute.h"
#include "entropy_state.h"
#include "restore_y.h"
#include "restore_z.h"
#include "attention_weights.h"
#include "attention_value.h"
#include "present_rgb16.h"
#include "project64.h"
#include "project32p.h"
#include "project32c.h"
#include "fused_attention.h"
#include "packed64.h"
#include "last_rgb.h"
#include "down.h"
#include "quant_z.h"
#include "quant_y.h"
#include "wide.h"
#include "spatial.h"
#ifdef IPL_PORTABLE_OPT
#include "up.h"
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>

using namespace ipl;

static thread_local std::string error;

static void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}

struct D3D12Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Bulk fread avoids MSVC filebuf's per-byte overhead for large tensors.
static auto open_binary(const wchar_t* path) {
    FILE* file=nullptr;
    require(_wfopen_s(&file,path,L"rb")==0,"open binary input");
    return std::unique_ptr<FILE,decltype(&fclose)>(file,fclose);
}

static void require_ac() {
#ifdef IPL_STANDALONE
    if (!benchmarking) return;
#endif
    SYSTEM_POWER_STATUS ac{};
    require(GetSystemPowerStatus(&ac) && ac.ACLineStatus==1,"AC is not online");
}

struct GPUBuffer {
    Buffer data;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    void use(Device& device, D3D12_RESOURCE_STATES next) {
        D3D12_RESOURCE_BARRIER barrier{};
        if (next == state) {
            if (next != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) return;
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = data.res.Get();
        } else {
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {data.res.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,state,next};
            state = next;
        }
        device.list->ResourceBarrier(1,&barrier);
    }
};

#include "graph.h"

class Engine {
public:
    Device d;
    DeviceInfo info{};
    std::vector<Pass> passes;
    UINT mode=0;
    bool encoding=false, highPerformance=true;
    ~Engine() { if (d.event) CloseHandle(d.event); }
    void initialize(const wchar_t* pack);
    Timings execute(UINT begin,UINT end,UINT in,const void* source,UINT inBytes,
                    UINT out,void* dest,UINT outBytes);
private:
    std::vector<GPUBuffer> arena;
    GPUBuffer constants, attentionScratch;
#ifdef IPL_LINALG
    GPUBuffer packedInput;
    std::array<ComPtr<ID3D12PipelineState>,30> pipelines;
#elif defined(IPL_PORTABLE_OPT)
    std::array<ComPtr<ID3D12PipelineState>,21> pipelines;
#else
    std::array<ComPtr<ID3D12PipelineState>,20> pipelines;
#endif
    Buffer upload, readback, ticks;
    ComPtr<ID3D12QueryHeap> query;
    UINT64 frequency=0;
    bool failed=false;
    void setup_pipelines();
    void read_local_usage();
    void stamp(UINT i) { d.list->EndQuery(query.Get(),D3D12_QUERY_TYPE_TIMESTAMP,i); }
    void stage(GPUBuffer& b,UINT bytes);
};

void Engine::setup_pipelines() {
    D3D12_ROOT_PARAMETER args[7]{};
    for (UINT k=0;k<6;++k) {
        args[k].ParameterType = k<5 ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
        args[k].Descriptor.ShaderRegister = k<5 ? k : 0;
    }
    args[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    args[6].Constants = {0,0,14};
    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = UINT(std::size(args));
    desc.pParameters = args;
    ComPtr<ID3DBlob> root, message;
    require(SUCCEEDED(D3D12SerializeRootSignature(&desc,D3D_ROOT_SIGNATURE_VERSION_1,&root,&message)),
            "serialize context root signature");
    require(SUCCEEDED(d.dev->CreateRootSignature(0,root->GetBufferPointer(),root->GetBufferSize(),
                                               IID_PPV_ARGS(&d.root))),"create context root signature");
    const D3D12_SHADER_BYTECODE code[]{{g_matmul,sizeof(g_matmul)},{g_depthwise,sizeof(g_depthwise)},
        {g_permute,sizeof(g_permute)},{g_entropy_state,sizeof(g_entropy_state)},{g_restore_y,sizeof(g_restore_y)},
        {g_restore_z,sizeof(g_restore_z)},{g_attention_weights,sizeof(g_attention_weights)},
        {g_attention_value,sizeof(g_attention_value)},{g_present_rgb16,sizeof(g_present_rgb16)},
        {g_project64,sizeof(g_project64)},{g_project32p,sizeof(g_project32p)},
        {g_project32c,sizeof(g_project32c)},{g_fused_attention,sizeof(g_fused_attention)},
        {g_packed64,sizeof(g_packed64)},{g_last_rgb,sizeof(g_last_rgb)},
        {g_down,sizeof(g_down)},{g_quant_z,sizeof(g_quant_z)},
        {g_quant_y,sizeof(g_quant_y)},{g_wide,sizeof(g_wide)},{g_spatial,sizeof(g_spatial)}
#ifdef IPL_LINALG
        ,{g_repack,sizeof(g_repack)},{g_project,sizeof(g_project)},
        {g_expand,sizeof(g_expand)},{g_contract,sizeof(g_contract)},
        {g_analysis_expand,sizeof(g_analysis_expand)},{g_analysis_contract,sizeof(g_analysis_contract)},
        {g_synthesis_expand,sizeof(g_synthesis_expand)},{g_synthesis_contract,sizeof(g_synthesis_contract)},
        {g_context_project,sizeof(g_context_project)},{g_up,sizeof(g_up)}
#elif defined(IPL_PORTABLE_OPT)
        ,{g_up,sizeof(g_up)}
#endif
    };
    static_assert(std::size(code)==std::tuple_size<decltype(pipelines)>::value);
    std::array<bool,std::size(code)> used{};
#ifdef IPL_PORTABLE_OPT
    used[20]=true;
#endif
#ifdef IPL_LINALG
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT la{};
    require(SUCCEEDED(d.dev->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT,&la,sizeof(la))) &&
            la.LinearAlgebraTier,"N17L requires D3D12 Linear Algebra support");
    // The full N17L schedule has a fixed mode. Compile only dispatched kernels.
    used[20]=true;
    for (UINT i=0;i<passes.size();++i) {
        Pass p=passes[i];
        UINT extra=NoBuffer;
        select_kernel(p,i,UINT(passes.size()),passes,mode,false,extra);
        used[p.kernel]=true;
        if (p.kernel==3) used[17]=true;
    }
#else
    for (const auto& pass:passes) {
        used[pass.kernel]=true;
        if (pass.kernel==3 && pass.aux!=NoBuffer) used[17]=true;
        if (pass.kernel==0 && pass.args[4]==0 && (mode&96)) used[18]=true;
        if (pass.kernel==0 && (mode&128)) used[19]=true;
        if (pass.kernel==0 && pass.args[4]==0) {
            used[9]=used[10]=used[11]=true;
            if (pass.args[5]&96) used[13]=true;
        }
        if (pass.kernel==0 && pass.args[4]==3) used[14]=true;
        if (pass.kernel==6) used[12]=true;
    }
#endif
    auto create=[&](size_t i) {
        if (!used[i]) return;
        D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
        p.CS=code[i]; p.pRootSignature=d.root.Get();
        if (FAILED(d.dev->CreateComputePipelineState(&p,IID_PPV_ARGS(&pipelines[i]))))
            throw D3D12Unavailable("create context PSO");
    };
#if defined(IPL_LINALG) || defined(IPL_PORTABLE_OPT)
    std::vector<std::future<void>> work;
    for (size_t i=0;i<used.size();++i)
        if (used[i]) work.emplace_back(std::async(std::launch::async,create,i));
    for (auto& task:work) task.get();
#else
    for (size_t i=0;i<used.size();++i) create(i);
#endif
}

void Engine::read_local_usage() {
    LUID luid=d.dev->GetAdapterLuid();
    info.luidLow=luid.LowPart;
    info.luidHigh=luid.HighPart;
    ComPtr<IDXGIAdapter3> adapter;
    require(SUCCEEDED(d.factory->EnumAdapterByLuid(luid,IID_PPV_ARGS(&adapter))),"DXGI adapter LUID");
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    require(SUCCEEDED(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&memory)),"DXGI local budget");
    info.localUsage=memory.CurrentUsage;
    info.localBudget=memory.Budget;
}

void Engine::stage(GPUBuffer& b,UINT bytes) {
    b.use(d,D3D12_RESOURCE_STATE_COPY_DEST);
    d.list->CopyBufferRegion(b.data.res.Get(),0,upload.res.Get(),0,bytes);
    b.use(d,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

void Engine::initialize(const wchar_t* pack) {
    require_ac();
    const double begin=now_ms();
    auto f=open_binary(pack);
    std::vector<UINT> sizes;
    UINT bytes=read_graph(f.get(),sizes,passes);
    info.fileRead=now_ms()-begin;
    // Read into cached RAM while the driver creates the device and PSOs.
    auto weights=read_weights(f.get(),bytes);
#ifdef IPL_LINALG
    markPackedChains(passes,sizes);
#endif
    const double deviceBegin=now_ms();
    if (!d.create(highPerformance)) throw D3D12Unavailable("create hardware D3D12 device");
    info.device=now_ms()-deviceBegin;
    const double psoBegin=now_ms();
    auto preparing=std::async(std::launch::async,[&] {
        setup_pipelines();
        info.psos=now_ms()-psoBegin;
    });
    const double allocate=now_ms();
    require(SUCCEEDED(d.queue->GetTimestampFrequency(&frequency)) && frequency,"compute timestamp frequency");
    D3D12_QUERY_HEAP_DESC q{D3D12_QUERY_HEAP_TYPE_TIMESTAMP,4,0};
    require(SUCCEEDED(d.dev->CreateQueryHeap(&q,IID_PPV_ARGS(&query))),"timestamp heap");
    require(d.create_buffer(32,Heap::Readback,ticks),"timestamp readback");
    require(d.create_buffer(bytes,Heap::Default,constants.data),"device constants");
    require(d.create_buffer(bytes,Heap::Upload,upload),"constant upload buffer");
    // Only this task touches the command allocator, list, queue, upload buffer and fence.
    auto transfer=std::async(std::launch::async,[&] {
        const double read=now_ms();
        require(d.upload(upload,weights.get().get(),bytes),"stage graph constants");
        info.fileRead+=now_ms()-read;
        const double uploaded=now_ms();
        require(d.reset_and_open(),"reset constant upload list");
        stage(constants,bytes);
        require(d.submit_and_wait() && d.check_stage("pack upload"),"upload constants");
        info.upload=now_ms()-uploaded;
        upload=Buffer{};
    });
    info.residentBytes=bytes;
#ifdef IPL_LINALG
    UINT64 scratch=0;
    for (const auto& p:passes)
        if (matrixPass(p) && !(p.args[5]&(32|512)))
            scratch=std::max(scratch,2ull*p.args[2]*p.args[7]);
    require(d.create_buffer(scratch,Heap::Default,packedInput.data),"packed matrix input");
    info.residentBytes+=scratch;
#endif
    arena.resize(sizes.size());
    for (size_t i=0;i<sizes.size();++i) {
        require(sizes[i]>0 && d.create_buffer(sizes[i],Heap::Default,arena[i].data),"device activation arena");
        info.residentBytes+=sizes[i];
    }
    // In the two-pass graph AV may legally reuse the dead Q/K storage. With fusion
    // that storage is still live until the whole dispatch completes.
    UINT64 largestAttention=0;
    for (size_t i=0;i+1<passes.size();++i) {
        const auto& q=passes[i];
        const auto& av=passes[i+1];
        if (q.kernel==6 && av.kernel==7 && av.in==q.out && (av.out==q.in || av.out==q.aux))
            largestAttention=std::max(largestAttention,UINT64(q.groupsX)*q.groupsY*20*4);
    }
    if (largestAttention) {
        require(d.create_buffer(largestAttention,Heap::Default,attentionScratch.data),"fused attention scratch");
        info.residentBytes+=largestAttention;
    }
    info.allocate=now_ms()-allocate;
    transfer.get();
    preparing.get();
    read_local_usage();
}

Timings Engine::execute(UINT begin,UINT end,UINT in,const void* source,UINT inBytes,
                        UINT out,void* dest,UINT outBytes) {
    require(!failed,"recreate context after a GPU failure");
    require_ac();
    require(begin<=end && end<=passes.size(),"pass range");
    if ((mode&8) && begin<end) {
        require(!(passes[begin].kernel==0 && (passes[begin].args[5]&32)) &&
                !(passes[end-1].kernel==0 && (passes[end-1].args[5]&64)),"split packed tile");
    }
    require(!inBytes || (source && in<arena.size() && inBytes<=arena[in].data.bytes),"upload bounds");
    require(!outBytes || (dest && out<arena.size() && outBytes<=arena[out].data.bytes),"readback bounds");
#ifdef IPL_STANDALONE
    // quant_y wrote [indexes, symbols] in VRAM. Restore directly from its second half.
    const bool reuseY=encoding && inBytes && begin && begin<end &&
        passes[begin].kernel==4 && passes[begin-1].kernel==3 &&
        passes[begin].aux==in && passes[begin].out!=passes[begin-1].out &&
        passes[begin-1].args[7]*4ull==inBytes;
    const UINT symbolOffset=reuseY?inBytes:0;
    if (reuseY) inBytes=0;
#endif
    const double a=now_ms();
    if (inBytes) {
        if (inBytes>upload.bytes) require(d.create_buffer(inBytes,Heap::Upload,upload),"mapped input");
        require(d.upload(upload,source,inBytes),"map input");
    }
    if (outBytes>readback.bytes)
        require(d.create_buffer(outBytes,Heap::Readback,readback),"mapped output");
    const double b=now_ms();
    // Submission boundaries follow the CPU rANS dependency (or an explicit audit tap).
    // PSOs and all device-local buffers survive the fence and are reused for the next group.
    failed=true;
    require(d.reset_and_open(),"reset command list");
    stamp(0);
    if (inBytes) stage(arena[in],inBytes);
    stamp(1);
    auto* list=d.list.Get();
    list->SetComputeRootSignature(d.root.Get());
    list->SetComputeRootShaderResourceView(3,constants.data.gpu_va);
    UINT current=UINT_MAX;
    for (UINT i=begin;i<end;++i) {
        Pass p=passes[i];
        UINT extra=NoBuffer;
        UINT copyAttention=select_kernel(p,i,end,passes,mode,encoding,extra);
        if (extra!=NoBuffer) {
            auto& skip=arena[extra];
            skip.use(d,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            list->SetComputeRootShaderResourceView(4,skip.data.gpu_va);
        }
        UINT bindings[]{p.in,p.aux==NoBuffer?p.in:p.aux,p.skip==NoBuffer?p.in:p.skip};
#ifdef IPL_STANDALONE
        if (reuseY && i==begin) bindings[1]=passes[begin-1].out;
#endif
        for (UINT r=0;r<3;++r) {
            auto& buf=arena[bindings[r]];
            buf.use(d,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            auto address=buf.data.gpu_va;
#ifdef IPL_STANDALONE
            if (r==1 && i==begin) address+=symbolOffset;
#endif
            list->SetComputeRootShaderResourceView(r,address);
        }
#ifdef IPL_LINALG
        if (p.kernel>=21 && p.kernel<=28 && !(p.args[5]&(32|512))) {
            packedInput.use(d,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list->SetComputeRootUnorderedAccessView(5,packedInput.data.gpu_va);
            list->SetComputeRoot32BitConstants(6,14,p.args,0);
            list->SetPipelineState(pipelines[20].Get());
            list->Dispatch((p.args[7]+511)/512,p.args[2],1);
            packedInput.use(d,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            list->SetComputeRootShaderResourceView(0,packedInput.data.gpu_va);
            current=20;
        }
#endif
        auto& output=copyAttention ? attentionScratch : arena[p.out];
        output.use(d,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetComputeRootUnorderedAccessView(5,output.data.gpu_va);
        list->SetComputeRoot32BitConstants(6,14,p.args,0);
        if (p.kernel!=current) {
            list->SetPipelineState(pipelines[p.kernel].Get());
            current=p.kernel;
        }
        list->Dispatch(p.groupsX,p.groupsY,p.groupsZ);
        if (copyAttention) {
            output.use(d,D3D12_RESOURCE_STATE_COPY_SOURCE);
            auto& target=arena[p.out];
            target.use(d,D3D12_RESOURCE_STATE_COPY_DEST);
            list->CopyBufferRegion(target.data.res.Get(),0,output.data.res.Get(),0,copyAttention);
        }
    }
    stamp(2);
    if (outBytes) {
        auto& output=arena[out];
        output.use(d,D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.res.Get(),0,output.data.res.Get(),0,outBytes);
    }
    stamp(3);
    list->ResolveQueryData(query.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,4,ticks.res.Get(),0);
    const double c=now_ms();
    require(d.submit_and_wait() && d.check_stage("entropy compute"),"dispatch completion");
    const double e=now_ms();
    failed=false;
    if (outBytes) require(d.readback(readback,dest,outBytes),"read GPU output");
    const double f=now_ms();
    require_ac();
    auto* times=static_cast<const UINT64*>(ticks.mapped);
    auto ms=[&](int k) {return (times[k+1]-times[k])*1000.0/frequency;};
    return {b-a,c-b,e-c,f-e,ms(0),ms(1),ms(2)};
}

extern "C" __declspec(dllexport) Engine* ctx_open(const wchar_t* pack,DeviceInfo* info) try {
    auto handle=std::make_unique<Engine>();
    handle->initialize(pack);
    if (info) *info=handle->info;
    return handle.release();
} catch(const std::exception& e) {
    error=e.what();
    return nullptr;
}

extern "C" __declspec(dllexport) void ctx_close(Engine* h) { delete h; }
extern "C" __declspec(dllexport) const char* ctx_error() { return error.c_str(); }
extern "C" __declspec(dllexport) void ctx_mode(Engine* h,UINT m) { if (h) h->mode=m&31; }

extern "C" __declspec(dllexport) int ctx_run(Engine* h,UINT begin,UINT end,UINT in,const void* source,UINT inBytes,
                                           UINT out,void* dest,UINT outBytes,Timings* times) try {
    require(h,"invalid context handle");
    *times=h->execute(begin,end,in,source,inBytes,out,dest,outBytes);
    return 0;
} catch(const std::exception& e) {
    error=e.what();
    return -1;
}
