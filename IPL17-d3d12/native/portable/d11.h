#pragma once
#include <d3d11.h>
#include <dxgi1_2.h>
#include <thread>

static_assert(std::size(kernels)==21,"rebuild D3D11 shaders with shaders.py d11");

class Device {
    struct Buffer {
        ComPtr<ID3D11Buffer> data;
        ComPtr<ID3D11ShaderResourceView> srv;
        ComPtr<ID3D11UnorderedAccessView> uav;
    };
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11ComputeShader> shaders[std::size(kernels)];
    ComPtr<ID3D11Query> stamps[4],disjoint;
    ComPtr<ID3D11Buffer> args,staging;
    UINT capacity=0;
    std::vector<Buffer> buffers;
    template<class T> T read(ID3D11Query* query) {
        T value{};
        HRESULT hr;
        while((hr=ctx->GetData(query,&value,sizeof(T),0))==S_FALSE) std::this_thread::yield();
        require(SUCCEEDED(hr),"D3D11 timestamp read");
        return value;
    }
public:
    std::string adapter_name;
    UINT64 dedicated_vram=0;
    void create(bool high,UINT) {
#ifdef IPL_WARP
        D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
        require(SUCCEEDED(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,0,
                &level,1,D3D11_SDK_VERSION,&dev,nullptr,&ctx)),"CPU requires Windows WARP feature level 11.0");
        adapter_name="Microsoft WARP";
#else
        ComPtr<IDXGIFactory1> factory;
        require(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))),"DXGI factory");
        ComPtr<IDXGIAdapter1> chosen;
        for(UINT i=0;;++i) {
            ComPtr<IDXGIAdapter1> a;
            if(FAILED(factory->EnumAdapters1(i,&a))) break;
            DXGI_ADAPTER_DESC1 desc{};
            if(FAILED(a->GetDesc1(&desc)) || (desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
            if(chosen && (high?desc.DedicatedVideoMemory<=dedicated_vram:desc.DedicatedVideoMemory>=dedicated_vram)) continue;
            chosen=a;
            dedicated_vram=desc.DedicatedVideoMemory;
            char name[512]{};
            WideCharToMultiByte(CP_UTF8,0,desc.Description,-1,name,sizeof(name),nullptr,nullptr);
            adapter_name=name;
        }
        D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
        require(chosen && SUCCEEDED(D3D11CreateDevice(chosen.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,0,
                &level,1,D3D11_SDK_VERSION,&dev,nullptr,&ctx)),"D3D11 feature level 11.0 required");
#endif
    }
    void pipelines() {
        for(UINT k=0;k<std::size(kernels);++k) if(kernels[k].size)
            require(SUCCEEDED(dev->CreateComputeShader(kernels[k].code,kernels[k].size,nullptr,&shaders[k])),"DXBC pipeline");
        D3D11_QUERY_DESC q{D3D11_QUERY_TIMESTAMP};
        for(auto& stamp:stamps) require(SUCCEEDED(dev->CreateQuery(&q,&stamp)),"D3D11 timestamp");
        q.Query=D3D11_QUERY_TIMESTAMP_DISJOINT;
        require(SUCCEEDED(dev->CreateQuery(&q,&disjoint)),"D3D11 clock");
    }
    void allocate(const std::vector<UINT>& sizes) {
        buffers.resize(sizes.size());
        for(UINT i=0;i<sizes.size();++i) {
            auto& b=buffers[i];
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth=sizes[i];
            desc.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
            desc.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            require(SUCCEEDED(dev->CreateBuffer(&desc,nullptr,&b.data)),"D3D11 arena");
            D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.Format=DXGI_FORMAT_R32_TYPELESS;
            srv.ViewDimension=D3D11_SRV_DIMENSION_BUFFEREX;
            srv.BufferEx={0,sizes[i]/4,D3D11_BUFFEREX_SRV_FLAG_RAW};
            require(SUCCEEDED(dev->CreateShaderResourceView(b.data.Get(),&srv,&b.srv)),"raw SRV");
            D3D11_UNORDERED_ACCESS_VIEW_DESC uav{};
            uav.Format=DXGI_FORMAT_R32_TYPELESS;
            uav.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;
            uav.Buffer={0,sizes[i]/4,D3D11_BUFFER_UAV_FLAG_RAW};
            require(SUCCEEDED(dev->CreateUnorderedAccessView(b.data.Get(),&uav,&b.uav)),"raw UAV");
        }
        D3D11_BUFFER_DESC cb{64,D3D11_USAGE_DYNAMIC,D3D11_BIND_CONSTANT_BUFFER,D3D11_CPU_ACCESS_WRITE};
        require(SUCCEEDED(dev->CreateBuffer(&cb,nullptr,&args)),"arguments");
        ctx->CSSetConstantBuffers(0,1,args.GetAddressOf());
    }
    void upload(UINT slot,const void* src,UINT n) {
        D3D11_BOX part{0,0,0,n,1,1};
        ctx->UpdateSubresource(buffers[slot].data.Get(),0,&part,src,0,0);
    }
    void begin(UINT in,const void* data,UINT bytes) {
        ctx->Begin(disjoint.Get());
        ctx->End(stamps[0].Get());
        if(bytes) upload(in,data,bytes);
        ctx->End(stamps[1].Get());
    }
    void dispatch(const Pass& p,const Slots& slots) {
        ID3D11ShaderResourceView* src[5];
        for(UINT i=0;i<5;++i) src[i]=buffers[slots[i]].srv.Get();
        D3D11_MAPPED_SUBRESOURCE map{};
        require(SUCCEEDED(ctx->Map(args.Get(),0,D3D11_MAP_WRITE_DISCARD,0,&map)),"D3D11 map arguments");
        memcpy(map.pData,p.args,sizeof(p.args));
        ctx->Unmap(args.Get(),0);
        ctx->CSSetShader(shaders[p.kernel].Get(),nullptr,0);
        ctx->CSSetShaderResources(0,5,src);
        ctx->CSSetUnorderedAccessViews(0,1,buffers[slots[5]].uav.GetAddressOf(),nullptr);
        ctx->Dispatch(p.groupsX,p.groupsY,p.groupsZ);
        ID3D11UnorderedAccessView* none=nullptr;
        ctx->CSSetUnorderedAccessViews(0,1,&none,nullptr);
    }
    void copy(UINT dst,UINT src,UINT n) {
        D3D11_BOX part{0,0,0,n,1,1};
        ctx->CopySubresourceRegion(buffers[dst].data.Get(),0,0,0,0,buffers[src].data.Get(),0,&part);
    }
    Timings finish(UINT out,void* dst,UINT n) {
        ctx->End(stamps[2].Get());
        ID3D11ShaderResourceView* none[5]{};
        ctx->CSSetShaderResources(0,5,none);
        if(n) {
            if(n>capacity) {
                D3D11_BUFFER_DESC desc{n,D3D11_USAGE_STAGING,0,D3D11_CPU_ACCESS_READ};
                require(SUCCEEDED(dev->CreateBuffer(&desc,nullptr,staging.ReleaseAndGetAddressOf())),"D3D11 staging");
                capacity=n;
            }
            D3D11_BOX part{0,0,0,n,1,1};
            ctx->CopySubresourceRegion(staging.Get(),0,0,0,0,buffers[out].data.Get(),0,&part);
        }
        ctx->End(stamps[3].Get());
        ctx->End(disjoint.Get());
        if(n) {
            D3D11_MAPPED_SUBRESOURCE map{};
            require(SUCCEEDED(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map)),"D3D11 readback");
            memcpy(dst,map.pData,n);
            ctx->Unmap(staging.Get(),0);
        }
        auto clock=read<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(disjoint.Get());
        Timings t{};
        if(!clock.Disjoint && clock.Frequency) {
            UINT64 ticks[4];
            for(UINT i=0;i<4;++i) ticks[i]=read<UINT64>(stamps[i].Get());
            t.gpuUpload=(ticks[1]-ticks[0])*1000.0/clock.Frequency;
            t.gpuCompute=(ticks[2]-ticks[1])*1000.0/clock.Frequency;
            t.gpuRead=(ticks[3]-ticks[2])*1000.0/clock.Frequency;
        }
        return t;
    }
};
