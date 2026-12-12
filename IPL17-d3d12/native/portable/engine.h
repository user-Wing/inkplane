#pragma once
#define NOMINMAX
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;
#else
using UINT=uint32_t;
using UINT64=uint64_t;
using LONG=int32_t;
#endif

static void require(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
static double now_ms() {
    using namespace std::chrono;
    return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count();
}
static auto open_binary(const std::filesystem::path& path) {
#ifdef _WIN32
    auto f=_wfopen(path.c_str(),L"rb");
#else
    auto f=fopen(path.c_str(),"rb");
#endif
    require(f,"open binary input");
    return std::unique_ptr<FILE,decltype(&fclose)>(f,fclose);
}
#include "../graph.h"
#include "shaders.h"

// Four input slots, the read-only weights and one destination.
using Slots=std::array<UINT,6>;
#ifdef IPL_D3D11
#include "d11.h"
#else
#include "vk.h"
#endif

class Engine {
    std::vector<UINT> sizes;
    UINT scratch=0,weights=0;
public:
    Device d;
    DeviceInfo info{};
    std::vector<Pass> passes;
    UINT mode=0;
    bool encoding=false, highPerformance=true;

    void initialize(const std::filesystem::path& path) {
        auto t=now_ms();
        auto f=open_binary(path);
        UINT bytes=read_graph(f.get(),sizes,passes);
        info.fileRead=now_ms()-t;
        auto data=read_weights(f.get(),bytes);
        UINT copyBytes=0;
        for (UINT i=0;i<passes.size();++i) {
            Pass p=passes[i];
            UINT extra=NoBuffer;
            copyBytes=std::max(copyBytes,select_kernel(p,i,UINT(passes.size()),passes,mode,false,extra));
        }
        scratch=UINT(sizes.size());
        if (copyBytes) sizes.push_back(copyBytes);
        weights=UINT(sizes.size());
        sizes.push_back(bytes);
        for (UINT n:sizes) info.residentBytes+=n;
        t=now_ms();
        d.create(highPerformance,*std::max_element(sizes.begin(),sizes.end()));
        info.device=now_ms()-t;
        info.localBudget=d.dedicated_vram;
        t=now_ms();
        d.pipelines();
        info.psos=now_ms()-t;
        t=now_ms();
        d.allocate(sizes);
        info.allocate=now_ms()-t;
        auto constants=data.get();
        t=now_ms();
        d.upload(weights,constants.get(),bytes);
        info.upload=now_ms()-t;
    }
    Timings execute(UINT begin,UINT end,UINT in,const void* data,UINT inBytes,UINT out,void* dest,UINT outBytes) {
#ifdef _WIN32
        if(benchmarking) {
            SYSTEM_POWER_STATUS ac{};
            require(GetSystemPowerStatus(&ac) && ac.ACLineStatus==1,"AC is not online");
        }
#endif
        require(begin<=end && end<=passes.size(),"pass range");
        require(!inBytes || (data && inBytes<=sizes.at(in)),"input bounds");
        require(!outBytes || (dest && outBytes<=sizes.at(out)),"output bounds");
        d.begin(in,data,inBytes);
        for(UINT i=begin;i<end;++i) {
            Pass p=passes[i];
            UINT extra=NoBuffer;
            UINT copy=select_kernel(p,i,end,passes,mode,encoding,extra);
            auto slot=[&](UINT n) {return n==NoBuffer?p.in:n;};
            d.dispatch(p,{p.in,slot(p.aux),slot(p.skip),weights,slot(extra),copy?scratch:p.out});
            if(copy) d.copy(p.out,scratch,copy);
        }
        return d.finish(out,dest,outBytes);
    }
};
