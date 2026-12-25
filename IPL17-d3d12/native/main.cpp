#define IPL_STANDALONE
static bool benchmarking=false;
#if defined(IPL_D3D11) || defined(IPL_VULKAN)
#include "portable/engine.h"
#else
#include "engine.cpp"
#endif
#ifdef _WIN32
#include <wincodec.h>
#include <bcrypt.h>
#else
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
#endif
#include <filesystem>
#include <iostream>
#include <iomanip>
#include "rans64.h"
namespace entropy {
#ifndef _WIN32
#define __declspec(x)
#endif
#include "rans_fast.cpp"
#ifndef _WIN32
#undef __declspec
#endif
}
namespace fs=std::filesystem;
using Bytes=std::vector<unsigned char>;
using Digest=std::array<unsigned char,32>;
constexpr UINT RGB=3840*2160*6, ZN=256*36*60, YN=320*144*240;
static Digest digest(const void* data,UINT size) {
    Digest hash{};
#ifdef _WIN32
    require(BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,(PUCHAR)data,size,hash.data(),32)==0,"SHA256");
#else
    require(SHA256(static_cast<const unsigned char*>(data),size,hash.data()),"SHA256");
#endif
    return hash;
}
static Bytes readFile(const fs::path& p) {
    auto f=open_binary(p.c_str());
    require(!fseek(f.get(),0,SEEK_END),"seek input");
    auto n=ftell(f.get());
    require(n>0 && n<=128*1024*1024,"missing or oversized input");
    Bytes v(static_cast<size_t>(n));
    require(!fseek(f.get(),0,SEEK_SET) && fread(v.data(),1,v.size(),f.get())==v.size(),"read input");
    return v;
}
static void save(const fs::path& p,const Bytes& v) {
    std::ofstream f(p,std::ios::binary);
    require(bool(f.write((const char*)v.data(),v.size()).flush()),"write output");
}
static Bytes pixels(const fs::path& p) {
    if (p.extension()==L".rgb16") {
        auto v=readFile(p);
        require(v.size()==RGB,"expected 3840x2160 RGB16LE");
        return v;
    }
#ifdef _WIN32
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    WICPixelFormatGUID format{};
    UINT w=0,h=0;
    require(SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory))) &&
            SUCCEEDED(factory->CreateDecoderFromFilename(p.c_str(),nullptr,GENERIC_READ,WICDecodeMetadataCacheOnDemand,&decoder)) &&
            SUCCEEDED(decoder->GetFrame(0,&frame)) && SUCCEEDED(frame->GetSize(&w,&h)) &&
            w==3840 && h==2160 && SUCCEEDED(frame->GetPixelFormat(&format)) &&
            format==GUID_WICPixelFormat48bppRGB,"expected 3840x2160 RGB16 PNG");
    Bytes data(RGB);
    require(SUCCEEDED(frame->CopyPixels(nullptr,w*6,RGB,data.data())),"WIC RGB16");
    return data;
#else
    throw std::runtime_error("expected .rgb16 input on Linux");
#endif
}
static std::unique_ptr<entropy::Tables> tables(std::ifstream& f,UINT expected) {
    UINT n=0,pitch=0;
    f.read((char*)&n,4).read((char*)&pitch,4);
    require(n==expected && pitch>=3 && pitch<=65537,"table header");
    std::vector<int> data(n*(pitch+2));
    require(bool(f.read((char*)data.data(),data.size()*4)),"read CDF");
    std::unique_ptr<entropy::Tables> t(entropy::fast_tables(data.data(),data.data()+n*pitch,
                                                       data.data()+n*(pitch+1),n,pitch));
    require(bool(t),"invalid CDF");
    return t;
}

#ifdef IPL_LINALG
constexpr char FullProfile[]="N17L", GrayProfile[]="N17D", ColorProfile[]="N17R";
#else
constexpr char FullProfile[]="N17B", GrayProfile[]="N17G", ColorProfile[]="N17C";
#endif
struct Header {
    char magic[4]={'N','1','7',FullProfile[3]};
    UINT zBytes=0,yBytes=0;
    Digest payload{}, indexes[11]{}, latent{};
};
static_assert(sizeof(Header)==428);
// 552960 z symbols fit in 22 bits of byte count. Zero high bits mean legacy q=1.
constexpr UINT ZBits=22;
static UINT encodeStep(std::string& action) {
    if (action.compare(0,7,"encode:")!=0) return 100;
    auto value=action.substr(7);
    require(!value.empty() && value.size()<=3 && value.find_first_not_of("0123456789")==std::string::npos,
            "expected encode:25 through encode:800");
    action="encode";
    return std::stoul(value);
}

struct Result {
    double analysis=0,context=0,synthesis=0,transfer=0,cpu=0,wall=0;
    UINT submits=0;
    void print(const char* tag) const {
        std::cout<<",\""<<tag<<"\":{\"wall_ms\":"<<wall<<",\"analysis_gpu_ms\":"<<analysis
                 <<",\"context_gpu_ms\":"<<context<<",\"synthesis_gpu_ms\":"<<synthesis
                 <<",\"transfer_gpu_ms\":"<<transfer<<",\"rans_ms\":"<<cpu<<",\"submits\":"<<submits<<"}";
    }
};

#if defined(_WIN32) && !defined(IPL_WARP)
#define IPL_TENSOR
#include "dynamic.h"
#endif

class Codec {
    Engine engine;
    std::unique_ptr<entropy::Tables> zt,yt;
    std::vector<int> zi,packet,latent;
    std::vector<int> pendingPacket;
    bool fast=false, smallGpu=false;
    UINT start=0,quant=0,synthesis=0;
    std::vector<UINT> selects;
    UINT rgbBytes=RGB,zCount=ZN,yCount=YN;
    void indexPasses() {
        auto& ops=engine.passes;
        selects.clear();
        for(UINT i=0;i<ops.size();++i) {
            if(ops[i].kernel==16) quant=i;
            if(ops[i].kernel==5) start=i;
            if(ops[i].kernel==3) selects.push_back(i);
        }
        require(start>quant && selects.size()==11 && ops.back().kernel==8,"wrong graph");
        synthesis=selects.back()+2;
    }
#ifdef IPL_TENSOR
    std::vector<Pass> full;
    UINT activeW=0,activeH=0,activeChannels=0;
    void resize(UINT w,UINT h,UINT channels) {
        if(w==activeW && h==activeH && channels==activeChannels) return;
        require((!w && !h) || (w && h && w<=3840 && h<=2160),"invalid tensor canvas");
        if(full.empty()) full=engine.passes;
        engine.passes=w?tensorSchedule(full,w,h,channels):full;
        indexPasses();
        auto a=engine.passes[start].args;
        UINT area=a[0]*a[1];
        zCount=256*area;
        yCount=320*16*area;
        rgbBytes=w?((w*h*channels+1)/2)*4:RGB;
        for(UINT i=0;i<zCount;++i) zi[i]=i/area;
        activeW=w; activeH=h; activeChannels=channels;
    }
#endif
public:
    Codec(const fs::path& dir,UINT mode,bool low,bool reduced):zi(ZN),packet(2*YN/8),latent(YN) {
#ifdef IPL_LINALG
        require(!reduced && !low && mode==253,"N17L requires full model, mode 253 and high-performance GPU");
#endif
        std::ifstream f(dir/L"tables.bin",std::ios::binary);
        zt=tables(f,256);
        yt=tables(f,60);
        for (UINT i=0;i<ZN;++i) zi[i]=i/2160;
        engine.highPerformance=!low;
        engine.mode=mode;
        fast=reduced;
#ifdef IPL_LINALG
        engine.initialize((dir/L"matrix.pack").c_str());
#else
        engine.initialize((dir/(fast?L"fast.pack":L"teacher.pack")).c_str());
#endif
        smallGpu=low || engine.d.dedicated_vram<4ull*1024*1024*1024;
        auto& ops=engine.passes;
        if(smallGpu) {
            // Bound individual dense dispatches without changing the accumulation order.
            std::vector<Pass> chunks;
            for(auto op:ops) {
                if(op.kernel==0 && op.args[4]==0 && !(op.args[5]&96) && op.args[7]>4096) {
                    for(UINT at=0;at<op.args[7];at+=4096) {
                        Pass part=op;
                        part.args[6]+=at;
                        part.args[7]=std::min(4096u,op.args[7]-at);
                        part.groupsX=(part.args[7]+31)/32;
                        chunks.push_back(part);
                    }
                } else chunks.push_back(op);
            }
            ops.swap(chunks);
        }
        indexPasses();
        auto& d=engine.info;
#if defined(IPL_LINALG)
        constexpr auto backend="d3d12-linalg";
#elif defined(IPL_WARP)
        constexpr auto backend="cpu";
#elif defined(IPL_D3D11)
        constexpr auto backend="d3d11";
#elif defined(IPL_VULKAN)
        constexpr auto backend="vulkan";
#else
        constexpr auto backend="d3d12";
#endif
        std::cout<<std::fixed<<std::setprecision(4)<<"{"
#ifdef IPL_TENSOR
                 <<"\"tensor_version\":"<<(!fast?1:0)<<","
#ifdef IPL_LINALG
                 <<"\"compact_header\":true,\"sparse_z\":true,"
#endif
#endif
                 <<"\"backend\":\""<<backend<<"\",\"adapter\":\""<<engine.d.adapter_name
                 <<"\",\"mode\":"<<mode<<",\"device_ms\":"<<d.device<<",\"pso_ms\":"<<d.psos
                 <<",\"alloc_ms\":"<<d.allocate<<",\"staging_ms\":"<<d.fileRead<<",\"upload_ms\":"<<d.upload
                 <<",\"resident_bytes\":"<<d.residentBytes<<",\"budget_bytes\":"<<d.localBudget<<"}"<<std::endl;
    }

    Bytes run(bool encode,const Bytes& input,Result& stats,UINT step=100,UINT w=0,UINT h=0,UINT channels=0,bool sparse=false) {
#ifdef IPL_TENSOR
        resize(w,h,channels);
#endif
        const UINT RGB=rgbBytes,ZN=zCount,YN=yCount;
        if(encode) require(input.size()==RGB,"wrong tensor length");
        double begin=now_ms();
        engine.encoding=encode;
        auto& ops=engine.passes;
        Header hdr;
        const char* profile=w?(channels==3?ColorProfile:GrayProfile):fast?"N17F":FullProfile;
        hdr.magic[3]=profile[3];
        const bool compact=!encode && profile==ColorProfile && profile[3]=='R' &&
                           input.size()>=4 && !std::memcmp(input.data(),"N17S",4);
        const size_t headerBytes=compact?76:sizeof(hdr);
        Digest fullHeader{};
        if(!encode) {
            require(input.size()>=headerBytes,"short stream");
            if(compact) {
                std::memcpy(&hdr,input.data(),44);
                hdr.magic[3]='R';
                std::memcpy(fullHeader.data(),input.data()+44,32);
            } else std::memcpy(&hdr,input.data(),sizeof(hdr));
            step=hdr.zBytes>>ZBits;
            if(!step) step=100;
            hdr.zBytes&=(1u<<ZBits)-1;
            require(!std::memcmp(hdr.magic,profile,4) && headerBytes+size_t(hdr.zBytes)+hdr.yBytes==input.size(),
                    "expected matching native profile, not legacy IPB");
            require(digest(input.data()+headerBytes,hdr.zBytes+hdr.yBytes)==hdr.payload,"payload mismatch");
        }
        require(step>=25 && step<=800,"expected quantization step 25 through 800");
        const float gain=100.f/step, interval=step/100.f;
        for(UINT i:selects) {
            require(ops[i+1].kernel==4,"expected restore_y after quant_y");
            std::memcpy(&ops[i].args[12],&gain,4);
            std::memcpy(&ops[i+1].args[13],&interval,4);
        }
        auto gpu=[&](UINT from,UINT to,UINT slot,const void* data,UINT size,void* dst,UINT bytes) {
            UINT out=to==start?ops[quant].out:ops[to-1].out;
            for(UINT a=from;a<to;) {
                UINT b=to;
                if(smallGpu) {
                    b=std::min(to,a+3);
                    if(b<to && (ops[b-1].kernel==6 || (ops[b-1].kernel==0 && (ops[b-1].args[5]&64)))) ++b;
                }
                auto times=engine.execute(a,b,slot,data,a==from?size:0,out,dst,b==to?bytes:0);
                a=b;
                ++stats.submits;
                stats.transfer+=times.gpuRead+times.gpuUpload;
                (to<=start?stats.analysis:from>=synthesis?stats.synthesis:stats.context)+=times.gpuCompute;
            }
        };
        Bytes output(encode?sizeof(hdr):RGB);
        std::unique_ptr<entropy::Encoder> enc;
        std::unique_ptr<entropy::Decoder> dec;
        auto open=[&](entropy::Tables* t,UINT count,UINT offset,UINT length) {
            if(encode) enc.reset(entropy::fast_enc_open(t,count));
            else dec.reset(entropy::fast_dec_open(t,input.data()+headerBytes+offset,length));
            require(enc || dec,"rANS open");
        };
        auto process=[&](const int* idx,int* symbols,UINT n) {
            double t=now_ms();
            int rc=encode?entropy::fast_enc_append(enc.get(),idx,symbols,n):
                          entropy::fast_dec_read(dec.get(),idx,symbols,n);
            require(rc==0,entropy::fast_error());
            stats.cpu+=now_ms()-t;
        };
        auto finish=[&](UINT& bytes) {
            double t=now_ms();
            if(encode) {
                size_t n=0;
                auto data=(const unsigned char*)entropy::fast_enc_flush(enc.get(),&n);
                require(data && n<=UINT_MAX,"rANS flush");
                output.insert(output.end(),data,data+n);
                bytes=UINT(n);
            } else require(!entropy::fast_dec_finish(dec.get()),"rANS trailing data or invalid state");
            stats.cpu+=now_ms()-t;
        };
        if(encode) gpu(0,start,ops[0].in,input.data(),RGB,packet.data(),ZN*4);
        if(sparse) {
            require(encode && w==3840 && h==2160 && channels==3 && ZN==256*60*36,"expected UHD RGB hyperprior");
            // Filter only isolated unit symbols. Both the Y contexts and the bitstream use this Z.
            std::vector<int> z(packet.begin(),packet.begin()+ZN);
            for(UINT i=0;i<ZN;++i) {
                if(std::abs(z[i])!=1) continue;
                UINT j=i%(60*36);
                if((j%60 && z[i-1]) || (j%60<59 && z[i+1]) ||
                   (j>=60 && z[i-60]) || (j<60*35 && z[i+60])) continue;
                packet[i]=0;
            }
        }
        open(zt.get(),ZN,0,hdr.zBytes);
        process(zi.data(),packet.data(),ZN);
        finish(hdr.zBytes);
        open(yt.get(),YN,hdr.zBytes,hdr.yBytes);
        UINT from=start,n=ZN;
        int* symbols=packet.data();
        if(encode && pendingPacket.empty()) pendingPacket.resize(packet.size());
        std::future<void> pending;
        for(UINT i=0;i<11;++i) {
            UINT end=selects[i]+1,next=ops[end-1].args[7];
            gpu(from,end,ops[start].in,symbols,n*4,packet.data(),next*(encode?8:4));
            n=next;
            from=end;
            // Encoding already has the symbols. GPU and rANS may read them together.
            if(encode) {
                if(pending.valid()) pending.get();
                packet.swap(pendingPacket);
                symbols=pendingPacket.data()+n;
                pending=std::async(std::launch::async,[&,i,n,symbols] {
                    hdr.indexes[i]=digest(pendingPacket.data(),n*4);
                    process(pendingPacket.data(),symbols,n);
                    if(i==10) finish(hdr.yBytes);
                });
                continue;
            }
            auto key=digest(packet.data(),n*4);
            if(compact) hdr.indexes[i]=key;
            else if(key!=hdr.indexes[i]) throw std::runtime_error("CDF mismatch before decoding y"+std::to_string(i));
            symbols=packet.data()+n;
            process(packet.data(),symbols,n);
        }
        if(!encode) finish(hdr.yBytes);
        gpu(from,synthesis,ops[start].in,symbols,n*4,latent.data(),YN*4);
        if(!encode) {
            // Verify the CPU copy in parallel with synthesis, before publishing any pixels.
            auto hash=std::async(std::launch::async,[&]{return digest(latent.data(),YN*4);});
            gpu(synthesis,UINT(ops.size()),0,nullptr,0,output.data(),RGB);
            if(compact) {
                // Check all eleven index digests and the latent together before returning pixels.
                hdr.latent=hash.get();
                std::memcpy(&hdr.zBytes,input.data()+4,4);
                require(digest(&hdr,sizeof(hdr))==fullHeader,"N17S header mismatch");
            } else require(hdr.latent==hash.get(),"latent mismatch");
        } else {
            hdr.latent=digest(latent.data(),YN*4);
            pending.get();
            hdr.payload=digest(output.data()+sizeof(hdr),hdr.zBytes+hdr.yBytes);
            require(hdr.zBytes<(1u<<ZBits),"z stream too large");
            if(step!=100) hdr.zBytes|=step<<ZBits;
            std::memcpy(output.data(),&hdr,sizeof(hdr));
        }
        stats.wall=now_ms()-begin;
        return output;
    }
};

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
#else
int main(int argc,char** argv) try {
#endif
    double entry=now_ms();
#ifdef IPL_LINALG
    require(argc>=2,"linalg_codec encode|decode|bench input output [repeats] or session (N17L only)");
#else
    require(argc>=2,"ipl17 encode|encode-fast|decode|bench|bench-fast input output [repeats] [mode] [low] or session|session-fast");
#endif
    std::wstring action=fs::path(argv[1]).wstring();
    bool reduced=action==L"encode-fast" || action==L"bench-fast" || action==L"session-fast";
    if(reduced) action.resize(action.size()-5);
#ifdef _WIN32
    require(SUCCEEDED(CoInitializeEx(nullptr,COINIT_MULTITHREADED)),"COM init");
    wchar_t path[32768];
    GetModuleFileNameW(nullptr,path,32768);
#else
    auto path=fs::read_symlink("/proc/self/exe");
#endif
    if(action==L"session") {
        bool low=argc==3 && fs::path(argv[2])=="low";
        require(argc==2 || low,"session [low] takes UTF-8 jobs on stdin");
        Codec codec(fs::path(path).parent_path(),253,low,reduced);
        std::string line;
        while(std::getline(std::cin,line)) {
            double begin=now_ms();
            auto a=line.find('\t'),b=line.find('\t',a+1);
            auto job=line.substr(0,a);
            bool sparse=job.rfind("encode-sparse:",0)==0;
            if(sparse) job.erase(6,7);
            auto step=encodeStep(job);
            bool encode=job=="encode";
            require((encode || job=="decode") && a<b && b!=std::string::npos,"expected action TAB input TAB output");
#ifdef IPL_TENSOR
            if(!reduced && line[a+1]=='@') {
                UINT w=0,h=0,n=0,channels=0;
                require(sscanf(line.c_str()+a+2,"%u,%u,%u,%u",&w,&h,&n,&channels)==4 &&
                        (channels==1 || channels==3) &&
                        w && h && w<=3840 && h<=2160 && n && n<=64u*1024*1024,"tensor job bounds");
                auto name=line.substr(b+1);
                require(name.rfind("IPL17-",0)==0,"invalid mapping name");
                std::unique_ptr<void,decltype(&CloseHandle)> mapping(
                    OpenFileMappingA(FILE_MAP_ALL_ACCESS,FALSE,name.c_str()),CloseHandle);
                require(bool(mapping),"open shared tensor");
                std::unique_ptr<void,decltype(&UnmapViewOfFile)> view(
                    MapViewOfFile(mapping.get(),FILE_MAP_ALL_ACCESS,0,0,64u*1024*1024),UnmapViewOfFile);
                require(bool(view),"map shared tensor");
                auto data=static_cast<unsigned char*>(view.get());
                Result stats;
                auto output=codec.run(encode,Bytes(data,data+n),stats,step,w,h,channels,sparse);
                require(output.size()<=64u*1024*1024,"tensor output too large");
                std::memcpy(data,output.data(),output.size());
                std::cout<<"{\"file_ms\":"<<now_ms()-begin<<",\"bytes\":"<<output.size();
                stats.print(sparse?"encode-sparse":job.c_str());
                std::cout<<"}"<<std::endl;
                continue;
            }
#endif
            auto src=fs::u8path(line.substr(a+1,b-a-1)),dst=fs::u8path(line.substr(b+1));
            require(!fs::exists(dst),"output already exists");
            Result stats;
            auto input=encode?pixels(src):readFile(src);
            require(!sparse,"sparse Z requires a dynamic tensor");
            auto output=codec.run(encode,input,stats,step);
            save(dst,output);
            std::cout<<"{\"file_ms\":"<<now_ms()-begin<<",\"bytes\":"<<(encode?output.size():input.size());
            stats.print(job.c_str());
            std::cout<<"}"<<std::endl;
        }
        return 0;
    }
    require(argc>=4,"expected input and output");
    auto job=fs::path(action).string();
    auto step=encodeStep(job);
    action=fs::path(job).wstring();
    benchmarking=action==L"bench";
    require(benchmarking || action==L"encode" || action==L"decode","unknown operation");
    int repeats=argc>4?std::stoi(argv[4]):3;
    UINT mode=argc>5?std::stoi(argv[5]):253;
    bool low=argc>6 && fs::path(argv[6])=="low";
    require(repeats>=0 && repeats<=100 && (mode==29 || mode==61 || mode==125 || mode==253),"invalid options");
    fs::path src=argv[2],dst=argv[3];
    fs::path render=dst;
    render+=".rgb16";
    require(!fs::exists(dst) && (!benchmarking || !fs::exists(render)),"output already exists");
    auto future=std::async(std::launch::async,[&]{
#ifdef _WIN32
        require(SUCCEEDED(CoInitializeEx(nullptr,COINIT_MULTITHREADED)),"worker COM");
#endif
        auto data=action==L"decode"?readFile(src):pixels(src);
#ifdef _WIN32
        CoUninitialize();
#endif
        return data;
    });
    if(action==L"decode") {
        char magic[4];
        std::ifstream f(src,std::ios::binary);
        require(bool(f.read(magic,4)) && (!std::memcmp(magic,FullProfile,4) ||
                !std::memcmp(magic,"N17F",4)),"unknown profile, legacy IPB requires CUDA");
        reduced=magic[3]=='F';
    }
    Codec codec(fs::path(path).parent_path(),mode,low,reduced);
    auto input=future.get();
    double ready=now_ms();
    Bytes saved,reference;
    for(int i=0;i<=(benchmarking?repeats:0);++i) {
        Result enc,dec;
        Bytes code,rgb;
        if(action!=L"decode") code=codec.run(true,input,enc,step);
        if(benchmarking || action==L"decode") rgb=codec.run(false,benchmarking?code:input,dec);
        double end=now_ms();
        if(i==0) {
            saved=std::move(code);
            reference=std::move(rgb);
            save(dst,action==L"decode"?reference:saved);
            if(benchmarking) save(render,reference);
        } else require(code==saved && rgb==reference,"unstable output");
        std::cout<<"{\"iteration\":"<<i<<",\"bytes\":"<<(action==L"decode"?input.size():saved.size())
                 <<",\"setup_ms\":"<<ready-entry<<",\"entry_to_result_ms\":"<<end-entry;
        if(action!=L"decode") enc.print("encode");
        if(action!=L"encode") dec.print("decode");
        std::cout<<"}"<<std::endl;
    }
    return 0;
#if !defined(IPL_D3D11) && !defined(IPL_VULKAN)
} catch(const D3D12Unavailable& e) {
    std::cerr<<e.what()<<std::endl;
    return 12;
#endif
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
