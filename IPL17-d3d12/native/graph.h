#pragma once
// One schedule and identical tile selection for DXIL, DXBC and SPIR-V.
constexpr UINT NoBuffer = UINT_MAX;

struct Pass {
    UINT kernel, in, aux, skip, out, groupsX, groupsY, groupsZ;
    UINT args[14];
};
static_assert(sizeof(Pass) == 22*sizeof(UINT));

struct Timings {
    double hostUpload, record, wait, hostRead, gpuUpload, gpuCompute, gpuRead;
};

struct DeviceInfo {
    double device, psos, allocate, fileRead, upload;
    UINT64 residentBytes, localUsage, localBudget;
    UINT luidLow;
    LONG luidHigh;
};

static UINT read_graph(FILE* file,std::vector<UINT>& sizes,std::vector<Pass>& passes) {
    UINT head[6]{};
    require(fread(head,sizeof(head),1,file)==1,"packed graph header");
#ifdef IPL_LINALG
    constexpr UINT version=2; // Offline 16x16 BF16 tiles, original layout for fallback passes.
#else
    constexpr UINT version=1;
#endif
    require(head[0]==0x58544349 && head[1]==version && head[2]>0 && head[2]<512 && head[3]>0 &&
            head[3]<10000 && head[4]>0 && head[4]<=512u*1024*1024 && head[5]==22,"packed graph version");
    sizes.resize(head[2]);
    passes.resize(head[3]);
    require(fread(sizes.data(),sizeof(UINT),sizes.size(),file)==sizes.size() &&
            fread(passes.data(),sizeof(Pass),passes.size(),file)==passes.size(),"packed graph schedule");
    for (const auto& p:passes) {
        require((p.kernel<9 || p.kernel==15 || p.kernel==16) && p.in<sizes.size() && p.out<sizes.size() &&
                (p.aux==NoBuffer || p.aux<sizes.size()) && (p.skip==NoBuffer || p.skip<sizes.size()) &&
                p.in!=p.out && p.aux!=p.out && p.skip!=p.out &&
                p.groupsX && p.groupsX<=65535 && p.groupsY && p.groupsY<=65535 &&
                p.groupsZ && p.groupsZ<=65535,"invalid packed graph dispatch");
    }
    return head[4];
}

static auto read_weights(FILE* file,UINT bytes) {
    return std::async(std::launch::async,[file,bytes] {
        std::unique_ptr<char[]> data(new char[bytes]);
        require(fread(data.get(),1,bytes,file)==bytes && fgetc(file)==EOF && feof(file),"packed graph constants");
        return data;
    });
}

// Fused attention consumes the next pass. A live input can alias its output,
// in which case the caller must copy back from scratch after the dispatch.
static UINT select_kernel(Pass& p,UINT& i,UINT end,const std::vector<Pass>& passes,
                          UINT mode,bool encoding,UINT& extra) {
    if (encoding && p.kernel==3) p.kernel=17;
    if ((mode&128) && p.kernel==0 && (p.args[4]==1 || p.args[4]==2) && p.args[7]%4==0) {
        p.kernel=19;
        p.groupsX=(p.args[7]+127)/128;
    }
#if defined(IPL_LINALG) || defined(IPL_PORTABLE_OPT)
    if (p.kernel==15) {
        p.groupsX=(p.args[7]+127)/128;
        p.groupsY=(p.args[3]+127)/128;
    }
    if (p.kernel==19 && p.args[4]==2 && p.args[3]%32==0) {
#ifdef IPL_LINALG
        p.kernel=29;
#else
        p.kernel=20;
#endif
        p.groupsY=p.args[3]/32;
    }
#endif
#ifdef IPL_LINALG
    if (matrixPass(p)) {
        switch(p.args[5]) {
        case 1796: p.kernel=22; break;
        case 784: p.kernel=23; break;
        case 326: p.kernel=24; break;
        case 296: p.kernel=25; break;
        case 70: p.kernel=26; break;
        case 40: p.kernel=27; break;
        case 256: p.kernel=28; break;
        default: p.kernel=21;
        }
        p.groupsX=p.args[3]/64;
        p.groupsY=p.args[7]/64;
    }
#endif
    bool wideContext=(mode&32) && (p.args[5]&256) && !(p.args[5]&(8|32|64));
    bool wideTile=(mode&64) && (p.args[5]&(32|64));
    if ((wideContext || wideTile) && p.kernel==0 && p.args[4]==0 && p.args[2]%16==0 && p.args[3]%4==0 && p.args[7]%4==0) {
        p.kernel=18;
        p.groupsX=(p.args[7]+127)/128;
        p.groupsY=(p.args[3]+127)/128;
    }
    UINT copyAttention=0;
    const UINT tileMode=mode&3;
    if (p.kernel==0 && p.args[4]==0 && tileMode && p.args[3]%4==0) {
        static constexpr UINT sizeP[]{32,64,32,64},sizeC[]{32,64,64,32};
        p.kernel=8+tileMode;
        p.groupsX=(p.args[7]+sizeP[tileMode]-1)/sizeP[tileMode];
        p.groupsY=(p.args[3]+sizeC[tileMode]-1)/sizeC[tileMode];
        if ((mode&8) && (p.args[5]&96)) {
            require(tileMode==1 && p.args[7]%4==0,"invalid packed tile");
            p.kernel=13;
        }
    }
    if ((mode&16) && p.kernel==0 && p.args[4]==3 && p.args[3]==4 && p.args[5]==0) {
        p.kernel=14;
        p.groupsX=(p.args[7]+127)/128;
        p.groupsY=1;
    }
    if ((mode&4) && p.kernel==6 && i+1<end) {
        const Pass& av=passes[i+1];
        if (av.kernel==7 && av.in==p.out) {
            if (av.out==p.in || av.out==p.aux) copyAttention=p.groupsX*p.groupsY*20*4;
#if defined(IPL_LINALG) || defined(IPL_PORTABLE_OPT)
            const auto window=p.args[10];
            require(window==4 || window==8,"unsupported attention window");
            p.groupsX/=window*window;
#endif
            p.kernel=12;
            p.skip=av.aux;
            p.out=av.out;
            extra=av.skip;
            ++i;
        }
    }
    return copyAttention;
}
