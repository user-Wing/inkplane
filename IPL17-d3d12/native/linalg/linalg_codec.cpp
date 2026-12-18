#define IPL_LINALG
#define NOMINMAX
#include <windows.h>
#include <stdexcept>
#include "sdk.h"
#include "repack.h"
#include "project.h"
#include "expand.h"
#include "contract.h"
#include "analysis_expand.h"
#include "analysis_contract.h"
#include "synthesis_expand.h"
#include "synthesis_contract.h"
#include "context_project.h"
#include "up.h"

template<class Op> static bool matrixPass(const Op& p) {
    return p.kernel==0 && !p.args[13] && p.args[4]==0 && p.args[2]%16==0 &&
           p.args[3]%64==0 && p.args[7]%64==0;
}
// Depthwise -> expand -> contract. Keep full-frame intermediates in BF16.
// Each projection may have more than one spatial dispatch.
template<class Ops,class Sizes> static void markPackedChains(Ops& ops,Sizes& sizes) {
    // The t136bf v2 schedule uses slots 2/4 for the 96-channel BF16 planes.
    constexpr UINT plane=1920*1152*96*4;
    if (sizes.size()!=26 || ops.size()!=2594 || sizes[2]!=plane || sizes[4]!=plane)
        throw std::runtime_error("expected t136bf matrix schedule");
    sizes[2]=sizes[4]=plane/2;
    // Context K/V fit between the last analysis read and first synthesis write.
    for (UINT from:{24u,25u}) {
        UINT to=from==24?2:4;
        bool live=false,done=false;
        for (auto& op:ops) {
            auto reads=[&](UINT slot) { return op.in==slot || op.aux==slot || op.skip==slot; };
            bool context=reads(from) || op.out==from;
            if ((context && (done || op.out==to || sizes[from]>sizes[to])) ||
                ((context || live) && reads(to)))
                throw std::runtime_error("overlapping context storage");
            if (live && op.out==to) { live=false; done=true; }
            if (context) {
                live=true;
                for (auto slot:{&op.in,&op.aux,&op.skip,&op.out}) if (*slot==from) *slot=to;
            }
        }
    }
    sizes.resize(24);
    for (size_t i=0;i<ops.size();++i) {
        auto& op=ops[i];
        if (op.kernel==0 && op.args[4]==1) op.groupsY=(op.args[3]+47)/48;
        if (matrixPass(op) && (op.args[5]&64))
            op.args[10]=i+1==ops.size() || !matrixPass(ops[i+1]);
        // Split projections have a planar input and no preceding depthwise pass.
        if (matrixPass(op) && op.args[5]==262) {
            size_t j=i+1;
            while (j<ops.size() && ops[j].args[5]==262) ++j;
            const size_t end=j+(j-i);
            if (end>ops.size()) throw std::runtime_error("missing split contraction");
            for (size_t k=i;k<j;++k) {
                auto &a=ops[k], &b=ops[j+k-i];
                if (!matrixPass(a) || !matrixPass(b) || b.args[5]!=264 || a.out!=b.in ||
                    a.args[3]!=b.args[2] || a.args[6]!=b.args[6] || a.args[7]!=b.args[7])
                    throw std::runtime_error("invalid split contraction");
                a.args[5]|=1024;
                b.args[5]|=512;
            }
            i=end-1;
            continue;
        }
        if (ops[i].kernel!=1) continue;
        size_t j=i+1;
        for (;j<ops.size() && ops[j].kernel==0 && ops[j].args[5]==260;++j) {}
        size_t end=2*j-i-1;
        if (j==i+1 || end>ops.size()) continue;
        bool ok=true;
        for (size_t k=i+1;k<j;++k) {
            auto &a=ops[k], &b=ops[j+k-i-1];
            ok &= matrixPass(a) && matrixPass(b) && a.in==ops[i].out && b.in==a.out &&
                  a.args[2]==960 && a.args[3]==1920 && b.args[2]==1920 && b.args[3]==960 &&
                  b.args[5]==272 && a.args[6]==b.args[6] && a.args[7]==b.args[7];
        }
        if (!ok) continue;
        if (op.args[0]%4 || op.args[0]*op.args[1]%64 || op.args[2]!=960 || op.args[5]!=1)
            throw std::runtime_error("expected packed 960-channel depthwise projection");
        op.groupsX=op.args[0]*op.args[1]/64;
        op.groupsY=op.args[2]/16;
        ops[i].args[5]|=1024;
        for (size_t k=i+1;k<end;++k) ops[k].args[5]|=k<j?1536:512;
    }
    // Once the 2560-channel expansion is packed, FP32 24-channel planes dominate slot 3.
    sizes[3]=plane/4;
}
#include "../main.cpp"
