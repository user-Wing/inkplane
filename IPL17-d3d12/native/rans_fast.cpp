#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "rans64.h"

// Use the archived format unchanged. The inverse table gives the first possible
// symbol in a bucket; exact CDF ranges resolve buckets covering several symbols.
constexpr unsigned precision=16, bucketBits=8, bucketCount=1<<bucketBits, bypassBits=4;
constexpr uint32_t bypassTag=0x80000000u;
static thread_local std::string error;

struct Row {
    std::array<uint16_t,bucketCount> inverse{};
    uint32_t first=0;
    uint32_t escape=0;
    int32_t offset=0;
    uint32_t zeroStart=0, zeroFreq=0;
};

struct Tables {
    std::vector<Row> rows;
    std::vector<uint32_t> starts;
    std::vector<Rans64EncSymbol> encoder;
};

struct Decoder {
    const Tables* tables;
    std::vector<uint32_t> words;
    uint64_t state;
    size_t next=2;
    bool failed=false;

    bool advance(uint64_t value) {
        if (value<RANS64_L) {
            if (next>=words.size()) return false;
            value=(value<<32)|words[next++];
            if (value<RANS64_L) return false;
        }
        state=value;
        return true;
    }
    bool bits(uint32_t& value) {
        value=uint32_t(state)&15;
        return advance(state>>bypassBits);
    }
};

struct Encoder {
    const Tables* tables;
    std::vector<uint32_t> symbols;
    std::vector<uint32_t> output;
    size_t first=0;
    bool flushed=false;
};

extern "C" __declspec(dllexport) const char* fast_error() {return error.c_str();}

extern "C" __declspec(dllexport) Tables* fast_tables(const int32_t* cdf,const int32_t* sizes,
                                                    const int32_t* offsets,uint32_t rows,uint32_t pitch) try {
    if (!cdf || !sizes || !offsets || rows==0 || rows>256 || pitch<3 || pitch>(1u<<precision)+1)
        throw std::runtime_error("table geometry");
    auto t=std::make_unique<Tables>();
    t->rows.resize(rows);
    for (uint32_t i=0;i<rows;++i) {
        const auto* c=cdf+size_t(i)*pitch;
        const int n=sizes[i];
        if (n<3 || uint32_t(n)>pitch || c[0]!=0 || c[n-1]!=(1<<precision))
            throw std::runtime_error("CDF row extent");
        Row& r=t->rows[i];
        r.first=uint32_t(t->starts.size());
        r.escape=uint32_t(n)-2;
        r.offset=offsets[i];
        for (int j=0;j<n-1;++j) {
            if (c[j]>=c[j+1]) throw std::runtime_error("non-increasing CDF");
            t->starts.push_back(uint32_t(c[j]));
        }
        t->starts.push_back(1<<precision);
        const int64_t zero=-int64_t(r.offset);
        if (zero>=0 && zero<r.escape) {
            r.zeroStart=c[zero];
            r.zeroFreq=c[zero+1]-c[zero];
        }
        t->encoder.resize(t->starts.size());
        for (int j=0;j<n-1;++j)
            Rans64EncSymbolInit(&t->encoder[r.first+j],uint32_t(c[j]),uint32_t(c[j+1]-c[j]),precision);
        uint32_t j=0;
        for (unsigned b=0;b<bucketCount;++b) {
            while (c[j+1]<=int(b<<(precision-bucketBits))) ++j;
            r.inverse[b]=static_cast<uint16_t>(j);
        }
    }
    return t.release();
} catch (const std::exception& e) {error=e.what();return nullptr;}

extern "C" __declspec(dllexport) void fast_tables_close(Tables* t) {delete t;}

extern "C" __declspec(dllexport) Decoder* fast_dec_open(const Tables* t,const void* bytes,size_t length) try {
    if (!t || !bytes || length<8 || length%4!=0) throw std::runtime_error("rANS payload extent");
    auto d=std::make_unique<Decoder>();
    d->tables=t;
    d->words.resize(length/4);
    std::memcpy(d->words.data(),bytes,length);
    d->state=uint64_t(d->words[0])|(uint64_t(d->words[1])<<32);
    if (d->state<RANS64_L || d->state>=uint64_t(RANS64_L)<<32)
        throw std::runtime_error("invalid rANS initial state");
    return d.release();
} catch (const std::exception& e) {error=e.what();return nullptr;}

extern "C" __declspec(dllexport) void fast_dec_close(Decoder* d) {delete d;}

extern "C" __declspec(dllexport) int fast_dec_read(Decoder* d,const int32_t* index,int32_t* output,size_t n) {
    if (!d || !index || !output || d->failed) return -1;
    const Tables& t=*d->tables;
    for (size_t i=0;i<n;++i) {
        const auto idx=uint32_t(index[i]);
        if (idx>=t.rows.size()) {error="conditional CDF index out of range";d->failed=true;return -1;}
        const Row& r=t.rows[idx];
        const uint32_t cum=uint32_t(d->state)&65535;
        // Most symbols are zero. Preserve the same interval and renormalization.
        if (cum-r.zeroStart<r.zeroFreq) {
            if (!d->advance(uint64_t(r.zeroFreq)*(d->state>>precision)+cum-r.zeroStart)) {
                error="rANS ran past end of payload";d->failed=true;return -1;
            }
            output[i]=0;
            continue;
        }
        unsigned sym=r.inverse[cum>>(precision-bucketBits)];
        const auto* c=t.starts.data()+r.first;
        while (c[sym+1]<=cum) ++sym;
        if (!d->advance(uint64_t(c[sym+1]-c[sym])*(d->state>>precision)+cum-c[sym])) {
            error="rANS ran past end of payload";d->failed=true;return -1;
        }
        int64_t value=sym;
        if (sym==r.escape) {
            uint32_t digits=0;
            if (!d->bits(digits) || digits>8) {error="invalid escape width";d->failed=true;return -1;}
            uint32_t raw=0;
            for (uint32_t j=0;j<digits;++j) {
                uint32_t part;
                if (!d->bits(part)) {error="truncated escape";d->failed=true;return -1;}
                raw|=part<<(j*bypassBits);
            }
            value=(raw&1) ? -int64_t(raw>>1)-1 : int64_t(raw>>1)+r.escape;
        }
        value+=r.offset;
        if (value<INT32_MIN || value>INT32_MAX) {error="invalid escaped value";d->failed=true;return -1;}
        output[i]=int32_t(value);
    }
    return 0;
}

extern "C" __declspec(dllexport) size_t fast_dec_used(const Decoder* d) {return d ? d->next*4 : 0;}
extern "C" __declspec(dllexport) int fast_dec_finish(const Decoder* d) {
    return d && !d->failed && d->next==d->words.size() && d->state==RANS64_L ? 0 : -1;
}

extern "C" __declspec(dllexport) Encoder* fast_enc_open(const Tables* t,size_t expected) try {
    if (!t) throw std::runtime_error("missing encoder tables");
    auto e=std::make_unique<Encoder>();
    e->tables=t;
    e->symbols.reserve(expected);
    return e.release();
} catch (const std::exception& ex) {error=ex.what();return nullptr;}

extern "C" __declspec(dllexport) void fast_enc_close(Encoder* e) {delete e;}

extern "C" __declspec(dllexport) int fast_enc_append(Encoder* e,const int32_t* index,const int32_t* source,size_t n) try {
    if (!e || e->flushed || !index || !source) throw std::runtime_error("encoder input");
    const Tables& t=*e->tables;
    for (size_t i=0;i<n;++i) {
        const auto idx=uint32_t(index[i]);
        if (idx>=t.rows.size()) throw std::runtime_error("encoder CDF index");
        const Row& r=t.rows[idx];
        const int64_t value=int64_t(source[i])-r.offset;
        if (value>=0 && value<r.escape) {
            e->symbols.push_back(r.first+uint32_t(value));
            continue;
        }
        const uint64_t raw=value<0 ? uint64_t(-2*value-1) : uint64_t(2*(value-r.escape));
        if (raw>UINT32_MAX) throw std::runtime_error("encoder escape width");
        unsigned length=0;
        for (auto v=raw;v;v>>=bypassBits) ++length;
        e->symbols.push_back(r.first+r.escape);
        e->symbols.push_back(bypassTag|length);
        for (unsigned j=0;j<length;++j)
            e->symbols.push_back(bypassTag|uint32_t((raw>>(j*bypassBits))&15));
    }
    return 0;
} catch(const std::exception& ex) {error=ex.what();return -1;}

extern "C" __declspec(dllexport) const void* fast_enc_flush(Encoder* e,size_t* bytes) try {
    if (!e || !bytes || e->flushed) throw std::runtime_error("encoder flush");
    e->output.resize(e->symbols.size()+2);
    auto* end=e->output.data()+e->output.size();
    auto* ptr=end;
    Rans64State state;
    Rans64EncInit(&state);
    for (auto it=e->symbols.rbegin();it!=e->symbols.rend();++it) {
        const uint32_t sym=*it;
        if (sym&bypassTag) {
            if (state>=(RANS64_L<<(32-bypassBits))) {
                *--ptr=uint32_t(state);
                state>>=32;
            }
            state=(state<<bypassBits)|(sym&15);
        } else {
            Rans64EncPutSymbol(&state,&ptr,&e->tables->encoder[sym],precision);
        }
    }
    Rans64EncFlush(&state,&ptr);
    e->flushed=true;
    *bytes=size_t(end-ptr)*4;
    return ptr;
} catch(const std::exception& ex) {error=ex.what();return nullptr;}
