// Recode the 60 x 36 x 256 N17R hyperprior using the native static rANS tables.
#include "rans_fast.cpp"

constexpr int plane=60*36, countZ=256*plane;
struct Counts { unsigned n[2]={1,1}; };

// Both directions visit the same causal contexts. Save binary intervals in
// forward order, then push them onto the rANS stack in reverse order.
struct Bits {
    std::unique_ptr<Decoder> reader;
    std::vector<uint32_t> events;
    bool take(Counts& c,bool value,Counts* parent=nullptr) {
        unsigned a=c.n[0],b=c.n[1];
        if (parent) {
            unsigned p=parent->n[0],q=parent->n[1];
            a=(a-1)*(p+q)+16*p;
            b=(b-1)*(p+q)+16*q;
        }
        unsigned cut=std::clamp(unsigned((uint64_t(a)<<16)/(a+b)),1u,65535u);
        if (!reader) events.push_back(cut+(unsigned(value)<<16));
        else {
            unsigned rem=reader->state&65535;
            value=rem>=cut;
            if (!reader->advance((reader->state>>16)*(value?65536-cut:cut)+rem-(value?cut:0)))
                throw std::runtime_error("Truncated hyperprior");
        }
        c.n[value]+=2;
        if (parent) parent->n[value]+=2;
        return value;
    }
    int flush(unsigned char* dst,int capacity) {
        std::vector<uint32_t> words(events.size()+2);
        auto end=words.data()+words.size(),p=end;
        Rans64State state=RANS64_L;
        for (auto it=events.rbegin();it!=events.rend();++it) {
            unsigned cut=*it&65535;
            bool one=*it>>16;
            Rans64EncPut(&state,&p,one?cut:0,one?65536-cut:cut,16);
        }
        Rans64EncFlush(&state,&p);
        int bytes=int((end-p)*4);
        if (bytes>capacity) return 0;
        std::memcpy(dst,p,bytes);
        return bytes;
    }
};

static void visit(Bits& stream,int* data,const unsigned char* mask,const Tables& table) {
    int order[256],activity[plane]={},seen=0;
    for (int i=0;i<256;++i) order[i]=i;
    std::stable_sort(order,order+256,[&](int a,int b){return table.rows[a].zeroFreq<table.rows[b].zeroFreq;});
    for (int c:order) {
        if (!(mask[c>>3]&(1<<(c&7)))) continue;
        int* v=data+c*plane;
        Counts nz[20],parent[5],sign[3],mag[2][15];
        int active=0;
        for (int j=0;j<plane;++j) {
            int left=j%60?v[j-1]:0,up=j>=60?v[j-60]:0;
            int ul=j>=60 && j%60?v[j-61]:0,ur=j>=60 && j%60!=59?v[j-59]:0;
            int nn=(left!=0)+(up!=0)+(ul!=0)+(ur!=0);
            int scaled=activity[j]*plane;
            bool edge=j<60 || j>=plane-60 || j%60==0 || j%60==59;
            int bin=edge?3:seen<plane?0:3*scaled<2*seen?1:2*scaled>3*seen?2:0;
            if (!stream.take(nz[nn+5*bin],v[j]!=0,parent+nn)) continue;
            ++active;
            ++activity[j];
            int vote=left+up+ul+ur;
            bool neg=stream.take(sign[(vote>0)+2*(vote<0)],v[j]<0);
            bool big=std::abs(left)>1 || std::abs(up)>1;
            int m=1;
            while (stream.take(mag[big][m-1],std::abs(v[j])>m))
                if (++m>15) throw std::runtime_error("Invalid hyperprior magnitude");
            v[j]=neg?-m:m;
        }
        if (!active) throw std::runtime_error("Invalid hyperprior mask");
        seen+=active;
    }
}

extern "C" __declspec(dllexport) int hyperTranscode(const int* data,int size,const unsigned char* src,
                                                    int n,unsigned char* dst,int capacity,int unpack) try {
    if (size<8 || data[0]!=256 || data[1]<3 || data[1]>65537 || size<8+1024*(data[1]+2)) return 0;
    auto sizes=data+2+data[1]*256;
    std::unique_ptr<Tables> table(fast_tables(data+2,sizes,sizes+256,256,data[1]));
    if (!table || n<8 || capacity<8) return 0;
    std::vector<int> index(countZ),symbols(countZ);
    for (int i=0;i<countZ;++i) index[i]=i/plane;
    Bits stream;
    if (unpack) {
        if (n<40) return 0;
        stream.reader.reset(fast_dec_open(table.get(),src+32,n-32));
        if (!stream.reader) return 0;
        visit(stream,symbols.data(),src,*table);
        if (fast_dec_finish(stream.reader.get())) return 0;
        std::unique_ptr<Encoder> enc(fast_enc_open(table.get(),countZ));
        if (fast_enc_append(enc.get(),index.data(),symbols.data(),countZ)) return 0;
        size_t bytes=0;
        auto p=fast_enc_flush(enc.get(),&bytes);
        if (!p || bytes>size_t(capacity)) return 0;
        std::memcpy(dst,p,bytes);
        return int(bytes);
    }
    if (capacity<40) return 0;
    std::unique_ptr<Decoder> dec(fast_dec_open(table.get(),src,n));
    if (fast_dec_read(dec.get(),index.data(),symbols.data(),countZ) || fast_dec_finish(dec.get())) return 0;
    std::memset(dst,0,32);
    for (int i=0;i<countZ;++i) {
        if (symbols[i]<-15 || symbols[i]>15) return 0;
        if (symbols[i]) dst[(i/plane)>>3]|=1<<((i/plane)&7);
    }
    visit(stream,symbols.data(),dst,*table);
    int bytes=stream.flush(dst+32,capacity-32);
    return bytes?bytes+32:0;
} catch (...) {return 0;}
