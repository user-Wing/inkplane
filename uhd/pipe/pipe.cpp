#define NOMINMAX
#include <windows.h>
#include "pipe.hpp"
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <mutex>
#include <cstring>
namespace pipe2 {
using Clock=std::chrono::steady_clock;
using Addr=unsigned long long;
double threadMs(){
 FILETIME a,b,k,u;
 if(!GetThreadTimes(GetCurrentThread(),&a,&b,&k,&u))throw std::runtime_error("GetThreadTimes");
 auto ticks=[](FILETIME f){return (UINT64(f.dwHighDateTime)<<32)|f.dwLowDateTime;};
 return double(ticks(k)+ticks(u))*.0001;
}
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
static HMODULE driver(){static auto lib=LoadLibraryExA("nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);return lib;}
template<class ...A>static void cu(const char* name,A... args){
 auto lib=driver();
 auto f=lib?reinterpret_cast<int(WINAPI*)(A...)>(GetProcAddress(lib,name)):nullptr;
 int err=f?f(args...):-1;
 if(err)throw std::runtime_error(std::string(name)+"="+std::to_string(err));
}
constexpr size_t seedBytes=(N+N/4)*sizeof(EdgeSeed);
constexpr size_t bytes=W*H*sizeof(Pixel),result=records*sizeof(Pick),matrix=Sz*sizeof(Wide);
static_assert(sizeof(Pick)==8);
// One persistent allocation per batch lane. The second staging region accepts
// reconstruction from the CPU while the source remains available on device.
#include "wide_host.inc"
struct Device {
 void *vote=nullptr,*voteStream=nullptr,*voteEvent=nullptr,*vs=nullptr,*ve=nullptr;
 void* voteHost=nullptr;
 Addr voteBuffer=0,priorModel=0;
 void* estimate=nullptr;
 size_t voteCapacity=0;
 std::mutex voteLock;
 void* lines=nullptr,*macro=nullptr,*packed=nullptr;
 Addr table{},workspace{};
 void *ctx{},*st{},*mod{},*ev[8]{},*screenWide{},*trial{},*cost8{},*rank8{},*cov{},*merge{};
 Addr input{},decoded{},scores{},stats{},picks{},acc{},out{};
 void *hs{},*hr{},*hp{},*hm{};
 char name[128]{};
 void init(){
  cu("cuInit",0u);int n=0,id=-1;cu("cuDeviceGetCount",&n);
  for(int i=0;i<n;++i){
   int major,minor;cu("cuDeviceGetAttribute",&major,75,i);cu("cuDeviceGetAttribute",&minor,76,i);
   if(major==8&&minor==9){id=i;break;}
  }
  if(id<0)throw std::runtime_error("sm_89 unavailable");
  cu("cuDeviceGetName",name,int(sizeof(name)),id);
  cu("cuDevicePrimaryCtxRetain",&ctx,id);activate();
  char path[2048]{};GetModuleFileNameA(nullptr,path,sizeof path);
  std::string file(path);file.resize(file.find_last_of('.'));file+=".cubin";
  cu("cuModuleLoad",&mod,file.c_str());
  cu("cuModuleGetFunction",&macro,mod,"macroDct");
  cu("cuModuleGetFunction",&cost8,mod,"cost8");cu("cuModuleGetFunction",&rank8,mod,"reducePicks");
  cu("cuModuleGetFunction",&cov,mod,"covariance");cu("cuModuleGetFunction",&merge,mod,"collect");
  cu("cuStreamCreate",&st,1u);
  for(auto& e:ev)cu("cuEventCreate",&e,1u);
  auto alloc=[](Addr& ptr,size_t len){cu("cuMemAlloc_v2",&ptr,len);};
  alloc(input,bytes);alloc(decoded,bytes);alloc(scores,N*Modes*4);alloc(stats,N*sizeof(Stats));
  alloc(picks,result+seedBytes);alloc(acc,matrix*64);alloc(out,matrix);
  for(auto h:{&hs,&hr,&hp,&hm})cu("cuMemHostAlloc",h,h==&hp?result+seedBytes:h==&hm?matrix:bytes,0u);
 }
 ~Device(){
  if(!ctx)return;
  try{
   activate();if(st)cu("cuStreamSynchronize",st);
   if(voteStream){
    cu("cuStreamSynchronize",voteStream);
    cu("cuStreamDestroy_v2",voteStream);
   }
   if(voteHost)cu("cuMemFreeHost",voteHost);
   if(voteEvent)cu("cuEventDestroy_v2",voteEvent);
   if(vs)cu("cuEventDestroy_v2",vs);
   if(ve)cu("cuEventDestroy_v2",ve);
   if(priorModel)cu("cuMemFree_v2",priorModel);
   if(voteBuffer)cu("cuMemFree_v2",voteBuffer);
   for(auto h:{hs,hr,hp,hm,packed})if(h)cu("cuMemFreeHost",h);
   for(auto a:{input,decoded,scores,stats,picks,acc,out,table,workspace})if(a)cu("cuMemFree_v2",a);
   for(auto e:ev)if(e)cu("cuEventDestroy_v2",e);
   if(mod)cu("cuModuleUnload",mod);
   if(st)cu("cuStreamDestroy_v2",st);
  }catch(...){}
 }
 void activate(){cu("cuCtxSetCurrent",ctx);}
 void prepare(size_t required){
  activate();
  if(!voteStream){
   cu("cuStreamCreate",&voteStream,1u);
   cu("cuEventCreate",&voteEvent,3u);
   cu("cuEventCreate",&vs,0u);
   cu("cuEventCreate",&ve,0u);
  }
  if(voteCapacity<required){
   if(voteBuffer){cu("cuMemFree_v2",voteBuffer);voteBuffer=0;}
   if(voteHost){cu("cuMemFreeHost",voteHost);voteHost=nullptr;}
   voteCapacity=(required+1048575)&~size_t(1048575);
   cu("cuMemAlloc_v2",&voteBuffer,voteCapacity);
   cu("cuMemHostAlloc",&voteHost,voteCapacity,0u);
  }
 }
 void mark(int i){cu("cuEventRecord",ev[i],st);}
 double delta(int k){float v=0;cu("cuEventElapsedTime",&v,ev[k],ev[k+1]);return v;}
 void wait(Time& z){
  activate();auto t=Clock::now();cu("cuEventSynchronize",ev[4]);z.sync=ms(t);
  z.h2d=delta(0);z.kernel=delta(1);z.reduce=delta(2);z.d2h=delta(3);
 }
 void launch(void* fn,int count,void** a){
  cu("cuLaunchKernel",fn,unsigned((count+127)/128),1u,1u,128u,1u,1u,0u,st,a,(void**)nullptr);
 }
 void upload(Addr ptr,void* host,const void* source,Time& z){
  auto t=Clock::now();activate();memcpy(host,source,bytes);z.stage=ms(t);
  mark(0);cu("cuMemcpyHtoDAsync_v2",ptr,host,bytes,st);mark(1);
 }
 void run(const Pixel* raw,int q,int routing,Time& z,const Matrices* matrices,size_t transfer,int candidate,int screen,bool fitLines){
  if(matrices&&!table){
   activate();
   cu("cuMemAlloc_v2",&table,sizeof(Matrices));
   cu("cuMemAlloc_v2",&workspace,sizeof(WideBank));
   cu("cuMemHostAlloc",&packed,sizeof(WideBank),0u);
   cu("cuMemcpyHtoD_v2",table,matrices,sizeof(Matrices));
  }
  upload(input,hs,raw,z);
  if(routing){
   void* a[]={&input,&q,&scores,&stats};
   launch(cost8,N*128,a);mark(2);
   for(int n:{1,2,4,8}){
    int blend=routing&1032192;
    void* args[]={&scores,&stats,&picks,&n,&input,&blend,&q};
    launch(rank8,(C/n)*(R/n)*32,args);
   }
   if(candidate){
    if(!trial)cu("cuModuleGetFunction",&trial,mod,"candidates");
    mark(6);
    for(int n:{8,16,32}){
     void* args[]={&input,&picks,&scores,&n,&q};
     cu("cuLaunchKernel",trial,unsigned((W/n)*(H/n)),1u,1u,unsigned(n*n/4),1u,1u,0u,st,args,(void**)nullptr);
    }
   }
   mark(5);
   if(matrices){
    void* args[]={&input,&table,&q,&workspace};
    cu("cuLaunchKernel",macro,unsigned(cells64*4),1u,1u,256u,1u,1u,0u,st,args,(void**)nullptr);
   }
   if(screen){
    if(!screenWide)cu("cuModuleGetFunction",&screenWide,mod,"screenWide");
    mark(7);
    void* args[]={&input,&picks,&workspace,&q};
    cu("cuLaunchKernel",screenWide,unsigned(cells64),1u,1u,256u,1u,1u,0u,st,args,(void**)nullptr);
   }
   if(fitLines){
    if(!lines)cu("cuModuleGetFunction",&lines,mod,"fitLines");
    void* params[]={&input,&q,&picks};
    launch(lines,(N+N/4)*32,params);
   }
   mark(3);cu("cuMemcpyDtoHAsync_v2",hp,picks,result+(fitLines?seedBytes:0),st);
   if(matrices)cu("cuMemcpyDtoHAsync_v2",packed,workspace,transfer,st);
  }else{mark(2);mark(3);}
  mark(4);
 }
 void fit(const void* rec,int weight,Time& z){
  upload(decoded,hr,rec,z);
  cu("cuMemsetD8Async",acc,(unsigned char)0,matrix*64,st);
  void* a[]={&input,&decoded,&weight,&acc};launch(cov,(W*H+12)/13,a);mark(2);
  void* b[]={&acc,&out};launch(merge,Sz,b);mark(3);
  cu("cuMemcpyDtoHAsync_v2",hm,out,matrix,st);mark(4);
  wait(z);
 }
};
static void reference(const Pixel* a,int q,std::vector<Pick>& p,int flags){
 std::vector<Stats> f(N);std::vector<unsigned> e(N*Modes);
 p.resize(records);
 for(int j=0;j<N;++j){
  int x=j%C*8,y=j/C*8;
  const auto* b=a+y*W+x;
  f[j]=feature(b);
  if(f[j].hi-f[j].lo<large(7,q/2))continue;
  for(int m=0;m<Modes;++m){
   unsigned r=0;for(int k=0;k<4;++k)r+=part(b,x,y,m,k,q);
   e[j*Modes+m]=(r+2)/4;
  }
 }
 for(int n:{1,2,4,8})for(int j=0;j<R/n;++j)for(int i=0;i<C/n;++i){
  unsigned sc[32];int b=(j*C+i)*n;
  for(int m=0;m<Modes;++m)sc[m]=gather(e.data(),b,m,n);
  auto& pick=p[offset(n*8)+j*(C/n)+i];
  pick=rank(f.data(),sc,b,n);
  if (flags&524288) {
   unsigned low=0; int active=0;
   for (int k=0;k<32;++k) low+=localMinimum(e.data(),b,n,k);
   for (int k=0;k<n*n;++k) {
    const auto& z=f[b+k/n*C+k%n];
    active+=z.hi-z.lo>=large(7,q/2);
   }
   plan(pick,sc[pick.first],low,active,n,q);
  }
  if((flags&49152)&&n<8){
   for(int m=0;m<22;++m)sc[m]=mixSse(a,b,n*8,m);
   chooseMix(pick,sc);
  }
  if((flags&458752)&&(n==2||n==4)){
   for(int m=0;m<32;++m)sc[m]=quadCost(a,b,n*8,q,pick,m);
   pick.split=quadChoice(sc,q);
  }
 }
}
void Frame::begin(const unsigned char* raw,int q){
 src=reinterpret_cast<const Pixel*>(raw);q=minI(128,q);
 if(mode>=2)try{
  static Device resident;
  static bool ready=false;
  static std::string disabled;
  if(!disabled.empty())throw std::runtime_error(disabled);
  if(!ready){
   auto t=Clock::now();
   try{resident.init();ready=true;}catch(const std::exception& e){disabled=e.what();throw;}
   pre.init=ms(t);
  }
  transfer=!wide?0:wide>=4?offsetof(WideBank,big):sizeof(WideBank);
  if ((flags&524288) && !resident.vote)
   cu("cuModuleGetFunction",&resident.vote,resident.mod,"prefixVote");
  gpu=&resident;deviceName=gpu->name;gpu->run(src,q,flags|wide,pre,wide?&matrices:nullptr,transfer,candidate,screen,fitLines);
 }catch(const std::exception& e){
  if(mode==3)throw;
  error=e.what();gpu=nullptr;
 }
 if(flags&&(!gpu||mode==3))reference(src,q,host,flags);
 if(wide&&(!gpu||mode==3)){
  cpuWide=std::make_unique<WideBank>();
  referenceWide(src,matrices,q,cpuWide.get());
 }
}
void Frame::end(){
 if(gpu)gpu->wait(pre);
 if(gpu&&candidate){
  float t=0;cu("cuEventElapsedTime",&t,gpu->ev[6],gpu->ev[5]);trialMs=t;
 }
 if(wide){
  bank=gpu?(const WideBank*)gpu->packed:cpuWide.get();
  if(gpu){
   float ms=0;cu("cuEventElapsedTime",&ms,gpu->ev[5],gpu->ev[3]);dct=ms;
   if(screen){
    cu("cuEventElapsedTime",&ms,gpu->ev[7],gpu->ev[3]);
    screenMs=ms;dct-=ms;
   }
  }
  if(mode==3&&memcmp(bank,cpuWide.get(),transfer))throw std::runtime_error("wide inverse mismatch");
 }
 if(flags){
  picks=gpu?(const Pick*)gpu->hp:host.data();
  if(mode==3&&memcmp(picks,host.data(),result))throw std::runtime_error("GPU proposal mismatch");
  if(mode==3||getenv("INK_PIPE_TRACE")){
   for(size_t i=0;i<result;++i)fingerprint=(fingerprint^((const unsigned char*)picks)[i])*1099511628211ULL;
  }
 }
}
void Frame::vote(SignBatch& batch){
 if(batch.offsets.empty())return;
 std::lock_guard<std::mutex> guard(gpu->voteLock);
 const auto begin=Clock::now();
 size_t a=batch.offsets.size()*4,b=batch.input.size()*4,c=batch.votes.size()*sizeof(unsigned short);
 gpu->prepare(a+b+c);
 Addr off=gpu->voteBuffer,in=off+a,out=in+b;
 void* args[]={&off,&in,&gpu->table,&out};
 auto* host=static_cast<unsigned char*>(gpu->voteHost);
 memcpy(host,batch.offsets.data(),a);
 memcpy(host+a,batch.input.data(),b);
 cu("cuMemcpyHtoDAsync_v2",off,host,a+b,gpu->voteStream);
 cu("cuEventRecord",gpu->vs,gpu->voteStream);
 cu("cuLaunchKernel",gpu->vote,unsigned(batch.offsets.size()),1u,1u,128u,1u,1u,0u,gpu->voteStream,args,(void**)nullptr);
 cu("cuEventRecord",gpu->ve,gpu->voteStream);
 cu("cuMemcpyDtoHAsync_v2",host,out,c,gpu->voteStream);
 cu("cuEventRecord",gpu->voteEvent,gpu->voteStream);
 cu("cuEventSynchronize",gpu->voteEvent);
 memcpy(batch.votes.data(),host,c);
 float elapsed=0;
 cu("cuEventElapsedTime",&elapsed,gpu->vs,gpu->ve);
 signKernel+=elapsed;signWall+=ms(begin);signTransfer+=a+b+c;
}
void Frame::infer(const std::vector<unsigned long long>& bins,const signed char* model,unsigned plane,
                  std::vector<unsigned short>& probabilities){
 if(bins.empty())return;
 std::lock_guard<std::mutex> guard(gpu->voteLock);
 int n=int(bins.size());
 size_t a=bins.size()*sizeof(bins[0]),b=bins.size()*sizeof(probabilities[0]);
 gpu->prepare(a+b);
 if(!gpu->priorModel){
  constexpr size_t length=65536*16+12288;
  cu("cuModuleGetFunction",&gpu->estimate,gpu->mod,"contextBins");
  cu("cuMemAlloc_v2",&gpu->priorModel,length);
  cu("cuMemcpyHtoD_v2",gpu->priorModel,model,length);
  priorBytes+=length;
 }
 Addr in=gpu->voteBuffer,out=in+a;
 auto st=gpu->voteStream;
 void* args[]={&in,&gpu->priorModel,&out,&n,&plane};
 memcpy(gpu->voteHost,bins.data(),a);
 cu("cuMemcpyHtoDAsync_v2",in,gpu->voteHost,a,st);
 cu("cuEventRecord",gpu->vs,st);
 cu("cuLaunchKernel",gpu->estimate,unsigned((n+127)/128),1u,1u,128u,1u,1u,0u,st,args,(void**)nullptr);
 cu("cuEventRecord",gpu->ve,st);
 cu("cuMemcpyDtoHAsync_v2",gpu->voteHost,out,b,st);
 cu("cuEventRecord",gpu->voteEvent,st);
 cu("cuEventSynchronize",gpu->voteEvent);
 memcpy(probabilities.data(),gpu->voteHost,b);
 float elapsed=0;
 cu("cuEventElapsedTime",&elapsed,gpu->vs,gpu->ve);
 priorMs+=elapsed;priorBytes+=a+b;
}
bool Frame::fit(const unsigned char* rec,int weight){
 if(!gpu)return false;
 auto t=Clock::now();gpu->fit(rec,weight,post);memcpy(sums,gpu->hm,matrix);post.wall=ms(t);return true;
}
}
