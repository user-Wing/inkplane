"""Build the entropy-only overlay on the frozen CPU decoder, outside the product tree."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
expanded = sys.argv[1:] == ["hundred"]
B = ROOT / "build/residual" / ("entropy6" if expanded else "entropy")
B.mkdir(parents=True, exist_ok=True)
for folder in ("src", "uhd/common", "uhd/pipe"):
    for f in (ROOT / folder).iterdir():
        if f.suffix in (".inc", ".cpp", ".h", ".hpp", ".hlsl"):
            shutil.copyfile(f, B/f.name)

def edit(name, *changes):
    f = B/name
    text = f.read_text(encoding="utf8")
    for key, new in changes:
        assert text.count(key) == 1, key
        text = text.replace(key, new)
    f.write_text(text, encoding="utf8")

# Keep all syntax and the original compact side information, replace only the arithmetic streams.
edit("compact_header.inc",
     ("if (replace) {", "if (!repacked.empty() && enc) for(auto& v:repacked) bits=max(bits,HeaderCoder::width(int(v.size())));\n  if (replace) {"),
     ("const V* sub=replace ?", "const V* sub=enc && !repacked.empty() ? &repacked.at(&j-jobs.data()) : replace ?"))
edit("ink_speed.cpp",
     ('#include "compact_header.inc"', 'static vector<V> repacked;\n#include "compact_header.inc"'),
     ("    if(swift)p.io.swift.init", """
    if(researchMode){
      ck(!mixed && !target && !adaptive);
      mix=make_unique<ColorMix>(int(p.io.p.size()));
      mix->model=researchMode;
      mix->pitch=luma?w:w/2;
      if(researchMode==3) mix->image=referencePlane.data()+sourcePos(w,h,job,0);
      mix->width=job.rect.w; mix->height=job.rect.h;
      p.io.mixAdjust=mix.get();
      encoder=make_unique<AC>(true,V{},1);
      p.io.calibratedOut=encoder.get();
    }
    if(swift)p.io.swift.init"""),
     ("    p.run();", """    p.run();
    if(researchMode){
      encoder->flushEnc();
      repacked.at(&job-jobs.data())=move(encoder->b);
    }"""),
     ("  if (cfl) cflPlanes(recon.data()", "  if(syntaxOnly)return {};\n  if (cfl) cflPlanes(recon.data()"),
     ("  const bool lift=stream[3]", "  if(researchMode) repacked.resize(jobs.size());\n  const bool lift=stream[3]"),
     ('    else if (argc == 5 && command == "dec")', """
    else if (argc==7 && command=="transcode"){
      InkLayout layout{}; V icc;
      auto packet=loadFile(argv[3]);
      researchMode=stoi(argv[2]);
      if(!researchMode){
        reverseStream=true;
        researchMode=packet.at(0);
        packet.erase(packet.begin());
      }
      ck(researchMode>=1 && researchMode<=3 && packet.size()>14);
      int hdr = !memcmp(packet.data(),"IPW2",4) ? 5 : 0;
      if (!memcmp(packet.data()+hdr,"IPF1",4)) hdr+=5;
      ck(packet.size()>hdr+14 && !memcmp(packet.data()+hdr,"ICRJ",4));
      syntaxOnly=string(argv[6])=="-";
      if(researchMode==3) referencePlane=readRaster(argv[4],pictureSize(3840,2160));
      auto pic=decodeFrame(packet,4,layout,icc);
      auto frame=compactPacket(V(packet.begin()+hdr,packet.end()),false);
      auto out=compactPacket(frame,true,packet.at(hdr+14)>>7,nullptr,true);
      out.insert(out.begin(),packet.begin(),packet.begin()+hdr);
      if(!reverseStream) out.insert(out.begin(),uint8_t(researchMode));
      saveFile(argv[5],out);
      if(!syntaxOnly) saveFile(argv[6],pic);
    }
    else if (argc == 5 && command == "dec")"""))
edit("ipc1.cpp",
     ('#include "color_mix.inc"', """static V referencePlane;
static bool reverseStream=false,syntaxOnly=false;
static int researchMode=0;
#include "color_mix.inc\""""),
     ("      if (!calibratedOut) pr=adjusted;", "      decodePr=pr; if (!calibratedOut || reverseStream) pr=adjusted;"),
     ("    int adjusted=0;", "    unsigned decodePr=0;\n    int adjusted=0;"),
     ("calibratedOut->calibratedBit(x,adjusted);", "calibratedOut->calibratedBit(x,reverseStream?decodePr:adjusted);"),
     ("    const int entryBin=int(io.tape.size());", """
    if(researchMode){
      auto& ctx=*io.mixAdjust;
      ctx.valid=false;
      if(researchMode==3 && x>=0 && y>=0 && x+bw<=ctx.width && y+bh<=ctx.height && !groupMacro && !large){
        int samples[1024],unit[1024];
        for(int j=0;j<bh;++j)for(int i=0;i<bw;++i){
          auto at=ctx.image+2*((y+j)*ctx.pitch+x+i);
          samples[j*bw+i]=int(at[0])+256*int(at[1])-512;
          unit[j*bw+i]=1;
        }
        fwdTx(bw,bh,0,samples,ctx.base,unit);
        ctx.valid=true;
      }
    }
    const int entryBin=int(io.tape.size());"""),
     ("      io.bucket = B_SIG;\n      if (k != last", """
      if(researchMode>=2){
        auto& ctx=*io.mixAdjust;
        int near=int(u+1<bw && levels[idx+1])+int(v+1<bh && levels[idx+bw])+int(u+1<bw && v+1<bh && levels[idx+bw+1]);
        ctx.freq=min(15,(u*32/bw+v*32/bh)/4);
        ctx.axis=(u>v)+2*flat;
        ctx.density=min(7,16*nonzero/(last-k+4));
        ctx.shape=near+4*(int(run>0)+2*blockBand);
        ctx.guide=ctx.valid?ctx.base[idx]:0;
      }
      io.bucket = B_SIG;
      if (k != last"""),
     ("      levels[idx] = uint8_t(min(model", "      if(researchMode && !adaptive) ++nonzero;\n      levels[idx] = uint8_t(min(model"))
edit("color_mix.inc",
     ("  bool vectorMix=false;", """
  int model=0, pitch=0, width=0,height=0, base[1024];
  unsigned freq=0,axis=0,density=0,shape=0;
  bool valid=false;
  int guide=0;
  const uint8_t* image=nullptr;
  bool vectorMix=false;"""),
     ("    auto& o=tables();", """
    if(model>=2 && (b==B_SIG || b==B_LEVEL || b==B_SIGN)){
      const unsigned mag=abs(guide);
      const unsigned g=(mag>0)+(mag>2)+(mag>5)+(mag>12)+(mag>32)+(mag>80);
      keys[1]=hash((c*16+freq)*4+axis);
      keys[2]=hash(c*8+density);
      keys[3]=hash(c*32+shape);
      keys[4]=hash(((c*16+freq)*8+density)*32+shape);
      keys[5]=hash((c*16+freq)*8+(history&7));
      if(model==3){
        keys[5]=hash((c*8+g)*16+freq);
        keys[6]=hash((c*8+g)*8+density);
        keys[7]=hash((c*8+g)*2+(guide<0));
      }
    }
    auto& o=tables();"""))

cmd = r"""@echo off
if exist "..\..\..\..\Shared\env.cmd" call "..\..\..\..\Shared\env.cmd" || exit /b 1
set FLAGS=/nologo /O2 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I..\..\..\zlib
for %%s in (viewport activity fine) do fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh %%s_shader.h /Vn %%sShader %%s.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh oriented_fit_shader.h /Vn orientedFitShader oriented_fit.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E reduce /Fh oriented_reduce_shader.h /Vn orientedReduceShader oriented_fit.hlsl || exit /b 1
cl %FLAGS% /arch:AVX512 /c inverse_avx512.cpp quant512.cpp || exit /b 1
cl %FLAGS% /arch:AVX2 /c pipe.cpp asset.cpp activity.cpp direct3d.cpp || exit /b 1
pushd ..\..\..\uhd\pipe
rc /nologo /fo "..\..\build\residual\entropy\prior.res" prior.rc || exit /b 1
popd
cl %FLAGS% /arch:AVX2 ink_speed.cpp prior.res pipe.obj asset.obj activity.obj direct3d.obj inverse_avx512.obj quant512.obj /Fe:entropy.exe /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll ..\..\..\src\inkz.lib
"""
if expanded:
    # Only the probability model carries over. The original coder still restarts per tile.
    edit("ink_speed.cpp",
         ("researchMode<=3", "researchMode<=6"),
         ("auto pic=decodeFrame(packet,4,layout,icc);", "auto pic=decodeFrame(packet,researchMode>=4?1:4,layout,icc);"),
         ("  const auto decodeJob =", "  array<unique_ptr<ColorMix>,3> probBank;\n  const auto decodeJob ="),
         ("      mix->model=researchMode;", """      if(researchMode>=4 && probBank[job.component]){
        mix=move(probBank[job.component]);
        mix->local.resize(p.io.p.size());
      }
      mix->model=researchMode;"""),
         ("      encoder->flushEnc();\n      repacked", """      if(researchMode>=4) probBank[job.component]=move(mix);
      encoder->flushEnc();
      repacked"""))
    edit("ipc1.cpp",
         ("        ctx.guide=ctx.valid", """        if(researchMode>=5){
          int r=u+1<bw?levels[idx+1]:0,d=v+1<bh?levels[idx+bw]:0;
          ctx.ring=min(7,r+d)+8*(int(u==0)+2*int(v==0)+4*(u>v));
          ctx.shell=min(7,8*k/(last+1))+8*min(7,8*last/(bw*bh));
          ctx.run=run+4*min(3,hot/2);
        }
        ctx.guide=ctx.valid"""),
         ("    if (rich) std::fill_n(signs", "    if (rich || researchMode>=5) std::fill_n(signs"),
         ("      if (rich) signs[idx]=", "      if (rich || researchMode>=5) signs[idx]="),
         ("      int sign=enc && srcLevel<0;", """      if(researchMode>=5) io.mixAdjust->signs=(rs+1)+3*(ds+1)+9*(m>1);
      int sign=enc && srcLevel<0;"""))
    edit("color_mix.inc",
         ("  int guide=0;", "  int guide=0;\n  unsigned ring=0,shell=0,run=0,signs=0;"),
         ("      if(model==3){", """      if(model>=5){
        keys[3]=hash((c*16+run)*64+ring);
        keys[4]=hash((c*8+density)*64+shell);
        keys[5]=hash(((b*16+band)*16+freq)*64+ring);
        keys[6]=hash((b*64+shell)*64+ring);
        keys[7]=hash((c*16+freq)*16+run);
        if(b==B_SIGN){
          keys[2]=hash((c*16+freq)*18+signs);
          keys[5]=hash(signs*64+ring);
          keys[6]=hash((signs*4+axis)*16+freq);
        }
      }
      if(model==3){"""),
         ("rnd(features[j]*err,65536)", "rnd(features[j]*err,model==6?262144:65536)"))
    cmd = cmd.replace(r"\entropy\prior.res",r"\entropy6\prior.res")
(B/"compile.cmd").write_text(cmd)
subprocess.run(["cmd","/c","compile.cmd"], cwd=B, check=True)
