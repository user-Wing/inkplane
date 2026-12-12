from pathlib import Path
import os,subprocess,sys

here=Path(__file__).resolve().parent
native=here.parent
build=native/'build'
ctx=native/'context.hlsl'
vec=native/'vector.hlsl'
nn=native/'neural.hlsl'
fxc=os.environ.get('FXC','fxc.exe')
dxc=os.environ.get('DXC','dxc.exe')
kernels=[(i,ctx,e,[]) for i,e in enumerate(['matmul','depthwise','permute','entropy_state','restore_y','restore_z'])]
kernels += [(8,ctx,'present_rgb16',[]),(9,vec,'projection',[]),
            (12,native/'window_attention.hlsl','windowed',[]),(13,vec,'projection',['PACKED_TILE=1']),
            (14,vec,'last_rgb',[])]
kernels += [(i,nn,e,[]) for i,e in enumerate(('quant_z','quant_y','wide','spatial'),16)]
kernels += [(15,native/'resample.hlsl','resample',[]),
            (20,native/'resample.hlsl','resample',['UPSAMPLE=1'])]

for backend in sys.argv[1:] or ['d11','vk','address']:
    assert backend in ('d11','vk','address')
    out=build/backend
    out.mkdir(parents=True,exist_ok=True)
    blobs={}
    fallback=[] if backend=='d11' else [(21,vec,'fused_attention',['PORTABLE_ATTN=1'])]
    for index,src,entry,defines in kernels+fallback:
        dst=out/(str(index)+'.bin')
        args=[fxc,'/nologo','/T','cs_5_0','/E',entry,'/O3','/Fo',dst,'/Qstrip_reflect','/Qstrip_debug'] if backend=='d11' else [
            dxc,'-spirv','-fspv-target-env=vulkan1.1','-fvk-u-shift','5','0','-fspv-entrypoint-name=main',
            '-T','cs_6_0','-E',entry,'-O3','-Fo',dst]
        if backend=='address':
            args[2]='-fspv-target-env=vulkan1.2'
            args.append('-DIPL_VK_ADDRESS=1')
        subprocess.run([*args,*['-D'+d for d in defines],src],check=True)
        blobs[index]=dst.read_bytes()
        print(backend,index,entry,len(blobs[index]),flush=True)
    with (out/'shaders.h').open('w') as f:
        for i,b in blobs.items():
            f.write(f'alignas(4) static const unsigned char shader{i}[]={{\n')
            for j in range(0,len(b),64):
                f.write(','.join(map(str,b[j:j+64]))+',\n')
            f.write('};\n')
        f.write('static const struct {const unsigned char* code; size_t size;} kernels[]={\n')
        for i in range(max(blobs)+1):
            f.write(f'{{shader{i},sizeof(shader{i})}},\n' if i in blobs else '{},\n')
        f.write('};\n')
