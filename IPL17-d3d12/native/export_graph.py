"""Build the shared 4K analysis, entropy and synthesis schedule for N17B and N17F."""
from dataclasses import dataclass
import struct

import numpy as np
import torch

DOWN, QUANT = 15, 16
W, H, C = 240, 144, 320
ZW, ZH, ZC = 60, 36, 256
RGB_W, RGB_H = 3840, 2160
MM, DW, MAP, SELECT, MERGE, Z, QK, AV, PRESENT = range(9)
POINT, PARTIAL, UP, LAST = range(4)
ROUND_IN, SPLIT, LEAKY, ADD_BF, ADD_F32, TILE_IN, TILE_OUT, CONCAT = (1 << i for i in range(8))
ROUND_BEFORE_BIAS = 1 << 8
MAP_ADD = 1
NONE = 0xffffffff


@dataclass(frozen=True)
class Tensor:
    id: int
    c: int
    h: int
    w: int
    bf: bool

    @property
    def p(self):
        return self.h*self.w


def bf16(value):
    return value.detach().to(torch.bfloat16).view(torch.int16).numpy().astype('<i2',copy=False)


class Graph:
    def __init__(self, model):
        self.model = model
        self.constants = bytearray()
        self.weight_cache = {}
        self.ops = []
        self.size = []
        self.born = []
        self.used = []
        self.context_rounding = True
        self.symbols = self.tensor(1,1,1382400, external=True)

    def blob(self, values):
        start = len(self.constants)
        assert start % 4 == 0
        self.constants.extend(np.ascontiguousarray(values).tobytes())
        if len(self.constants) % 4:
            self.constants.extend(b'\0'*(4-len(self.constants)%4))
        return start

    def tensor(self, c, h, w, bf=False, external=False):
        t = Tensor(len(self.size),c,h,w,bf)
        self.size.append(4*c*h*w)
        self.born.append(-1 if external else len(self.ops))
        self.used.append(-1 if external else len(self.ops))
        return t

    def use(self, t):
        self.used[t.id] = max(self.used[t.id], len(self.ops))

    def emit(self, op, dst, a, b=None, c=None, *, w=0, h=0, cin=0, cout=0, kind=0, flags=0,
             offset=0, count=0, split=0, weight=0, p0=0, p1=0, p2=0, p3=0,
             gx=1, gy=1, gz=1):
        for value in (dst,a,b,c):
            if value is not None:
                self.use(value)
        assert max(gx,gy,gz) <= 65535 and min(gx,gy,gz) > 0
        self.ops.append((op, *(t.id if t is not None else NONE for t in (a,b,c,dst)),gx,gy,gz,
                         w,h,cin,cout,kind,flags,offset,count,split,weight,p0,p1,p2,p3))

    def weights_for(self, layer, kind):
        key = (layer, kind)
        if key in self.weight_cache:
            return self.weight_cache[key]
        w, b = bf16(layer.weight), bf16(layer.bias)
        if kind == UP:
            rows = (w.reshape(layer.in_channels,-1), np.repeat(b,4))
        elif kind == LAST:
            rows = []
            for fy in range(2):
                for fx in range(2):
                    ordered = w[:,:,1-fy::2,1-fx::2].transpose(0,2,3,1)
                    rows.extend((np.pad(ordered,((0,0),(0,0),(0,0),(0,1))),np.pad(b,(0,1))))
        elif kind == 'dw':
            rows = (w,b)
        else:
            rows = (w.reshape(layer.out_channels,-1).T,b)
        assert all(v.size % 2 == 0 for v in rows)
        base = len(self.constants)
        for row in rows:
            self.blob(row)
        self.weight_cache[key] = base
        return base

    def mm(self, layer, src, *, kind=POINT, suffix=None, residual=None, leaky=False,
           dst=None, offset=0, n=None, temp_in=False, temp_out=False):
        cin = layer.in_channels
        cout = 4 if kind == LAST else layer.out_channels
        spatial = suffix if suffix is not None else residual if temp_in else src
        p = spatial.p
        n = p if n is None else n
        flags = 0 if src.bf and (suffix is None or suffix.bf) else ROUND_IN
        if self.context_rounding:
            flags |= ROUND_BEFORE_BIAS
        if suffix is not None:
            flags |= SPLIT
            if suffix.c+src.c == cin:
                flags |= CONCAT
            else:
                assert suffix.c == cin
        if residual is not None:
            flags |= ADD_BF if residual.bf else ADD_F32
        if leaky:
            flags |= LEAKY
        if temp_in:
            flags |= TILE_IN
        if temp_out:
            flags |= TILE_OUT
        if dst is None:
            if kind in (UP,LAST):
                dst = self.tensor(layer.out_channels, spatial.h*2, spatial.w*2, True)
            else:
                dst = self.tensor(cout,spatial.h,spatial.w,not bool(flags&ADD_F32))
        span = 32768
        if n > span:
            assert not (temp_in or temp_out)
        base = self.weights_for(layer,kind)
        for k in range(0,n,span):
            count = min(span,n-k)
            self.emit(MM,dst,src,suffix,residual,w=spatial.w,h=spatial.h,cin=cin,cout=cout,kind=kind,
                      flags=flags,offset=offset+k,count=count,split=src.c,weight=base,
                      gx=(count+31)//32,gy=(cout*(4 if kind==UP else 1)+31)//32,gz=4 if kind==LAST else 1)
        return dst

    def pconv(self, block, src, tiled=False):
        small = self.mm(block.branch[0].pconv,src,kind=PARTIAL)
        if not tiled:
            high = self.mm(block.branch[1],small,suffix=src,leaky=True)
            return self.mm(block.branch[3],high,residual=src)
        dest = self.tensor(src.c,src.h,src.w,True)
        tile = 16384
        for at in range(0,src.p,tile):
            n = min(tile,src.p-at)
            hidden = self.tensor(block.branch[1].out_channels,1,n,True)
            self.mm(block.branch[1],small,suffix=src,leaky=True,dst=hidden,offset=at,n=n,temp_out=True)
            self.mm(block.branch[3],hidden,residual=src,dst=dest,offset=at,n=n,temp_in=True)
        return dest

    def dwconv(self, block, src):
        layer = block.branch[0]
        assert layer.groups == src.c and layer.kernel_size == (3,3)
        dst = self.tensor(src.c,src.h,src.w,True)
        self.emit(DW,dst,src,w=src.w,h=src.h,cin=src.c,count=src.c*src.p,
                  flags=0 if src.bf else ROUND_IN,weight=self.weights_for(layer,'dw'),
                  gx=(src.p+127)//128,gy=src.c)
        high = self.mm(block.branch[1],dst,leaky=True)
        return self.mm(block.branch[3],high,residual=src)

    def permute(self, x, h, w, address, other=None, other_address=0):
        dst = self.tensor(x.c,h,w,x.bf and other is None)
        self.emit(MAP,dst,x,other,w=w,h=h,cin=x.c,count=dst.c*dst.p,weight=address,
                  flags=MAP_ADD if other is not None else 0,p0=x.p,p1=other.p if other else 0,
                  p2=other_address,gx=(dst.p+127)//128,gy=dst.c)
        return dst

    def make_addresses(self):
        dtype,device = torch.float32,torch.device('cpu')
        args = (dtype,device)
        n = self.model
        full = torch.arange(1,1+8*H*W,dtype=dtype).reshape(1,8,H,W)
        s1at = n.get_mask_for_s1(1,8,H,W,*args)
        s2at = n.get_mask_for_s2(1,8,H,W,*args)
        r2at = n.get_mask_for_rec_s2(1,8,H//2,W//2,*args)
        small2 = torch.arange(1,1+8*H//2*W//2,dtype=dtype).reshape(1,8,H//2,W//2)
        small1 = torch.arange(1,1+8*H//4*W//4,dtype=dtype).reshape(1,8,H//4,W//4)
        maps = {
            's2': n.get_s1_s2_with_mask(full,s2at,1,8,H//2,W//2,8),
            's1': n.get_s1_s2_with_mask(small2,r2at,1,8,H//4,W//4,4),
            'rec1': n.recon_for_s2_s3(small1,r2at,1,8,H//2,W//2,*args),
            'rec2': n.recon_for_s2_s3(small2,s2at,1,8,H,W,*args),
            'rest2': n.get_s2_hyper_with_mask(full,s1at,s2at,r2at,1,8,H//2,W//2,*args),
            'rest3': n.get_s3_hyper_with_mask(full,s2at,1,8,H,W,*args),
        }
        self.maps = {key:self.blob((value.numpy().astype('<u4')-1)) for key,value in maps.items()}
        self.masks = []
        for fold, masks in ((2,n.get_mask_two_parts(1,8,H//4,W//4,*args)),
                            (4,n.get_mask_four_parts(1,8,H//2,W//2,*args)[1:]),
                            (8,n.get_mask_eight_parts(1,8,H,W,*args)[2:])):
            for mask in masks:
                folded = mask.reshape(fold,8//fold,mask.shape[-2],mask.shape[-1])
                assert torch.all(folded.sum(dim=0) == 1)
                self.masks.append((fold,self.blob(folded.argmax(dim=0).numpy().astype('<u4'))))

    def attention(self, layer, current, previous):
        q = self.mm(layer.conv_q,current)
        k = self.mm(layer.conv_k,previous)
        v = self.mm(layer.conv_v,previous)
        skip = self.mm(layer.conv_out,current)
        width = layer.window_size
        assert layer.num_heads == 32 and layer.head_dim == 20 and width in (4,8)
        p, h, w = current.p,current.h,current.w
        a = self.tensor(width*width,h*32,w,True)
        self.emit(QK,a,q,k,w=w,h=h,count=p,p0=width,gx=p,gy=32)
        out = self.tensor(640,h,w,True)
        self.emit(AV,out,a,v,skip,w=w,h=h,count=p,p0=width,gx=(p+127)//128,gy=640)
        return out

    def analysis(self):
        src = self.tensor(1, 1, RGB_W*RGB_H*3//2, external=True)
        for branch in (self.model.g_a.branch, self.model.h_a.branch):
            for layer in branch:
                if isinstance(layer, torch.nn.Conv2d):
                    # The first convolution reads RGB16 and pads to 2304 rows.
                    h,w = (1152,1920) if layer.in_channels==3 else (src.h//2,src.w//2)
                    out = self.tensor(layer.out_channels,h,w,True)
                    self.emit(DOWN,out,src,w=w,h=h,cin=layer.in_channels,cout=out.c,
                              count=h*w,kind=layer.kernel_size[0],weight=self.weights_for(layer,'down'),
                              gx=(h*w+63)//64,gy=(out.c+63)//64)
                    src = out
                else:
                    src = self.pconv(layer,src,tiled=True)
            if branch is self.model.g_a.branch:
                full = src
        assert (src.c,src.h,src.w)==(ZC,ZH,ZW)
        z = self.tensor(ZC,ZH,ZW)
        self.emit(QUANT,z,src,w=ZW,h=ZH,cin=ZC,gx=17,gy=ZC,
                  weight=self.blob(self.model.means_hyper.detach().numpy().astype('<f4')))
        medium = self.permute(full,H//2,W//2,self.maps['s2'])
        small = self.permute(medium,H//4,W//4,self.maps['s1'])
        self.use(z)
        return {W: full, W//2: medium, W//4: small}

    def hs(self, x):
        for i,layer in enumerate(self.model.h_s.branch):
            x = self.mm(layer,x,kind=UP) if i in (0,4) else self.pconv(layer,x)
        return x

    def make(self,hyper_s3=False):
        self.make_addresses()
        inputs = self.analysis()
        m = self.model
        assert all(torch.all(p==1) for p in m.adaptive_params_list)
        zmean = self.blob(m.means_hyper.detach().numpy().astype('<f4',copy=False))
        z = self.tensor(ZC,ZH,ZW)
        self.emit(Z,z,self.symbols,w=ZW,h=ZH,cin=ZC,count=z.c*z.p,weight=zmean,gx=(z.p+127)//128,gy=z.c)
        hyper = self.hs(z)
        assert (hyper.h,hyper.w,hyper.c)==(H,W,640)
        s2 = self.permute(hyper,H//2,W//2,self.maps['s2'])
        prev = self.permute(s2,H//4,W//4,self.maps['s1'])
        thresholds = self.blob(m.scale_table.numpy()[:-1].astype('<f4'))
        assert m.scale_table.numel()==60
        y = None
        labels = ('s1','s2','s3')
        for i,(fold,mask) in enumerate(self.masks):
            if i in (2,5):
                tr = 1 if i==2 else 2
                h,w = (H//2,W//2) if i==2 else (H,W)
                y = self.permute(y,h,w,self.maps[f'rec{tr}'])
                if hyper_s3 and i==5:
                    prev = self.permute(hyper,h,w,self.maps['rest3'])
                else:
                    prev = self.permute(prev,h,w,self.maps[f'rec{tr}'],hyper,self.maps[f'rest{tr+1}'])
                    prev = self.mm(m.context_net[tr-1],prev)
            raw = prev
            predict = i!=0 and (not hyper_s3 or i<5)
            attend = predict and i!=(4 if hyper_s3 else 10)
            if predict:
                stage = 0 if i==1 else 1 if i<=4 else 2
                local = i if stage==0 else i-(2 if stage==1 else 5)
                adapt = getattr(m,f'y_spatial_prior_adaptor_list_{labels[stage]}')[local-1]
                prior = m.y_spatial_prior_s3 if stage==2 else m.y_spatial_prior_s1_s2
                x = self.mm(adapt,prev,suffix=y)
                # Autocast stage wrappers return FP32. DWConvRB residual additions then
                # stay FP32, though every convolution itself takes/returns BF16.
                x = Tensor(x.id,x.c,x.h,x.w,False)
                for layer in list(prior.branch_1)+list(prior.branch_2)[:-1]:
                    x = self.dwconv(layer,x)
                raw = self.mm(prior.branch_2[-1],x)
                if attend:
                    prev = self.attention(getattr(m,f'attn_{labels[stage]}'),raw,prev)
            n = C//fold*raw.p
            packet = self.tensor(2,1,n)
            self.emit(SELECT,packet,raw,inputs[raw.w],w=raw.w,h=raw.h,cin=C//fold,count=n,weight=mask,
                      p0=thresholds,p1=fold,gx=(raw.p+127)//128,gy=C//fold)
            self.use(packet)
            if attend:
                self.use(prev)
            updated = self.tensor(C,raw.h,raw.w)
            self.emit(MERGE,updated,raw,self.symbols,y,w=raw.w,h=raw.h,cin=C,count=C*raw.p,
                      weight=mask,flags=0 if y is None else 1,p0=fold,gx=(raw.p+127)//128,gy=C)
            y = updated
            self.use(y)
        self.context_rounding = False
        for i,layer in enumerate(m.g_s.branch):
            if i==15:
                y = self.mm(layer,y,kind=LAST)
            elif i in (0,9,12):
                y = self.mm(layer,y,kind=UP)
            else:
                y = self.pconv(layer,y,tiled=True)
        self.rgb = self.tensor(1,1,RGB_W*RGB_H*3//2)
        assert (y.c,y.h,y.w)==(3,2304,RGB_W)
        words = self.rgb.p
        for at in range(0,words,128*32768):
            self.emit(PRESENT,self.rgb,y,w=y.w,h=y.h,count=words,offset=at,p0=72,
                      gx=(min(128*32768,words-at)+127)//128)
        self.use(self.rgb)

    def allocate(self):
        sizes, busy, mapping = [], [], []
        for i,(need,born,used) in enumerate(zip(self.size,self.born,self.used,strict=True)):
            free = [j for j,end in enumerate(busy) if end < born]
            exact = [j for j in free if need <= sizes[j] <= need*2]
            near = [j for j in free if sizes[j] < need <= sizes[j]*2]
            if exact:
                slot = min(exact,key=sizes.__getitem__)
            elif near:
                slot = max(near,key=sizes.__getitem__)
                sizes[slot] = need
            else:
                slot = len(sizes)
                sizes.append(need)
                busy.append(-2)
            mapping.append(slot)
            busy[slot] = used
        return sizes,mapping

    def write(self, path):
        sizes,slots=self.allocate()
        with path.open('wb') as f:
            f.write(struct.pack('<4s5I',b'ICTX',1,len(sizes),len(self.ops),len(self.constants),22))
            f.write(np.array(sizes,dtype='<u4').tobytes())
            for op,a,b,c,dst,*args in self.ops:
                ids=[slots[t] if t!=NONE else NONE for t in (a,b,c,dst)]
                assert ids[-1] not in ids[:-1]
                f.write(struct.pack('<22I',op,*ids,*args))
            f.write(self.constants)
