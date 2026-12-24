"""Progressive DCT correction stream over a lower-rate primary. No reference is needed to decode."""
from struct import Struct
import numpy as np

from bench import samples
from transform import forward, matrix, quant, stream, planes
from models import restore
import joint

HEAD=Struct('<4sBBI')
LAYER=Struct('<BHI')
R=np.sum(np.indices((8,8))**2,axis=0).ravel()
# Low frequencies, mid-band detail, refinement over both bands, and chroma.
POS=[np.flatnonzero(mask) for mask in (R<=5,(R>5)&(R<=34),R<=34,R<=18,R<=18)]


def project(dst,z,band,q):
    # Evaluate inverse transforms only for nonempty blocks. Basis and step are Q14 and Q4.
    n=dst.shape[1]//8
    active=np.flatnonzero(z.any(axis=1))
    delta=(z[active].astype('d')@matrix('dct8')[:,POS[band]].astype('d').T)*(q/16)
    view=dst.reshape(-1,8,n,8).transpose(0,2,1,3)
    j,k=divmod(active,n)
    view[j,k]=(view[j,k]+np.rint(delta).reshape(-1,8,8)).clip(0,1023)


def correct(pic,payload):
    out=pic.copy()
    pos=0
    while pos<len(payload):
        if len(payload)-pos<LAYER.size:
            raise ValueError('Truncated correction header')
        band,q,size=LAYER.unpack_from(payload,pos)
        pos+=LAYER.size
        if band>=len(POS) or not q or size<5 or pos+size>len(payload):
            raise ValueError('Bad correction layer')
        dst=planes(out)[max(0,band-2)]
        z=np.zeros((dst.size//64,len(POS[band])),'<i2')
        stream(z,np.zeros(len(z),'u1'),dst.shape[1]//8,1,payload[pos:pos+size])
        pos+=size
        project(dst,z,band,q)
    return out


def packet(tag,inner,params,payload):
    return HEAD.pack(b'MSR1',tag,len(params),len(inner))+inner+params+payload


def decode(pkt,tmp,read):
    if len(pkt)<HEAD.size:
        raise ValueError('Truncated enhancement header')
    magic,kind,n,k=HEAD.unpack_from(pkt)
    end=HEAD.size+k
    if magic!=b'MSR1' or kind>1 or n not in (0,24) or end+n>len(pkt):
        raise ValueError('Bad enhancement packet')
    p=restore(tmp,pkt[HEAD.size:end])
    y=read(('gain','protected')[kind],p)
    return correct(joint.apply(samples(y),pkt[end:end+n]),pkt[end+n:]).tobytes()


def coeff(error,band):
    return forward(planes(error)[max(0,band-2)],'dct8')[:,POS[band]]


def layer(c,band,budget,weights=None):
    if budget<80:
        return b''
    cols=480 if band<3 else 240
    g=np.zeros(len(c),'u1')
    # Fit the actual range stream to the assigned byte budget. A larger dead zone
    # keeps isolated, low-energy nonzero coefficients from consuming the layer.
    priority=np.abs(c)
    if weights is not None:
        priority*=weights
    m=priority.ravel()
    k=min(len(m),max(1,round(budget*.85)))
    q=max(16,round(np.partition(m,-k)[-k]*16/.65))
    good=b''
    lo,hi=1,65535
    for _ in range(6):
        q=min(hi,max(lo,q))
        z=quant(c,q)
        if weights is not None:
            # Signal the chosen coefficients, never the encoder's importance map.
            z[priority<q*(.65/16)]=0
        data=stream(z,g,cols,1)
        n=len(data)+LAYER.size
        if n<=budget:
            good=LAYER.pack(band,max(1,round(q*.83)),len(data))+data
            if n>.91*budget:
                break
            hi=q-1
        else:
            lo=q+1
        if lo>hi:
            break
        q=round(q*(n/(.96*budget))**.23)
    return good
