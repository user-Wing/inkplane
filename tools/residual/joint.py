"""Integer cross-component prediction from the decoded primary alone."""
import cv2
import numpy as np
from transform import planes
from bench import samples

# Predict each color difference from luma and both opponent channels on the 4:2:0 grid.
# A zero channel mask retains the original plane exactly.
def features(pic):
    y,u,v=planes(pic)
    luma=cv2.resize(y,(1920,1080),interpolation=cv2.INTER_AREA)
    def bands(a):
        return [a-cv2.blur(a,(3,3)),a-cv2.blur(a,(9,9)),
                cv2.Sobel(a,cv2.CV_16S,1,0,ksize=1),cv2.Sobel(a,cv2.CV_16S,0,1,ksize=1)]
    light,b,c=map(bands,(luma,u,v))
    yield u,b+c+light
    yield v,c+b+light


def apply(pic,params):
    if not params:
        return pic
    out=pic.copy()
    for (_,x),a,beta in zip(features(pic),planes(out)[1:],np.frombuffer(params,'i1').reshape(2,12)):
        acc=np.zeros_like(a,dtype='i')
        for d,w in zip(x,beta):
            if w:
                acc+=d.astype('i')*int(w)
        a[:]=(a+((acc+64)>>7)).clip(0,1023)
    return out


def fit(src,pic):
    self_only=[]
    joint=[]
    for (a,fields),target in zip(features(pic),planes(src)[1:]):
        e=(target-a)[2::5,2::5].ravel().astype('d')
        x=np.stack([d[2::5,2::5].ravel() for d in fields]).astype('d')
        gram=x@x.T
        rhs=x@e
        gram+=np.diag(.005*gram.diagonal()+.01*x.shape[1])
        for n,dst in [(4,self_only),(12,joint)]:
            p=np.linalg.solve(gram[:n,:n],rhs[:n])
            dst.append(np.rint(p*128).clip(-127,127).astype('i1').tobytes().ljust(12,b'\0'))
    return b''.join(self_only),b''.join(joint)


def evaluate(src,data):
    raw=samples(data)
    options=[b'']+list(fit(src,raw))
    def error(pic):
        return [float(np.mean(d*d,dtype='d')) for d in planes((src-pic).astype('f'))[1:]]
    errors=[error(apply(raw,p)) for p in options]
    # The choice is in the two transmitted coefficient vectors, no decoder-side oracle.
    take=[min(range(3),key=lambda i:errors[i][j]) for j in range(2)]
    params=b''.join(options[i][j*12:j*12+12].ljust(12,b'\0') for j,i in enumerate(take)) if any(take) else b''
    return params,dict(uv_mse=errors,pick=take)
