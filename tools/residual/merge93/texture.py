"""同一组神经底图上比较相位校正、原 P2 和多尺度小波。"""
from .fresh import *
sys.path.insert(0,str(HOME/'tools/residual'))
W=HOME/'build/residual/wavelet'
if not any(W.glob('*.wvp')):W=HOME.parent/'InkPlane-Residual/build/residual/wavelet'
sys.path.insert(0,str(W/'deps'))
import condition, wavelet_pair
def run(f):
    a,y,b,d,_,ref=condition.pair(f)
    for p in W.glob(f+'-*-z.wvp'):
        r=get(p.with_suffix('.json'))
        if not 91<=r['v1']<=95:continue
        data=p.read_bytes();net,z=wavelet_pair.unpack(data)
        pic=(y+z).clip(0,1023).astype('<i2').tobytes()
        assert net==b and r['packet']==sha(data)and sha(pic)==r['sha']
        k='wave.'+str(r['strength'])
        q=round(r['factor']*10000)
        if not (M/k/(f+'-Q'+str(q)+'.json')).exists():measure(f,k,q,data,pic)
    head=(condition.PAIR/condition.REF[f]['ipl_path']).read_bytes()[:16+len(b)]
    for k,gain in [('patch.0',0),('patch.12',-12)]:
        g=load(f,k)
        while (q:=choose(g,ref['q']+2,5,220,5))is not None:
            rawres=rotate.encode(d.tobytes(),q)
            pred=condition.samples(uhd.decode(rawres,4,cpu=True))-512
            w=np.frombuffer(condition.train(y,pred,a),'i1').copy()
            taps=w[:136].reshape(4,-1)
            taps[:,12]=(taps[:,12].astype('i')+gain).clip(-127,127)
            p=w.tobytes()+head[:5]+q.to_bytes(2,'little')+head[7:]+rawres
            rec=condition.restore(y,pred,p[:240])
            g.append(measure(f,k,q,p,rec))
if __name__=='__main__':
    setup()
    with ThreadPoolExecutor(2)as pool:list(pool.map(run,condition.FRAMES))
