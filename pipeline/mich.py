
import numpy as np,itertools,pickle,evaluate as ev
from wtc import vit
FRg=np.arange(90,211.);DV=['orig','low','mid','high'];S3=[99,0,-10]
def setup(ids_,CT_):
    global ids,CT,wm,uw
    ids,CT=ids_,CT_;wm=np.array([ev.wom(i) for i in ids]);uw=np.unique(wm)
def werr(e):
    A=np.zeros((len(ids),4,3))
    for a,i in enumerate(ids):
        for b,d in enumerate(DV):
            for c_,s in enumerate(S3):
                y=np.atleast_1d(e[(i,s,d)]);t=CT[i];k=np.array([z for z in range(min(len(y),len(t))) if np.isfinite(t[z])],int);A[a,b,c_]=np.abs(y[k]-t[k]).mean()
    return np.array([A[wm==u].mean(0) for u in uw])
def show(e,nm): W=werr(e);M=W.mean(0);print(f'{nm:34s}',' '.join(f'{d}:{np.round(M[k],1)}' for k,d in enumerate(DV)),'| mean',W.mean().round(2),flush=True);return W
def cmpr(a,b,n=5000):
    x,y=werr(a).mean((1,2)),werr(b).mean((1,2));ix=np.random.default_rng(0).integers(len(x),size=(n,len(x)));return round(100*(1-x.mean()/y.mean())),np.quantile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[.025,.975]).round(0)
GRP=[tuple(range(a,a+L)) for L in(2,3,4,5,7,10) for a in range(0,11-L)]
def dec(S,s,m,sc,sig,pw): p,_=vit(S*sc,FRg,sig,ev.prior(pw));return np.interp((np.arange(m)+.5)*500,s+250,FRg[p])
def autosel(S,s,m,sc,sig,pw):
    best=None
    for g in GRP:
        p,v=vit(S[:,:,list(g)].sum(-1)*sc,FRg,sig,ev.prior(pw))
        if best is None or v>best[0]: best=(v,p)
    return np.interp((np.arange(m)+.5)*500,s+250,FRg[best[1]])
