"""Time-aligned scoring used for development and, once, for the locked women. All settings are the frozen ones (frozen_protocol_v2.json)."""
import re,numpy as np
from wtc2 import fetal_fast
from wtc import vit
from fhrlib import tracker
FR=np.arange(90,211,1.);SN=[99,5,0,-5,-10];wom=lambda i:int(re.match(r'f(\d+)',i)[1])
prior=lambda pw:-.5*((FR-139.)/11.)**2*pw
smo=lambda v,a:(1-a)*np.asarray(v)+a*np.median(v)
def decode_student(Y,sc=2,sig=3.,pw=.3):
    """Y: envelope averaged over seeds (frames of 20 ms). Returns the rate and a confidence for every 10 s."""
    Z=Y[:,:3]-Y[:,:3].mean(0);Z=Z/(Z.std()+1e-6);n=len(Z);s=np.arange(0,max(1,n-499),250);s=s if s[-1]==n-500 else np.append(s,n-500)
    S,_=fetal_fast(Z,None,s);p,_=vit(S*sc,FR,sig,prior(pw));m=max(1,n//500);t=(np.arange(m)+.5)*500;y=np.interp(t,s+250,FR[p])
    return y,np.array([S[np.abs(s+250-t[w]).argmin()][np.abs(FR-y[w])<=4].max() for w in range(m)])
CLASSIC={'Template subtraction':('ts',1,12,.05,0),'Cyclic':('cyc',3,12,2,.5),'Autocorrelation':('acf',3,12,.5,0),'NMF':('nmf',3,12,2,0),'NMF+HMM':('nmfhmm',1,3,2,0)}
def classic(name,curves): k,sc,sig,pw,a=CLASSIC[name];return smo(tracker(curves[k],sig,sc,prior(pw)),a)
def ts_cnn(ts,cnn): return tracker(ts-.5*((FR-np.resize(cnn,len(ts))[:,None])/3)**2/30,6,30,prior(0))
def segments(e,ctg,i,s):
    y=np.atleast_1d(e[(i,s)]);a=np.asarray(ctg[i],float);k=np.array([q for q in range(min(len(a),len(y))) if np.isfinite(a[q])],int);return y[k],a[k],k
def women(e,ctg,ids):
    A=np.array([[np.abs(np.subtract(*segments(e,ctg,i,s)[:2])).mean() for s in SN] for i in ids]);w=np.array([wom(i) for i in ids]);return np.array([A[w==u].mean(0) for u in np.unique(w)])
def summary(e,ctg,ids):
    M=women(e,ctg,ids);r=[];w10=[];w5=[]
    for s in SN:
        d=np.concatenate([np.abs(np.subtract(*segments(e,ctg,i,s)[:2])) for i in ids]);w10.append(100*(d<=10).mean());w5.append(100*(d<=5).mean());x=[];y=[]
        for i in ids:
            p,a,k=segments(e,ctg,i,s)
            if len(k)>=4:x+=list(a-a.mean());y+=list(p-p.mean())
        r.append(np.corrcoef(x,y)[0,1] if np.std(y)>1e-9 else 0.)
    return dict(mae=M.mean(0),mean=M.mean(),within10=np.mean(w10),within5=np.mean(w5),follow=np.array(r))
def compare(a,b,ctg,ids,n=5000):
    """Percent reduction of the mean error of a against b, bootstrap over women."""
    p,q=women(a,ctg,ids).mean(1),women(b,ctg,ids).mean(1);ix=np.random.default_rng(0).integers(len(p),size=(n,len(p)));red=100*(1-p[ix].mean(1)/q[ix].mean(1));return 100*(1-p.mean()/q.mean()),*np.quantile(red,[.025,.975])
