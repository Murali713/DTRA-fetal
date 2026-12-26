"""Competitors re-implemented from their published ideas; none is the authors' code."""
from fhrlib import *
from fhrlib import fb
import wtc
def _acfw(e,fe=200):
    n=max(1,len(e)//(WIN*fe)); return np.array([acf_curve(e[w*WIN*fe:(w+1)*WIN*fe],fe) for w in range(n)])
def ts_acf(x):
    """Blind template subtraction: detect maternal beats in the envelope, subtract the running average beat, autocorrelate the rest."""
    e=wide_env(x);fe=200;e=e-np.convolve(e,np.ones(1001)/1001,'same');m=len(e)
    r=np.fft.irfft(np.abs(np.fft.rfft(e,2*m))**2)[:m];lags=np.arange(int(fe*60/115),int(fe*60/50)+1);P=lags[(r[lags]*m/(m-lags)).argmax()]
    # beat tracking by dynamic programming around period P
    s=e/(e.std()+1e-9);D=np.zeros(m);B=np.zeros(m,int)-1;rg=np.arange(int(.75*P),int(1.25*P)+1);pen=-20*np.log(rg/P)**2*3
    for t in range(m):
        k=t-rg;ok=k>=0
        if ok.any(): v=D[k[ok]]+pen[ok];j=v.argmax();D[t]=s[t]+v[j];B[t]=k[ok][j]
        else: D[t]=s[t]
    t=m-P+D[m-P:].argmax();b=[]
    while t>=0: b.append(t);t=B[t]
    b=np.array(b[::-1]);out=e.copy()
    seg=[(a,min(a+P,m)) for a in b]
    X_=np.array([np.pad(e[a:c],(0,P-(c-a))) for a,c in seg])
    for i,(a,c) in enumerate(seg):
        lo,hi=max(0,i-10),min(len(seg),i+11);T_=np.median(X_[lo:hi],0);g=(X_[i]@T_)/(T_@T_+1e-9);out[a:c]-=np.clip(g,0,2)*T_[:c-a]
    return _acfw(out)
def nmf_hmm(x,k=6,it=150):
    """NMF of the spectrogram, component choice by fetal-band periodicity, then a hidden-Markov beat tracker."""
    y=sosfiltfilt(BP,x);f,h=128,20;P=np.stack([np.abs(np.fft.rfft(y[a:a+f]*np.hanning(f))) for a in range(0,len(y)-f+1,h)]).T;q=np.fft.rfftfreq(f,1/FS);V=P[(q>=20)&(q<=220)]+1e-9;V/=V.mean()
    g=np.random.default_rng(0);W=g.random((len(V),k))+.1;H=g.random((k,V.shape[1]))+.1
    for _ in range(it):
        H*=(W.T@(V/(W@H)))/(W.sum(0)[:,None]);W*=((V/(W@H))@H.T)/(H.sum(1)[None])
    best=None
    for j in range(k):
        e=np.sqrt(H[j]);C=np.array([acf_curve(e[w*500:(w+1)*500],50) for w in range(max(1,len(e)//500))]);pr=C.mean(0)
        best=(pr.max(),C,e) if best is None or pr.max()>best[0] else best
    e=best[2];Y=((e-e.mean())/(e.std()+1e-9))[:,None];n=max(1,len(x)//10000);Y=np.clip(np.vstack([Y,np.zeros((max(0,n*500-len(Y)),1))]),-3,4)
    G,Q,r,mu,v=wtc.chain(Y,np.arange(90,211,2.),150,70,.42,K=6)
    lq=np.array([np.log(Q[w*500:(w+1)*500].mean(0)+1e-6) for w in range(n)]);return np.array([np.interp(FR,r,l) for l in lq]),best[1]
def comps(x):
    a,b=nmf_hmm(x);return dict(ts=ts_acf(x),nmfhmm=a,nmf=b)
