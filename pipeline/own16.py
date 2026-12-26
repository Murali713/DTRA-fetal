"""Whose rhythm (design 16): the answer step reads both beat tracks. The fetal track is followed with a prior on the rate; if it holds no steady rhythm while the other track holds one at 110 bpm or more (lower limit of a normal fetal rate), that lone rhythm is the fetal one."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,wtc2;from wtc import vit
G60=np.arange(56,217,1.);_c={}
def fold(Y,step=100):
    Z=Y-Y.mean(0);Z=(Z/(Z.std()+1e-6)).astype(float);n=len(Z);s=np.arange(0,n-499,step);s=s if s[-1]==n-500 else np.append(s,n-500);a,b=wtc2.FG,wtc2._c;wtc2.FG,wtc2._c=G60,_c
    try: S=np.asarray(wtc2.fetal_fast(Z,None,s)[0])
    finally: wtc2.FG,wtc2._c=a,b
    return s,S.astype('f4')
def follow(S,s,n,lo,mu=139.,sd=11.,pr=0.,sig=1.5,hi=211):
    g=(G60>=lo)&(G60<hi);G=G60[g];p,_=vit(S[:,g].astype(float),G,sig,-.5*((G-mu)/sd)**2*pr);t=(np.arange(n//500)+.5)*500;return np.interp(t,s+250,G[p]),np.interp(t,s+250,S[:,g][np.arange(len(p)),p])
def maps(Y): s,F=fold(Y[:,:3]);return s,F,fold(Y[:,3:])[1],len(Y)

SD,PR,SIG,LO=16.,.1,1.5,90;TAU,PROOF,LONE=.5,1.,110.      # frozen_protocol_final16.json
def answer(Y):
    """Y: frames x 6 (fetal and maternal beat tracks, mean over seeds). One rate per 10 s."""
    s,F,M,n=maps(Y);y,_=follow(F,s,n,LO,sd=SD,pr=PR,sig=SIG);_,hf=follow(F,s,n,84);m,hm=follow(M,s,n,56)
    return m if np.median(hf)<TAU and np.median(hm)>=PROOF and np.median(m)>=LONE else y
def six(nets,f):
    import torch
    x=torch.tensor(np.asarray(f,'f4')).T[None]
    with torch.no_grad(): return np.mean([n(x)[0].T.numpy() for n in nets],0).astype('f4')
