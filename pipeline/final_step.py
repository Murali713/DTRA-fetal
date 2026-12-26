import numpy as np, wtc
FR=np.arange(90,211.)
# v3: weighted average over explanations. Chosen settings: {'sJ': 10, 'pen': 0.2, 'pw': 0.5, 'pw2': 0.2, 'tau': 3}
def est3(o,sJ=10,pen=.2,pw=.5,pw2=.2,sc=20,tau=3.,sig=3.):
    st=o["st"];n=o["n"];cen=(np.arange(n)+.5)*500;R=[];W=[];nw=len(st);lp=lambda r:-.5*((r-139)/11)**2
    for h in o["H"]:
        pe=0 if h["c"] is None else pen*sJ*nw
        s=[f["J"].mean()*sJ*nw+lp(np.median(f["wr"]))*pw*nw-pe for f in h["f"]]
        p,_=wtc.vit(h["S"]*sc,FR,sig,lp(FR)*pw2)
        R+=[f["wr"] for f in h["f"]]+[np.interp(cen,st+250,FR[p])];W+=s+[max(s)]
    W=np.array(W)/tau;w=np.exp(W-W.max());w/=w.sum();return np.array(R).T@w
