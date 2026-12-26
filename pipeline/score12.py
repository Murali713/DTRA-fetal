"""Scoring of design 12. Heard and unheard windows: a window whose beat evidence is weak leans on the site's own mean rate, learned without labels from clearly heard windows of other women."""
from score5 import *
import re,glob
sel=P('bmix_sel.pkl');MFk=[i for i,_ in P('mend_f10.pkl')]
def nets(sds,j=None):
    R={}
    for s in sds:
        for k in (range(5) if j is None else (j,)):
            for q,y in P(f'S12/net_{s}_{k}.pkl').items(): R.setdefault(q,[]).append(y.astype('f4'))
    return {q:np.mean(v,0) for q,v in R.items()}
def dec(Y):   # rate every 10 s and the height of its evidence
    b=beat(Y);h=ev.decode_student(Y.astype(float))[1];m=min(len(b),len(h));return b[:m],h[:m]
wid=lambda i:i[:2]=='nB' and i.split('_S')[0] or re.match(r'[fb](\d+)',i)[0]
def sitemean(D,site,th=1.575):   # leave-one-woman-out mean rate of heard windows on original sound; falls back to 139 when under 10 windows
    W_={}
    for q,(b,h) in D.items():
        if q[0][0]==site and q[1]==99 and (len(q)==2 or q[2]=='orig'): W_.setdefault(wid(q[0]),[]).extend(b[h>=th])
    out={}
    for w in W_:
        r=[x for v,l in W_.items() if v!=w for x in l];out[w]=(np.sum(r)+10*139.)/(len(r)+10)
    return out
def lean(D,site,T_,s_): 
    mu=sitemean(D,site);return {q:(lambda g:g*b+(1-g)*mu[wid(q[0])])(1/(1+np.exp(-(h-T_)/s_))) for q,(b,h) in D.items() if q[0][0]==site}
def bangerr(e): return np.array([[np.nanmean(np.abs(np.pad(np.asarray(e[(i,s)],float)[:9],(0,9-min(9,len(e[(i,s)]))),constant_values=np.nan)-sel[i][1])) for s in ev.SN] for i in sel])
