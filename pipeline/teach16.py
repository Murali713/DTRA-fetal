"""Teacher with the one-clock rule (design 16). Two clocks: the slower is the mother, the faster the fetus. If the sound holds only one provable clock and it runs at 100 bpm or more, it is the fetus. No label is used."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import teach12 as t12;from teach12 import *
LONE=100.;PROOF=.05
def teacher(a):
    i,t=t12.teacher(a)
    if t is None or t['c'] is None or t['c']<LONE or (np.isfinite(t['gain']) and t['gain']>=PROOF): return i,t
    bands=BS[a[2]];Y=features(a[1],bands=bands);n=max(1,len(Y)//500);st=np.arange(0,len(Y)-499,250)
    G_,Q,r,mu,v=chain(Y,np.arange(84,216,2.),t['c'],14,.42,K=6);b,q=angles(G_);J=jscore(Y,[(b,5,1.)],st);g=float(J.mean())
    if not np.isfinite(g) or g<PROOF: return i,t
    e=G_@mu
    if e.shape[1]<3: e=np.concatenate([e]+[e.mean(1,keepdims=True)]*(3-e.shape[1]),1)
    return i,dict(env=e[:,:3].astype('f4'),rate=(Q@r).astype('f4'),gain=g,q=float(q.mean()),wr=np.array([(Q[w*500:(w+1)*500].mean(0)@r) for w in range(n)]),c=None,lone=True)
