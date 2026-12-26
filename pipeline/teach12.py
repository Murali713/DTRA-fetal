"""Self-tuning teacher (design 12). Each site keeps the bands in which a steady fetal rhythm best predicts unseen sound (gain at least half of the best band). No heart rate label is used."""
import os,sys,pickle;os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from v2 import *
import multiprocessing as mp
from bank import B10
C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));G=pickle.load(open(C+'/S5/site_gain.pkl','rb'));KEEP={k:[j for j in range(10) if g[j]>=.5*g.max()] for k,g in G.items()}
def groups(js):   # at most three teacher bands: the kept bands, joined with their neighbours into three (or fewer) stretches
    return tuple((B10[a[0]][0],B10[a[-1]][1]) for a in np.array_split(js,min(3,len(js))))
BS={k:groups(v) for k,v in KEEP.items()}
def teacher(a):
    i,x,site=a;bands=BS[site]
    if len(x)<12000: return i,None
    o=v2(x,feat=dict(bands=bands));nw=len(o['st']);bs=None
    for h in o['H']:
        for f in h['f']:
            if np.isnan(f['wr']).any() or np.isnan(f['J']).any():continue
            s=10*nw*f['J'].mean()-.5*((np.median(f['wr'])-139)/11)**2*.5*nw-(0 if h['c'] is None else 2*nw)
            if bs is None or s>bs[0]:bs=(s,h,f)
    if bs is None:return i,None
    _,h,f=bs;Y=features(x,bands=bands);Z=Y
    if h['c'] is not None:G_,Q,r,mu,v=chain(Y,RM,h['c'],12,.38);Z=Y-G_@mu
    G_,Q,r,mu,v=chain(Z,np.arange(84,216,2.),f['cen'],14,.42,K=6);e=G_@mu
    if e.shape[1]<3: e=np.concatenate([e]+[e.mean(1,keepdims=True)]*(3-e.shape[1]),1)
    return i,dict(env=e[:,:3].astype('f4'),rate=(Q@r).astype('f4'),gain=float(f['J'].mean()-h['S0'].mean()),q=float(f['q']),wr=f['wr'],c=h['c'])
if __name__=='__main__':
    print(BS,flush=True);p=pickle.load(open(C+'/lib/pool.pkl','rb'))['Xf'];m=pickle.load(open(C+'/lib/mend.pkl','rb'))['X'];J=[(i,x,'B' if i[0]=='b' else 'S') for i,x in p.items()]+[('n'+i,x,'N') for i,x in m.items()];J.sort(key=lambda a:'nbf'.index(a[0][0]))
    with mp.Pool(2) as q: T=dict(q.imap_unordered(teacher,J,chunksize=2))
    pickle.dump(T,open(C+'/S5/teacher12.pkl','wb'));print('done',len(T))
