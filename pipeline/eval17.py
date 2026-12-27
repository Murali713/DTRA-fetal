"""Development scoring of network families with and without the band gate: hospital mixtures (same and other recorder) and the 55 development women of Shiraz (levels and simulated microphones). usage: eval17.py out family:seeds[:gate] ..."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,re,multiprocessing as mp,review_nets as rn,gate as gt,own16,site13 as s13,confirm as c1,design13 as d13,review_pred as rp
from score5 import *
own16.fold.__defaults__=(int(os.environ.get('STEP','100')),);R1=C+'/R1/';F2=rn.foldsR();F0=d13.folds13()
def nets(fam,sds,i):
    if fam=='D13':
        if i[0] in 'bp': return rp.nets(i)
        j=next((j for j in range(5) if d13.W(i) in F0[j]),9);return [c1.load_(f'{C}/D13/net_{s}_{j}.pt') for s in sds]
    j=rn.foldR(i) if i[0] in 'bp' else next(j for j in range(5) if rn.W(i) in F2[j]);return [c1.load_(f"{R1}nets/{fam.replace(' ','_')}__{s}_{j}.pt") for s in sds]
def micgain():   # label-free gain of every simulated microphone from the original recordings of the development women
    fn=R1+'mic_keep.pkl'
    if os.path.exists(fn): return pickle.load(open(fn,'rb'))
    M=P('mic_dev.pkl');K={}
    for m in sorted({q[2] for q in M}): g=np.mean([s13.stat(np.asarray(f,'f4')) for q,f in M.items() if q[2]==m and q[1]==99],0);K[m]=(g,[j for j in range(10) if g[j]>=.5*g.max()])
    pickle.dump(K,open(fn,'wb'));return K
MK=None;GN={**P('S5/site_gain.pkl'),'P':np.mean(list(P('D13/p_teach.pkl')['G'].values()),0)}
def one(a):
    k,i,F,fams=a;o={}
    for fam,sds,h in fams:
        N=nets(fam,sds,i);r={}
        for c,f in F.items():
            f=np.asarray(f,'f4')
            if h.startswith('soft'):
                g=MK[c[1]][0] if k=='mic' else GN[gt.site(i)];w=np.clip(2*g/g.max(),0,1)**(2 if h=='soft2' else 1);f=f*w.astype('f4')
            if h=='zero':
                keep=MK[c[1]][1] if k=='mic' else gt.KEEP[gt.site(i)];f=f.copy();f[:,np.setdiff1d(np.arange(10),keep)]=0
            r[c]=rp.track(own16.six(N,f))
        o[(fam,h)]=r
    return k,i,o
def items(which):
    J=[]
    if 'f' in which: J+=[(st,i,F) for (st,i),F in P('R1/pred_f10.pkl').items()]
    if 'd' in which: J+=[(st,i,F if st=='review' else {c:f for c,f in F.items() if c[1]==-10}) for (st,i),F in P('R1/pred_f10.pkl').items()]
    if 's' in which:
        A={};B={}
        for q,f in P('dev_f10.pkl').items(): A.setdefault(q[0],{})[q[1]]=f
        for q,f in P('mic_dev.pkl').items(): B.setdefault(q[0],{})[q[1:]]=f
        J+=[('lev',i,F) for i,F in A.items()]+[('mic',i,F) for i,F in B.items()]
    return J
if __name__=='__main__':
    fams=[(a.split(':')[0],[int(c) for c in a.split(':')[1]],a.split(':')[2] if a.count(':')>1 else 'zero') for a in sys.argv[3:]];MK=micgain();print({m:v[1] for m,v in MK.items()},fams,flush=True);t=time.time()
    with mp.get_context('fork').Pool(2) as p: R=list(p.imap_unordered(one,[(*j,fams) for j in items(sys.argv[2])]))
    pickle.dump(R,open(f'{R1}{sys.argv[1]}.pkl','wb'));print('saved',sys.argv[1],round(time.time()-t),flush=True)
