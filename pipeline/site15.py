"""Label-free training set from adult exercise heart sound. ECG is not read here."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import site13 as s13,teach12 as t12;from site13 import *
if __name__=='__main__':
    EP=pickle.load(open(C+'/W14/ephno.pkl','rb'));EX,keep=pickle.load(open(C+'/W14/ephno_x.pkl','rb'));per=sorted({v[0] for v in EX.values()});X={}
    for a,(q,v) in enumerate(EX.items()):
        if a%2: continue
        y=EP[q[0]][1][q[1]*10000:(q[1]+9)*10000];X[f'e{per.index(v[0]):02d}_{q[0][-2:]}_{q[1]}']=((y-y.mean())/(y.std()+1e-9)).astype('f4')
    s13.lim=lambda x,k:x          # full-band recorder: no limit
    t12.BS['E']=t12.groups(keep)
    with mp.get_context('fork').Pool(2) as q:
        T=dict(q.imap_unordered(t12.teacher,[(i,x,'E') for i,x in X.items()],chunksize=2));print('teacher',len(T),'usable',sum(t is not None and np.isfinite(t['gain']) and t['gain']>=.05 for t in T.values()),flush=True)
        M=dict(q.imap_unordered(go,list(X.items()),chunksize=2))
    pickle.dump(T,open(C+'/W14/e_teach.pkl','wb'));pickle.dump(M,open(C+'/W14/e_mix.pkl','wb'));print('built',per,flush=True)
