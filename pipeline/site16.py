"""Adult exercise sound, teacher with the one-clock rule. ECG is not read here."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import site13 as s13,teach12 as t12,teach16 as t16;from site13 import *
if __name__=='__main__':
    EP=pickle.load(open(C+'/W14/ephno.pkl','rb'));EX,keep=pickle.load(open(C+'/W14/ephno_x.pkl','rb'));per=sorted({v[0] for v in EX.values()});X={}
    for a,(q,v) in enumerate(EX.items()):
        if a%2: continue
        y=EP[q[0]][1][q[1]*10000:(q[1]+9)*10000];X[f'e{per.index(v[0]):02d}_{q[0][-2:]}_{q[1]}']=((y-y.mean())/(y.std()+1e-9)).astype('f4')
    t12.BS['E']=t12.groups(keep)
    with mp.get_context('fork').Pool(2) as q: T=dict(q.imap_unordered(t16.teacher,[(i,x,'E') for i,x in X.items()],chunksize=2))
    pickle.dump(T,open(C+'/W14/e_teach16.pkl','wb'));print('usable',sum(t is not None and np.isfinite(t['gain']) and t['gain']>=.05 for t in T.values()),'of',len(T),'by the new rule',sum(bool(t and t.get('lone')) for t in T.values()))
