"""Mixtures with a randomised maternal heart for the exercise sound (training part only). The ECG is not read here."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mix17 import *
if __name__=='__main__':
    EP=pickle.load(open(C+'/W14/ephno.pkl','rb'));EX,keep=pickle.load(open(C+'/W14/ephno_x.pkl','rb'));per=sorted({v[0] for v in EX.values()});X={}
    for a,(q,v) in enumerate(EX.items()):
        if a%2: continue
        y=EP[q[0]][1][q[1]*10000:(q[1]+9)*10000];X[f'e{per.index(v[0]):02d}_{q[0][-2:]}_{q[1]}']=((y-y.mean())/(y.std()+1e-9)).astype('f4')
    with mp.get_context('fork').Pool(int(sys.argv[1]) if len(sys.argv)>1 else 2) as q: M=dict(q.imap_unordered(one,[(i,x,'e') for i,x in X.items()],chunksize=2))
    pickle.dump(M,open(C+'/R1/mixes17e.pkl','wb'));print('saved',len(M),flush=True)
