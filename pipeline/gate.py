"""Band gate at the online stage: bands that module M1 rejects at a hospital are blocked in the input of the network, in the way in which the network was trained with blocked bands. Development comparison of three fillings."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,re,multiprocessing as mp,review_pred as rp,own16,confirm as c1
from score5 import *
import teach12 as t12
KEEP={**{k:v for k,v in t12.KEEP.items()},'P':P('D13/p_teach.pkl')['keep'],'E':P('W14/ephno_x.pkl')[1]};NZ=P('lib/mixes10.pkl')['noise']
def gate(f,site,how,sd=0):
    f=np.asarray(f,'f4').copy();b=np.setdiff1d(np.arange(10),KEEP[site])
    if how=='none' or not len(b): return f
    if how=='zero': f[:,b]=0;return f
    r=np.random.default_rng(sd);u=r.integers(len(NZ)-len(f));z=NZ[u:u+len(f)][:,b].astype('f4');k=1. if how=='noise' else .8
    f[:,b]=f[:,b]*np.sqrt(1-k*k)+z*k;return f
def site(i): return {'b':'B','p':'P','f':'S','n':'N'}[i[0]]
def one(a):
    k,i,F,N,hows=a;N=rp.nets(i) if N is None else [c1.load_(p) for p in N];return k,i,{h:{c:rp.track(own16.six(N,gate(f,site(i),h))) for c,f in F.items()} for h in hows}
if __name__=='__main__':
    print(KEEP,flush=True);X=P('R1/pred_f10.pkl');J=[(st,i,F,None,('zero','noise','mix')) for (st,i),F in X.items()];t=time.time()
    with mp.get_context('fork').Pool(2) as p: R=[o for o in p.imap_unordered(one,J)]
    pickle.dump(R,open(C+'/R1/gate.pkl','wb'));print('saved',round(time.time()-t),flush=True)
