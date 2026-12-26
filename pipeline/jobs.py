
import os; os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,pickle,importlib,multiprocessing as mp
sys.path.insert(0,os.path.dirname(__file__))
from fhrlib import *
D=None; SN=[99,5,0,-5,-10]
def data(split):
    global D
    if D is None or D.get('split')!=split: D=pickle.load(open(os.path.dirname(__file__)+f'/{split}.pkl','rb')); D['split']=split
    return D
def noisy(d,i,s): return d['X'][i] if s==99 else mix(d['X'][i],d['N'][i],s,seed(i,s))
def job(a):
    split,mod,fn,i,s,kw=a; d=data(split); m=importlib.import_module(mod); return (i,s),getattr(m,fn)(noisy(d,i,s),**kw)
if __name__=='__main__':
    split,mod,fn,out,snrs,kw=sys.argv[1:7]; d=data(split); snrs=eval(snrs); js=[(split,mod,fn,i,s,eval(kw)) for s in snrs for i in d['X']]
    with mp.Pool(2) as p: R=dict(p.imap_unordered(job,js,chunksize=2))
    pickle.dump(R,open(out,'wb')); print('done',len(R))
