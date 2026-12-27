"""Teacher variants for the ablation: (a) every hospital read in the fixed band 25-200 Hz, (b) one clock only, no maternal hypothesis; and pseudo rates of the label-trained networks for self-training. No label of the other hospitals is used."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import teach12 as t12;from teach12 import *;import v2 as V
def one(a):   # same teacher, maternal hypotheses removed
    i,x,site=a;old=t12.v2;t12.v2=lambda x,feat: V.v2(x,ncand=0,feat=feat)
    try: return t12.teacher(a)
    finally: t12.v2=old
def fixed(a): i,x,site=a;return t12.teacher((i,x,'F'))
def recs():
    p=pickle.load(open(C+'/lib/pool.pkl','rb'))['Xf'];m=pickle.load(open(C+'/lib/mend.pkl','rb'))['X'];Q=pickle.load(open(C+'/D13/p_teach.pkl','rb'))
    return [(i,x,'B' if i[0]=='b' else 'S') for i,x in p.items()]+[('n'+i,x,'N') for i,x in m.items()]+[(i,Q['X'][i],'P') for i in Q['T']],Q['keep']
if __name__=='__main__':
    import time;J,keep=recs();t12.BS['P']=groups(keep);t12.BS['F']=groups([0,1,2,3,4]);print(len(J),t12.BS,flush=True);t=time.time()
    import random;random.Random(0).shuffle(J)
    with mp.get_context('fork').Pool(2) as q:
        for nm,fn in (('teach_one',one),('teach_fixed',fixed)):
            T={}
            for z,(i,o) in enumerate(q.imap_unordered(fn,J,chunksize=2)):
                T[i]=o
                if z%50==49: print(nm,z+1,round(time.time()-t),flush=True)
            pickle.dump(T,open(f'{C}/R1/{nm}.pkl','wb'));print(nm,'done, usable',sum(v is not None and np.isfinite(v['gain']) and v['gain']>=.05 for v in T.values()),round(time.time()-t),flush=True)
