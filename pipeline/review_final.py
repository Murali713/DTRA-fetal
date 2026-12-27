"""The final method (two tracks, owner decision, frozen_protocol_final16.json) scored in every hospital test: original recordings, first tests, larger test with five donors, simulated microphones and the Shiraz repetition with five other women. Networks and settings are the released ones; nothing is changed."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,multiprocessing as mp,review_pred as rp,own16,confirm as c1,bank,score13 as sc,design13 as d13
from score5 import *;from fhrlib import mix,seed
R1=C+'/R1/';LV=(5,0,-5,-10);FO=d13.folds13()
def fin(f,N):
    t=rp.track(own16.six(N,f));return {k:np.asarray(v,'f4') if k!='switch' else v for k,v in t.items()}
def stored(a): q,f,j=a;return q,fin(np.asarray(f,'f4'),[c1.load_(f'{C}/D13/net_{s}_{j}.pt') for s in range(5)])
def far(a):
    i,x,r,ds=a;N=rp.nets(i);o={}
    for d,M,s in [(None,None,99)]+[(d,M,s) for d,M in ds for s in LV]:
        y=x if d is None else mix(x,M,s,seed(f'{i}|{d}|confirm',s)).astype('f4');o[(d,s)]=fin(bank.f10(y),N)
    return i,r,o
c1.ours=lambda f,j: own16.answer(own16.six([c1.load_(f'{C}/D13/net_{s}_{j}.pt') for s in range(5)],f))
def shzjobs():
    dv=P('lib/dev.pkl');te=P('lib/test.pkl');ch=P('D13/full13.pkl')['ch'];wn=np.array(sorted({ev.wom(i) for i in ids}));np.random.default_rng(0).shuffle(wn);gc=lambda i:next(tuple(ch[j]) for j in range(5) if ev.wom(i) in {int(q) for q in wn[j::5]});K=[];fold=rp.fold
    for i in allid:
        dev=i in dv['X'];src=dv if dev else te;j=fold(i) if dev else 9;po=[z for z in sorted(src['N']) if ev.wom(z)!=ev.wom(i) and (not dev or fold(z)==j)];po=list({ev.wom(z):z for z in po}.values());g=np.random.default_rng(seed(i,'confirm')).choice(len(po),5,replace=False);K.append((i,src['X'][i],CT[i],[(po[z],src['N'][po[z]]) for z in g],j,gc(i) if dev else (10,.7,3.)))
    return K
if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 2;t=time.time();f=lambda i:next(j for j in range(5) if d13.W(i) in FO[j]);te={**P('mic_dev.pkl'),**P('dev_f10.pkl'),**P('bmix2_f10.pkl'),**P('D13/p_test.pkl')[2]};lk={**P('mic_test.pkl'),**P('test_f10.pkl')}
    K=[(q,x,f(q[0])) for q,x in te.items()]+[(q,x,9) for q,x in lk.items()];J1,J2=P('R1/farjobs.pkl');S=shzjobs();print(len(K),len(J1+J2),len(S),flush=True)
    for nm,fn,J in (('stored',stored,K),('far',far,[(j[0],*j[1:]) for j in J1+J2]),('shz',c1.shz,S)):
        if nm=='stored':
            if not os.path.exists(R1+'final_stored.pkl'):
                with mp.get_context('fork').Pool(n) as p: A=dict(p.imap_unordered(stored,K,chunksize=4))
                pickle.dump(A,open(R1+'final_stored.pkl','wb'))
        else:
            rp.keep(fn,'final_'+nm)
            with mp.get_context('fork').Pool(n) as p:
                for z,_ in enumerate(p.imap_unordered(rp._do,[(j[0],)+tuple(j[1:]) for j in J])): pass
            M=rp.merged('final_'+nm);pickle.dump({m[0]:m[1:] if nm=='far' else m[1] for m in M},open(R1+f'final_{nm}.pkl','wb'))
        print(nm,round(time.time()-t),flush=True)
