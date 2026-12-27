"""Caches, for development data only, what module M4 can see: scores of the fetal track, of the maternal track and of the sound itself on a wide rate grid."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import own16,torch,listen as ls,bank,wtc2,design13 as d13,design15 as d15,multiprocessing as mp,time;from score5 import *;from fhrlib import mix,seed
torch.set_num_threads(1);NET={};G48=np.arange(48,217,1.);_cw={}
def net(p):
    if p not in NET: n=ls.Listen(att=False);n.load_state_dict(torch.load(p));n.eval();NET[p]=n
    return NET[p]
def raw(f):
    f=f.astype(float);n=len(f);s=np.arange(0,n-499,250);s=s if s[-1]==n-500 else np.append(s,n-500);a,b=wtc2.FG,wtc2._c;wtc2.FG,wtc2._c=G48,_cw
    try: S=np.asarray(wtc2.fetal_fast(f,None,s,perband=True)[0])
    finally: wtc2.FG,wtc2._c=a,b
    return s,S.astype('f2')
def see(f,paths):
    Y=own16.six([net(p) for p in paths],f);s,F_,M,n=own16.maps(Y);sr,R=raw(f);return dict(n=n,s=s,F=F_.astype('f2'),M=M.astype('f2'),sr=sr,R=R)
def e_(a):
    k,x,r,ds,j,tag=a;o={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in (5,0,-5,-10)]:
        y=x if d is None else mix(x,N,s,seed(f'{k}|{d}|{tag}',s)).astype('f4');o[(d,s)]=see(bank.f10(y),[f'{C}/W14/fnet_{q}_{j}.pt' for q in range(5)])
    return ('E',k),r,o
def h_(a):
    q,f,j=a;return q,see(np.asarray(f,'f4'),[f'{C}/D13/net_{k}_{j}.pt' for k in range(5)])
def ejobs(tag,nd,used,sel):
    EP=P('W14/ephno.pkl');EX,_=P('W14/ephno_x.pkl');per=sorted({v[0] for v in EX.values()});FO=d15.foldsE();N=P('lib/test.pkl')['N'];ks=list({ev.wom(z):z for z in sorted(N)}.values());J=[]
    for w in per:
        q=[k for k,v in EX.items() if v[0]==w and k not in used];j=next(j for j in range(5) if ('E',per.index(w)) in FO[j])
        for i in sel(q):
            k=q[i];y=EP[k[0]][1][k[1]*10000:(k[1]+9)*10000];x=((y-y.mean())/(y.std()+1e-9)).astype('f4');g=np.random.default_rng(seed(str(k),tag)).choice(len(ks),nd,replace=False);J.append((k,x,np.asarray(EX[k][1],float),[(ks[z],N[ks[z]]) for z in g],j,tag))
    return J
if __name__=='__main__':
    t=time.time();EX,_=P('W14/ephno_x.pkl');J1=ejobs('ecg',3,set(),lambda q:np.unique(np.linspace(0,len(q)-1,8).astype(int)));u=set(P('W14/score_ecg.pkl'))|{k for a,k in enumerate(EX) if a%2==0};J2=ejobs('ecg2',2,u,lambda q:range(len(q)));assert {j[0] for j in J1}==set(P('W14/score_ecg.pkl')) and {j[0] for j in J2}==set(P('W14/score_ecg2.pkl'))
    FO=d13.folds13();fold=lambda i:next(j for j in range(5) if d13.W(i) in FO[j]);te={**P('mic_dev.pkl'),**P('dev_f10.pkl'),**P('bmix2_f10.pkl'),**P('D13/p_test.pkl')[2]};K=[(q,f,fold(q[0])) for q,f in te.items()]
    print(len(J1),len(J2),len(K),flush=True)
    with mp.get_context('fork').Pool(2) as p:
        for nm,fn,J in (('h',h_,K),('e1',e_,J1),('e2',e_,J2)):
            R=list(p.imap_unordered(fn,J,chunksize=2 if nm=='h' else 1));pickle.dump(R,open(f'{C}/R1/{nm}.pkl','wb'));print(nm,len(R),round(time.time()-t),flush=True)
