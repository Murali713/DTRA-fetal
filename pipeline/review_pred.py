"""Per-window output of every method for the larger test (136 stretches, 43 women). Set A: maternal sound of the same recorder as in training (first two of the five donors of the main test). Set B: heart sound of adults from another recorder (EPHNOGRAM, ECG timed), never used to train the scored networks. Rules: frozen_protocol_review.json. No setting is changed."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,multiprocessing as mp,re,own16,complete as cp,confirm as c1,design13 as d13,hac48,cyc23,bank,score13 as sc,site13 as s13,fhrlib as FH,comp as CP
from score5 import *;from fhrlib import mix,seed
LV=(5,0,-5,-10);R1=C+'/R1/';FO=d13.folds13();fold=lambda i:next(j for j in range(5) if d13.W(i) in FO[j])
E2={'b2','b13','b16','b52','b55','p03','p14','p16','p19'}
def nets(i):
    w=re.split('[#_]',i)[0]
    if w in E2: f='CF/net_%d_x.pt' if w[0]=='b' else 'D13/net_%d_9.pt'
    else: f=f'D13/net_%d_{fold(i)}.pt'
    return [c1.load_(f'{C}/'+f%s) for s in range(5)]
def track(Y):
    s,F,M,n=own16.maps(Y);y,hy=own16.follow(F,s,n,own16.LO,sd=own16.SD,pr=own16.PR,sig=own16.SIG);_,hf=own16.follow(F,s,n,84);m,hm=own16.follow(M,s,n,56);sw=np.median(hf)<own16.TAU and np.median(hm)>=own16.PROOF and np.median(m)>=own16.LONE
    return dict(rate=m if sw else y,fr=y,hy=hy,hf=hf,m=m,hm=hm,switch=bool(sw))
def every(y,N):
    f=bank.f10(y);m=len(f)//500;st,S=c1.perb(f);cu={**FH.curves(y),**CP.comps(y)};Y=own16.six(N,f);t=track(Y);fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),st,m,*RM[k][1])
    e={'DTRA':t['rate'],**cp.labelled(y,f),'Folding, band chosen per recording':sc.own_band(S,st,m),'Folding, told the band':np.interp((np.arange(m)+.5)*500,st+250,FRg[vit(S[:,:,:3].sum(-1)*2,FRg,3,ev.prior(.3))[0]]),'Folding 25-200 Hz':fx(slice(0,5),'fixed 25-200'),'Folding all bands':fx(slice(0,10),'all bands'),'Folding 140-350 Hz':fx(slice(4,8),'fixed 140-350'),'Filter selection (2024)':hac48.rate10(y)[0],'Cyclic with validation (2023)':cyc23.rate10(y,1000,(20,200),4)[0],**{k:ev.classic(k,cu) for k in ev.CLASSIC},'Always 139':np.full(9,139.)}
    return {k:sc.pad(v).astype('f4') for k,v in e.items()},{k:(sc.pad(v).astype('f4') if k!='switch' else v) for k,v in t.items()},f.astype('f2')
def donors():   # one 90 s stretch per adult, rate 55 to 108 bpm by ECG throughout, drawn with a fixed seed
    EP=P('W14/ephno.pkl');sub=P('R1/ephno_person.pkl');D={}
    for q in sorted(EP):
        hr,x,_=EP[q];ok=[a for a in range(172) if np.isfinite(hr[a:a+9]).all() and hr[a:a+9].min()>=55 and hr[a:a+9].max()<=108]
        for a in ok: D.setdefault(sub[q],[]).append((q,a))
    O={}
    for w in sorted(D):
        q,a=D[w][np.random.default_rng(seed(w,'donor')).integers(len(D[w]))];hr,x,_=EP[q];y=x[a*10000:(a+9)*10000];O[w]=(((y-y.mean())/(y.std()+1e-9)).astype('f4'),np.asarray(hr[a:a+9],float),q,a)
    return O
def one(a):
    st_,i,x,r,cond=a;N=nets(i);R={};F={}
    for d,s,m_ in cond:
        y=x if d is None else mix(x,m_,s,seed(f'{i}|{d}|{st_}',s)).astype('f4');e,t,f=every(y,N);R[(d,s)]=(e,t);F[(d,s)]=f
    return st_,i,r,R,F
def jobs():
    J1,J2=P('R1/farjobs.pkl');DO=donors();ws=sorted(DO);J=[]
    for i,x,r,ds in J1+J2: J.append(('confirm',i,x,r,[(None,99,None)]+[(d,s,N) for d,N in ds[:2] for s in LV]))
    for i,x,r,ds in J1+J2:
        g=np.random.default_rng(seed(i,'review')).choice(len(ws),2,replace=False);J.append(('review',i,x,r,[(ws[z],s,s13.lim(DO[ws[z]][0],ws[z]) if i[0]=='p' else DO[ws[z]][0]) for z in g for s in LV]))
    return J,DO
def keep(fn,name):   # one file per job, so that a stopped run can go on
    global _K
    _K=(fn,R1+name+'/');os.makedirs(_K[1],exist_ok=True)
def _do(a):
    k=_K[1]+re.sub(r'[^A-Za-z0-9]','-','_'.join(v for v in a[:2] if isinstance(v,str)))+'.pkl'
    if not os.path.exists(k): o=_K[0](a);pickle.dump(o,open(k+'.tmp','wb'));os.replace(k+'.tmp',k)
    return k
def merged(name): d=R1+name+'/';return [pickle.load(open(d+f,'rb')) for f in sorted(os.listdir(d)) if f.endswith('.pkl')]
if __name__=='__main__':
    J,DO=jobs();np.random.default_rng(0).shuffle(ix:=np.arange(len(J)));J=[J[k] for k in ix];print(len(J),{w:(v[2],v[3],v[1].mean().round(1)) for w,v in DO.items()},flush=True);t=time.time();keep(one,'pred')
    with mp.get_context('fork').Pool(int(sys.argv[1]) if len(sys.argv)>1 else 2) as p:
        for z,_ in enumerate(p.imap_unordered(_do,J)):
            if z%20==19: print(z+1,round(time.time()-t),flush=True)
    R={'confirm':{},'review':{}};F={}
    for st_,i,r,o,f in merged('pred'): R[st_][i]=(r,o);F[(st_,i)]=f
    pickle.dump(R,open(R1+'pred.pkl','wb'));pickle.dump(F,open(R1+'pred_f10.pkl','wb'));print('saved',len(R['confirm']),len(R['review']),flush=True)
