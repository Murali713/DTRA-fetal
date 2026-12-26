"""Confirmation test with more data per woman. Rules: frozen_protocol_final16.json."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import seeds5,design13 as d13,score13 as sc,torch,listen as ls,bank,site13 as s13,fhrlib as FH,comp as CP,student as st_;from score5 import *;from fhrlib import mix,seed
import multiprocessing as mp,time;torch.set_num_threads(1);OUT=C+'/CF/';FO=d13.folds13();LV=(5,0,-5,-10);NET={}
def load_(path,rate=False):
    if path not in NET: n=ls.Listen(att=('twin10' in path),rate=rate);n.load_state_dict(torch.load(path));n.eval();NET[path]=n
    return NET[path]
fold=lambda i:next(j for j in range(5) if d13.W(i) in FO[j])
import own16
def both(f,j): Y=own16.six([load_(f'{C}/D13/net_{s}_{j}.pt') for s in range(5)],f);return own16.answer(Y),beat(Y[:,:3])
def perb(f): s=sc.st5(len(f));return s,np.asarray(fetal_fast(f.astype(float),None,s,perband=True)[0])
def far(a):   # one stretch of Bangalore or Naples: error of every method for [donor][level], original first
    i,x,r,ds=a;j=fold(i);res={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{i}|{d}|final16',s)).astype('f4');f=bank.f10(y);m=len(f)//500;st,S=perb(f);cu={**FH.curves(y),**CP.comps(y)};fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),st,m,*RM[k][1]);told=slice(0,3)
        u,v0=both(f,j);e={'Ours':u,'Ours, earlier answer step':v0,'Folding, band chosen per recording':sc.own_band(S,st,m),'Folding, told the band':np.interp((np.arange(m)+.5)*500,st+250,FRg[vit(S[:,:,told].sum(-1)*2,FRg,3,ev.prior(.3))[0]]),'Folding 25-200 Hz':fx(slice(0,5),'fixed 25-200'),'Folding all bands':fx(slice(0,10),'all bands'),**{k:ev.classic(k,cu) for k in ev.CLASSIC},'Always 139':np.full(9,139.)}
        res[(d,s)]={k:float(np.nanmean(np.abs(sc.pad(v)-r))) for k,v in e.items()}
    return i,res
def shz(a):
    i,x,c,ds,j,gc=a;res={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{i}|{d}|final16',s)).astype('f4');f=bank.f10(y);m=len(f)//500;st,S=perb(f);b,v0=both(f,j)
        l=np.mean([ls.runL(load_(f'{C}/Lf/twin_{k}.pt' if j==9 else f'{C}/{"L" if k<3 else "S5"}/twin10_{k}_{j}.pt',True),f) for k in range(5)],0)
        e={'Consensus':cons(b,l,*gc),'Ours':b,'Ours, earlier answer step':v0,'Label-trained network':l,'Folding 140-350 Hz':mich.dec(S[:,:,4:8].sum(-1),st,m,*RM['fixed 140-350'][1])};o={}
        for k,v in e.items(): v=np.atleast_1d(v);n=min(len(v),len(c));o[k]=float(np.nanmean(np.abs(v[:n]-c[:n])))
        res[(d,s)]=o
    return i,res
def main():
    Nl=P('lib/test.pkl')['N'];ks=sorted(Nl);J=[];sel=P('bmix_sel.pkl');BF=P('bang_all_f10.pkl');XB=P('bang_x.pkl');PT=P('D13/p_teach.pkl');cand={}
    for i in sel:
        Y=BF[i];n=len(Y)//500;s=np.arange(n)*500;S=np.asarray(fetal_fast(Y[:,:3].astype(float),None,s)[0]);p,_=vit(S*2,FRg,3,ev.prior(.3));h=S[np.arange(n),p];q=sorted(range(n-8),key=lambda a:-np.minimum(h[a:a+9],2).mean());tk=[]
        for a in q:
            r=np.where(h[a:a+9]>=.5,FRg[p][a:a+9],np.nan)
            if all(abs(a-b)>=9 for b in tk) and np.isfinite(r).sum()>=5: tk.append(a);cand.setdefault(i,[]).append((XB[i][a*10000:(a+9)*10000],r,a))
            if len(tk)==4: break
    wp={}
    for i,Y in PT['F'].items():
        n=len(Y)//500;s=np.arange(n)*500;S=np.asarray(fetal_fast(Y[:,:3].astype(float),None,s)[0]);p,_=vit(S*2,FRg,3,ev.prior(.3));h=S[np.arange(n),p][:9];r=np.where(h>=.5,FRg[p][:9],np.nan)
        if len(h)==9 and np.isfinite(r).sum()>=5: wp.setdefault(i.split('_')[0],[]).append((-np.minimum(h,2).mean(),i,r))
    for w,v in wp.items():
        for _,i,r in sorted(v,key=lambda z:z[0])[:4]: cand.setdefault(w,[]).append((PT['X'][i][:90000],r,i))
    for w,v in cand.items():
        for n_,(x,r,a) in enumerate(v):
            k=f'{w}#{n_}' if w[0]=='b' else a;oldi=(w if w[0]=='b' else a);u=np.random.default_rng(seed(oldi,777001)).integers(len(ks));po=[z for z in ks if z!=ks[u]];g=np.random.default_rng(seed(k,'final16')).choice(len(po),2,replace=False);J.append((k,x,r,[(po[z],s13.lim(Nl[po[z]],str(po[z])) if w[0]=='p' else Nl[po[z]]) for z in g]))
    print('stretches',len(J),{h:(len({w for w in cand if w[0]==h}),sum(len(v) for w,v in cand.items() if w[0]==h)) for h in 'bp'},flush=True)
    ch=P('D13/full13.pkl')['ch'];wn=np.array(sorted({ev.wom(i) for i in ids}));np.random.default_rng(0).shuffle(wn);gc=lambda i:next(tuple(ch[j]) for j in range(5) if ev.wom(i) in {int(q) for q in wn[j::5]})
    dv=P('lib/dev.pkl');te=P('lib/test.pkl');K=[]
    for i in allid:
        dev=i in dv['X'];src=dv if dev else te;j=fold(i) if dev else 9;po=[z for z in sorted(src['N']) if ev.wom(z)!=ev.wom(i) and (not dev or fold(z)==j)];po=list({ev.wom(z):z for z in po}.values());g=np.random.default_rng(seed(i,'final16')).choice(len(po),2,replace=False);K.append((i,src['X'][i],CT[i],[(po[z],src['N'][po[z]]) for z in g],j,gc(i) if dev else (10,.7,3.)))
    print('Shiraz recordings',len(K),flush=True)
    with mp.get_context('fork').Pool(2) as q:
        for nm,fn,jobs in (('far',far,J),('shz',shz,K)):
            R={};t=time.time()
            for z,(i,r) in enumerate(q.imap_unordered(fn,jobs)):
                R[i]=r
                if z%10==9: print(nm,z+1,round(time.time()-t),flush=True)
            pickle.dump(R,open(C+'/W14/final_'+nm+'.pkl','wb'));print('saved',nm,len(R),flush=True)
if __name__=='__main__': main()
