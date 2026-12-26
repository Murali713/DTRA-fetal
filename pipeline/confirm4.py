"""Replication of the confirmation test on eight extra women. Networks: net_seed_x leaves out the five Bangalore women; full nets (net_seed_9) never heard the new Naples women."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from confirm3 import *
import confirm3 as c1,glob
def ours2(f,j): Y=own16.six([load_(f'{C}/CF/net_{s}_x.pt' if j=='x' else f'{C}/D13/net_{s}_9.pt') for s in range(5)],f);return own16.answer(Y),beat(Y[:,:3])
c1.both=ours2;c1.fold=lambda i:'x' if i[0]=='b' else 9
if __name__=='__main__':
    while len(glob.glob(C+'/CF/net_*_x.pt'))<5: time.sleep(10)
    Nl=P('lib/test.pkl')['N'];ks=sorted(Nl);cand={}
    for w,x in P('CF/bang_extra_sel.pkl')[1].items():
        Y=bank.f10(x);n=len(Y)//500;s=np.arange(n)*500;S=np.asarray(fetal_fast(Y[:,:3].astype(float),None,s)[0]);p,_=vit(S*2,FRg,3,ev.prior(.3));h=S[np.arange(n),p];tk=[]
        for a in sorted(range(n-8),key=lambda a:-np.minimum(h[a:a+9],2).mean()):
            r=np.where(h[a:a+9]>=.5,FRg[p][a:a+9],np.nan)
            if all(abs(a-b)>=9 for b in tk) and np.isfinite(r).sum()>=5: tk.append(a);cand.setdefault(w,[]).append((x[a*10000:(a+9)*10000],r,a))
            if len(tk)==4: break
    from scipy.signal import resample_poly
    for w,fn in {'p03':'fetal_PCG_p03_GW_37','p14':'fetal_PCG_p14_GW_36','p16':'fetal_PCG_p16_GW_39','p19':'fetal_PCG_p19_GW_38'}.items():
        x=np.fromfile(os.environ.get('FHR_EXT','ext')+f'/fpcgdb_retry/{fn}.dat','<i2').astype(float);x=x-np.median(x);y=resample_poly(x,1000,333);v=[]
        for k in range(len(y)//90000):
            i=f'{w}_{k}';z=s13.lim((y[k*90000:(k+1)*90000]/(y.std()+1e-9)).astype('f4'),i);Y=bank.f10(z);n=len(Y)//500;s=np.arange(n)*500;S=np.asarray(fetal_fast(Y[:,:3].astype(float),None,s)[0]);p,_=vit(S*2,FRg,3,ev.prior(.3));h=S[np.arange(n),p][:9];r=np.where(h>=.5,FRg[p][:9],np.nan)
            if len(h)==9 and np.isfinite(r).sum()>=5: v.append((-np.minimum(h,2).mean(),i,r,z[:90000]))
        for _,i,r,z in sorted(v,key=lambda q:q[0])[:4]: cand.setdefault(w,[]).append((z,r,i))
    J=[]
    for w,v in cand.items():
        for n_,(x,r,a) in enumerate(v):
            k=f'{w}#{n_}' if w[0]=='b' else a;g=np.random.default_rng(seed(k,'final16')).choice(len(ks),2,replace=False);J.append((k,x,r,[(ks[z],s13.lim(Nl[ks[z]],str(ks[z])) if w[0]=='p' else Nl[ks[z]]) for z in g]))
    print('stretches',len(J),{w:len(v) for w,v in cand.items()},flush=True)
    with mp.get_context('fork').Pool(2) as q: R=dict(q.imap_unordered(far,J))
    pickle.dump(R,open(C+'/W14/final_far2.pkl','wb'));print('saved',len(R),flush=True)
