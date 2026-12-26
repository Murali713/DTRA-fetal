"""Rate-time maps of nine analyses for one mixture of the larger test at -5 dB. The mixture is the one in which the error of folding in the told band is closest to its mean over the mixtures at this level whose reference rate differs from the prior mean of 139 bpm by at least 10 bpm; the error of DTRA plays no part in the choice."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import complete as cp;from complete import *;import own16,fhrlib as FH
if __name__=='__main__':
    R=P('CF/far.pkl');J0=cp.jobs(c1.main,vars(c1));far139={z[0] for z in J0 if abs(np.nanmean(z[2])-139)>=10};L=[(o['Folding, told the band'],i,d) for i,r in R.items() if i in far139 for (d,s),o in r.items() if s==-5];md=np.mean([l[0] for l in L]);e,i,d=min(L,key=lambda z:(abs(z[0]-md),z[1],str(z[2])));print('mean of told band',md,'chosen',e,i,d,len(L),flush=True)
    J=J0;k,x,r,ds=next(z for z in J if z[0]==i);N=dict((str(a),b) for a,b in ds)[str(d)];y=mix(x,N,-5,seed(f'{i}|{d}|confirm',-5)).astype('f4')
    def fine(Y): st=np.arange(0,len(Y)-499,50);return st,np.asarray(fetal_fast(Y.astype(float),None,st,perband=True)[0])
    def step(fn,x):   # curves of 10 s windows, moved by 1 s
        o={}
        for q in range(10):
            z=fn(x[q*1000:])
            for w in range(len(z)): o[q+10*w]=z[w]
        return np.array([o[t] for t in sorted(o)])
    fx=bank.f10(x);fy=bank.f10(y);st,Sx=fine(fx);st,Sy=fine(fy);j=c1.fold(i);Y=own16.six([c1.load_(f'{C}/D13/net_{s}_{j}.pt') for s in range(5)],fy);Yc=own16.six([c1.load_(f'{C}/D13/net_{s}_{j}.pt') for s in range(5)],fx);Z=Y-Y.mean(0);Z=Z/Z.std();sf=lambda V:np.asarray(fetal_fast(((V-V.mean(0))/V.std()).astype(float),None,st)[0])
    b=max(range(10),key=lambda q:Sy[:,:,q].max(1).mean());M={'clean':Sx[:,:,:3].sum(-1),'Ours':sf(Y[:,:3]),'maternal':sf(Y[:,3:]),'Folding, told the band':Sy[:,:,:3].sum(-1),'Folding, band chosen per recording':Sy[:,:,b],'Folding all bands':Sy.sum(-1),'Autocorrelation':step(lambda z:FH.curves(z)['acf'],y),'Cyclic':step(lambda z:FH.curves(z)['cyc'],y),'Template subtraction':step(CP.ts_acf,y),'NMF':step(lambda z:CP.nmf_hmm(z)[1],y)}
    pickle.dump(dict(i=i,d=d,M=M,ref=r,err=R[i][(d,-5)],y=y,x=x,Y=Y,Yc=Yc,fx=fx,fy=fy),open(C+'/CF/maps_cmp.pkl','wb'));print({k:v.shape for k,v in M.items()},R[i][(d,-5)])
