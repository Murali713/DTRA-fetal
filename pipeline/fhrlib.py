
import numpy as np, re, zlib, os
from numba import njit
from scipy.signal import butter,sosfiltfilt,hilbert,resample_poly
FS=1000; WIN=10
BP=butter(4,[25,200],'bandpass',fs=FS,output='sos'); LP=butter(2,20,fs=FS,output='sos')
FR=np.arange(90,211.)
def mix(x,n,snr,seed):
    rng=np.random.default_rng(seed); n=np.tile(n,int(np.ceil((len(x)+len(n))/len(n)))); o=rng.integers(len(n)-len(x)); n=n[o:o+len(x)]
    g=sosfiltfilt(BP,np.stack([x,n])).std(1); return x+n*(g[0]/g[1])*10**(-snr/20)
def seed(i,snr): return zlib.crc32(f'{i}|{snr}'.encode())
def wide_env(x): return resample_poly(sosfiltfilt(LP,np.abs(hilbert(sosfiltfilt(BP,x)))),1,5)
def acf_curve(e,fe):
    e=e-e.mean();n=len(e);r=np.fft.irfft(np.abs(np.fft.rfft(e,2*n))**2)[:n];r=r/(r[0]+1e-12)*n/(n-np.arange(n))
    return np.interp(60*fe/FR,np.arange(n),r)
# ---------- folding (first versions of our method)
BANDS=[(25,45),(45,80),(80,200)]; SOS=[butter(3,q,'bandpass',fs=FS,output='sos') for q in BANDS]
FE2=50;T=WIN*FE2;K=6;LAM=5.;MR=np.arange(50,116.);tt=np.arange(T)/FE2;folds=np.arange(T)//(T//5)
def basis(r):
    p=2*np.pi*np.outer(r/60,tt)[:,None,:]*np.arange(1,K+1)[None,:,None]; return np.concatenate([np.cos(p),np.sin(p)],1)
BF,BM=basis(FR),basis(MR)
grams=lambda Q:np.stack([np.einsum('rit,rjt->rij',Q[:,:,folds==k],Q[:,:,folds==k]) for k in range(5)])
GF,GM=grams(BF),grams(BM)
proj=lambda Q,Y:np.stack([np.einsum('rpt,bt->rpb',Q[:,:,folds==k],Y[:,folds==k]) for k in range(5)])
XX=np.stack([np.einsum('mit,rjt->mrij',BM[:,:,folds==k],BF[:,:,folds==k]) for k in range(5)])
def cv(G,q,Y,Q):
    Gt,bt=G.sum(0),q.sum(0);sse=np.zeros((Q.shape[0],Y.shape[0]));I=LAM*np.eye(G.shape[-1])
    for k in range(5):
        beta=np.linalg.solve(Gt-G[k]+I,bt-q[k]);pred=np.einsum('rpt,rpb->rbt',Q[:,:,folds==k],beta);sse+=((Y[:,folds==k]-pred)**2).sum(-1)
    return -np.log(sse/(Y**2).sum(1)).sum(1)
def two_clock(Y):
    bF=proj(BF,Y);one=cv(GF,bF,Y,BF);best=one.copy();bM=proj(BM,Y);s=cv(GM,bM,Y,BM);R,q=len(FR),2*K
    for _ in range(3):
        j=s.argmax();s[max(0,j-4):j+5]=-9
        G=np.zeros((5,R,2*q,2*q));G[:,:,:q,:q]=GM[:,j][:,None];G[:,:,q:,q:]=GF;G[:,:,:q,q:]=XX[:,j];G[:,:,q:,:q]=XX[:,j].transpose(0,1,3,2)
        bb=np.concatenate([np.repeat(bM[:,j][:,None],R,1),bF],2);Q=np.concatenate([np.repeat(BM[j][None],R,0),BF],1)
        best=np.maximum(best,cv(G,bb,Y,Q))
    return one,best
def cyclic_curve(x):   # cyclic (repetition) frequency of the 25-200 Hz signal: spectral-correlation energy at candidate cycle frequency and 2 harmonics
    y=sosfiltfilt(BP,x); n=len(y); f,tw=128,32
    P=np.stack([np.abs(np.fft.rfft(y[k:k+f]*np.hanning(f)))**2 for k in range(0,n-f+1,tw)]); P=P[:,(np.fft.rfftfreq(f,1/FS)>=25)&(np.fft.rfftfreq(f,1/FS)<=200)]
    P=np.sqrt(P);P=(P-P.mean(0))/(P.std(0)+1e-12); t=np.arange(len(P))*tw/FS
    return sum((np.abs(np.exp(-2j*np.pi*h*np.outer(FR/60,t))@P)**2).sum(1)/len(P) for h in(1,2,3))/P.shape[1]
def curves(x):
    nw=len(x)//(FS*WIN);E=[np.abs(hilbert(sosfiltfilt(s,x))) for s in SOS]; E50=np.array([np.sqrt(e)[:nw*FS*WIN].reshape(nw,T,-1).mean(2) for e in E]); w_=wide_env(x)
    out={k:np.zeros((nw,len(FR))) for k in('acf','cyc','one','two')}
    for w in range(nw):
        out['acf'][w]=acf_curve(w_[w*2000:(w+1)*2000],200); out['cyc'][w]=np.log(cyclic_curve(x[w*10000:(w+1)*10000]))
        Y=E50[:,w];Y=(Y-Y.mean(1,keepdims=True))/(Y.std(1,keepdims=True)+1e-9);out['one'][w],out['two'][w]=two_clock(Y)
    return out
def tracker(L,sig=6.,sc=1.,prior=None):
    L=L*sc+(0 if prior is None else prior); n,R=L.shape; tr=np.maximum(-0.5*((FR[:,None]-FR[None])/sig)**2,-8); D=L[0];P=[]
    for w in range(1,n): q=D[:,None]+tr; P.append(q.argmax(0)); D=q.max(0)+L[w]
    p=[D.argmax()]
    for a in P[::-1]: p.append(a[p[-1]])
    return FR[np.array(p[::-1])]
# ---------- twin bar-pointer model
@njit(cache=True,fastmath=True)
def fb(LL,adv,pc,lp0):
    T,N=LL.shape;R=len(adv)
    A=np.zeros((T,R,N),np.float32);tmp=np.zeros((R,N),np.float32);ll=0.
    a0=np.floor(adv).astype(np.int64);fr=(adv-np.floor(adv)).astype(np.float32)
    s=0.
    for r in range(R):
        for n in range(N): A[0,r,n]=np.exp(lp0[r])*np.exp(LL[0,n]); s+=A[0,r,n]
    A[0]/=s; ll+=np.log(s)
    ex=np.zeros(N,np.float32)
    for t in range(1,T):
        m=LL[t].max()
        for n in range(N): ex[n]=np.exp(max(LL[t,n]-m,-12.))
        P=A[t-1]
        for r in range(R):
            for n in range(N):
                i=(n-a0[r])%N; j=(n-a0[r]-1)%N; tmp[r,n]=(1-fr[r])*P[r,i]+fr[r]*P[r,j]
        s=0.
        for r in range(R):
            u=max(r-1,0);d=min(r+1,R-1)
            for n in range(N):
                q=((1-2*pc)*tmp[r,n]+pc*(tmp[u,n]+tmp[d,n]))*ex[n]; A[t,r,n]=q; s+=q
        A[t]/=s; ll+=np.log(s)+m
    G=np.zeros((T,N),np.float32);Q=np.zeros((T,R),np.float32);Bk=np.ones((R,N),np.float32)
    for t in range(T-1,-1,-1):
        s=0.
        for r in range(R):
            for n in range(N):
                q=A[t,r,n]*Bk[r,n]; s+=q; G[t,n]+=q; Q[t,r]+=q
        G[t]/=s;Q[t]/=s
        if t==0: break
        m=LL[t].max()
        for n in range(N): ex[n]=np.exp(max(LL[t,n]-m,-12.))
        for r in range(R):
            u=max(r-1,0);d=min(r+1,R-1)
            for n in range(N): tmp[r,n]=((1-2*pc)*Bk[r,n]+pc*(Bk[u,n]+Bk[d,n]))*ex[n]
        s=0.
        for r in range(R):
            for n in range(N):
                i=(n+a0[r])%N; j=(n+a0[r]+1)%N; Bk[r,n]=(1-fr[r])*tmp[r,i]+fr[r]*tmp[r,j]; s+=Bk[r,n]
        Bk/=s/(R*N)
    return ll,G,Q
RF=np.arange(96,206,2.); RM=np.arange(48,122,2.); N=48; FE=50
def features(x,bands=((25,45),(45,80),(80,200)),loc=5):
    Y=[]
    for b in bands:
        e=np.sqrt(np.abs(hilbert(sosfiltfilt(butter(3,b,'bandpass',fs=FS,output='sos'),x))))
        n=len(e)//20; Y.append(e[:n*20].reshape(n,20).mean(1))
    Y=np.array(Y).T; w=loc*FE; k=np.ones(2*w+1); c=np.convolve(np.ones(len(Y)),k,'same')
    mu=np.stack([np.convolve(q,k,'same')/c for q in Y.T],1); sd=np.sqrt(np.stack([np.convolve(q,k,'same')/c for q in ((Y-mu)**2).T],1))
    return np.clip((Y-mu)/(sd+1e-9),-3,4)
ph=np.arange(N)/N
def bump(c,w=.055): d=(ph-c+.5)%1-.5; return np.exp(-.5*(d/w)**2)
def smooth(mu,K):
    F=np.fft.rfft(mu,axis=0);F[K+1:]=0;F[0]=0;return np.fft.irfft(F,N,axis=0)
class Chain:
    def __init__(s,rates,s2,pr,pc,K):
        s.r=rates;s.adv=rates/60/FE*N;s.pc=pc;s.K=K;s.lp0=-.5*((rates-pr[0])/pr[1])**2;s.lp0-=np.log(np.exp(s.lp0).sum()*N);s.s2=s2
    def init(s,B,a2=.6): m=bump(0)+a2*bump(s.s2);s.mu=np.repeat((m-m.mean())[:,None],B,1)
def twin(x_or_Y,iters=8,beta=.35,order='mf',pc=.004,Kf=7,Km=9,prF=(140,30),prM=(82,18),anneal=True,a2=.6):
    Y=x_or_Y;Tn,B=Y.shape
    f=Chain(RF,.42,prF,pc,Kf);m=Chain(RM,.38,prM,pc,Km);f.init(B,a2);m.init(B,a2)
    ef=np.zeros_like(Y);em=np.zeros_like(Y);var=np.ones(B);res={}
    for it in range(iters):
        be=beta*(min(1,(it+2)/5) if anneal else 1)
        for c in (order if it else order):
            C,other=(f,em) if c=='f' else (m,ef)
            Z=Y-other; LL=np.zeros((Tn,N))
            for b in range(B): LL-=.5*be*(Z[:,b,None]-C.mu[None,:,b])**2/var[b]
            ll,G,Q=fb(LL,C.adv,C.pc,C.lp0)
            w=G.sum(0)[:,None]; mu=(G.T@Z)/(w+3.); C.mu=smooth(mu,C.K); E=G@C.mu
            if c=='f': ef=E;res['Qf']=Q;res['Gf']=G
            else: em=E;res['Qm']=Q
            var=np.maximum(((Y-ef-em)**2).mean(0),.05)
    res.update(ll=-.5*Tn*np.log(var).sum(),var=var,muf=f.mu,mum=m.mu); return res
def win_rate(Q,rates,step=WIN):
    n=len(Q)//(step*FE); return np.array([(Q[w*step*FE:(w+1)*step*FE].mean(0)@rates) for w in range(n)])
