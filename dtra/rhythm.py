"""Signal model of DTRA: band envelopes, rhythm score by cross-validated folding, phase clocks and rate path."""
import numpy as np
from numba import njit
from scipy.signal import butter,sosfiltfilt,hilbert

FS=1000;FE=50;N=48                                   # sound rate, envelope rate (Hz), phase steps of a clock
RM=np.arange(48,122,2.);FG=np.arange(90,211.)        # candidate maternal and fetal rates (bpm)
B10=((25,40),(40,60),(60,90),(90,140),(140,200),(200,250),(250,300),(300,350),(350,400),(400,450))
ph=np.arange(N)/N
PR=lambda pw,mu0=139.,sd0=11.:-.5*((FG-mu0)/sd0)**2*pw
_c={}

# envelopes ----------------------------------------------------------------
def features(x,bands=((25,45),(45,80),(80,200)),loc=5):
    """Square root of the analytic magnitude per band, 20 ms frames, standardised over about 10 s."""
    Y=[]
    for b in bands:
        e=np.sqrt(np.abs(hilbert(sosfiltfilt(butter(3,b,'bandpass',fs=FS,output='sos'),x))))
        n=len(e)//20; Y.append(e[:n*20].reshape(n,20).mean(1))
    Y=np.array(Y).T; w=loc*FE; k=np.ones(2*w+1); c=np.convolve(np.ones(len(Y)),k,'same')
    mu=np.stack([np.convolve(q,k,'same')/c for q in Y.T],1); sd=np.sqrt(np.stack([np.convolve(q,k,'same')/c for q in ((Y-mu)**2).T],1))
    return np.clip((Y-mu)/(sd+1e-9),-3,4)
def envelopes(x):
    """Ten standardised band envelopes of a sound sampled at 1 kHz, frames x 10."""
    return features(x,bands=B10).astype("f4")

# phase clock (hidden Markov model over phase and rate) ----------------------
def bump(c,w=.055): d=(ph-c+.5)%1-.5; return np.exp(-.5*(d/w)**2)
def smooth(mu,K):
    F=np.fft.rfft(mu,axis=0);F[K+1:]=0;F[0]=0;return np.fft.irfft(F,N,axis=0)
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
def chain(Y,rates,center,half,s2,iters=5,beta=.35,pc=.01,K=8):
    r=rates[np.abs(rates-center)<=half]; adv=r/60/FE*N; lp0=np.full(len(r),-np.log(len(r)*N)); m=bump(0)+.6*bump(s2);mu=np.repeat((m-m.mean())[:,None],Y.shape[1],1);var=np.ones(Y.shape[1])
    for it in range(iters):
        be=beta*min(1,(it+2)/4);LL=-.5*be*sum((Y[:,b,None]-mu[None,:,b])**2/var[b] for b in range(Y.shape[1]))
        ll,G,Q=fb(LL.astype('f8'),adv,pc,lp0);w=G.sum(0)[:,None];mu=smooth((G.T@Y)/(w+3.),K);var=np.maximum(((Y-G@mu)**2).mean(0),.05)
    return G,Q,r,mu,var
def angles(G): 
    z=G@np.exp(2j*np.pi*ph); return np.unwrap(np.angle(z)),np.abs(z)

# rhythm score and rate path ----------------------------------------------
def cvf(G,Q,y,fo,I):
    b=np.stack([np.einsum('rpt,bt->rpb',Q[:,:,fo==k],y[:,fo==k]) for k in range(5)]);Gt,bt=G.sum(0),b.sum(0);sse=np.zeros((Q.shape[0],y.shape[0]))
    for k in range(5):
        be=np.linalg.solve(Gt-G[k]+I,bt-b[k]);sse+=((y[:,fo==k]-np.einsum('rpt,rpb->rbt',Q[:,:,fo==k],be))**2).sum(-1)
    return -np.log(sse/((y**2).sum(1)+1e-9)).sum(1)
def mat_scores(Y,hop=250,L=500,Kh=8,lam=5.):
    st=np.arange(0,max(1,len(Y)-L+1),hop); st=st if st[-1]==len(Y)-L else np.append(st,len(Y)-L); t=np.arange(L)/FE; fo=np.arange(L)//(L//5)
    p=2*np.pi*np.outer(RM/60,t)[:,None,:]*np.arange(1,Kh+1)[None,:,None]; Q=np.concatenate([np.cos(p),np.sin(p)],1); G=np.stack([np.einsum('rit,rjt->rij',Q[:,:,fo==k],Q[:,:,fo==k]) for k in range(5)])
    out=[]
    for s in st:
        y=Y[s:s+L].T; y=y-y.mean(1,keepdims=True); out.append(cvf(G,Q,y,fo,lam*np.eye(2*Kh)))
    return st,np.array(out)
def vit(L,grid,sig,prior=0.):
    n,R=L.shape;tr=np.maximum(-.5*((grid[:,None]-grid[None])/sig)**2,-12);D=L[0]+prior;P=[]
    for w in range(1,n): q=D[:,None]+tr;P.append(q.argmax(0));D=q.max(0)+L[w]+prior
    p=[D.argmax()]
    for a in P[::-1]: p.append(a[p[-1]])
    return np.array(p[::-1]),D.max()
def fbasis(L,Kf):
    if (L,Kf) not in _c:
        t=np.arange(L)/FE;fo=np.arange(L)//(L//5);p=2*np.pi*np.outer(FG/60,t)[:,None,:]*np.arange(1,Kf+1)[None,:,None];Q=np.concatenate([np.cos(p),np.sin(p)],1)
        _c[(L,Kf)]=(Q,fo,np.stack([np.einsum('rit,rjt->rij',Q[:,:,fo==k],Q[:,:,fo==k]) for k in range(5)]))
    return _c[(L,Kf)]
def rhythm_score(Y,phm,st,L=500,Kf=5,Km=8,lam=5.,perband=False):
    """Negative log error ratio of a periodic template in held-out blocks. Y: frames x channels, st: window starts, phm: maternal phase or None."""
    Q,fo,GQ=fbasis(L,Kf);R=len(FG);q=2*Kf;h=np.r_[np.arange(1,Kf+1),np.arange(1,Kf+1)];If=lam*np.diag(h.astype(float));S=[];S0=[]
    Qr=Q.reshape(R*q,L)
    for s in st:
        y=Y[s:s+L].T;y=y-y.mean(1,keepdims=True);B=len(y);tot=(y**2).sum(1)+1e-9
        bq=np.stack([(Qr[:,fo==k]@y[:,fo==k].T).reshape(R,q,B) for k in range(5)])
        if phm is not None:
            a=np.outer(np.arange(1,Km+1),phm[s:s+L]);M=np.concatenate([np.cos(a),np.sin(a)]);hm=np.r_[np.arange(1,Km+1),np.arange(1,Km+1)];Im=lam*.4*np.diag(hm.astype(float))
            GM_=np.stack([M[:,fo==k]@M[:,fo==k].T for k in range(5)]);bm=np.stack([M[:,fo==k]@y[:,fo==k].T for k in range(5)])
            C_=np.stack([(Qr[:,fo==k]@M[:,fo==k].T).reshape(R,q,-1) for k in range(5)])
        sse=np.zeros((R,B));sse0=np.zeros(B)
        for k in range(5):
            A=GQ.sum(0)-GQ[k]+If;b=bq.sum(0)-bq[k];yk=y[:,fo==k];Qk=Q[:,:,fo==k]
            if phm is not None:
                Ai=np.linalg.inv(GM_.sum(0)-GM_[k]+Im);bb=bm.sum(0)-bm[k];X=C_.sum(0)-C_[k];XA=X@Ai
                bf=np.linalg.solve(A-XA@X.transpose(0,2,1),b-XA@bb);be=Ai@(bb[None]-X.transpose(0,2,1)@bf)
                # held-out SSE through Gram terms
                yy=(yk**2).sum(1)
                sse+=yy-2*(bf*bq[k]).sum(1)-2*(be*bm[k]).sum(1)+(bf*(GQ[k]@bf)).sum(1)+(be*(GM_[k]@be)).sum(1)+2*(bf*(C_[k]@be)).sum(1)
                b0=Ai@bb;sse0+=yy-2*(b0*bm[k]).sum(0)+(b0*(GM_[k]@b0)).sum(0)
            else:
                bf=np.linalg.solve(A,b);sse+=(yk**2).sum(1)-2*(bf*bq[k]).sum(1)+(bf*(GQ[k]@bf)).sum(1);sse0+=(yk**2).sum(1)
        l=-np.log(sse/tot);l0=-np.log(sse0/tot);S.append(l if perband else l.sum(1));S0.append(l0 if perband else l0.sum())
    return np.array(S),np.array(S0)
def jscore(Y,phases,st,L=500,lam=5.):
    fo=np.arange(L)//(L//5);out=[]
    for s in st:
        y=Y[s:s+L].T;y=y-y.mean(1,keepdims=True);M=[];I=[]
        for a,K_,l in phases:
            h=np.arange(1,K_+1);an=np.outer(h,a[s:s+L]);M+=[np.cos(an),np.sin(an)];I+=[l*lam*h]*2
        M=np.concatenate(M);I=np.diag(np.concatenate(I).astype(float));G=np.stack([M[:,fo==k]@M[:,fo==k].T for k in range(5)]);out.append(cvf(G[:,None],M[None],y,fo,I)[0])
    return np.array(out)
def two_clocks(x,ncand=3,nf=2,feat={}):
    """Three maternal rates and the case without a mother; for each case, two fetal clocks and their predictive scores."""
    Y=features(x,**feat);st,Lm=mat_scores(Y);c=[];L=Lm.copy()
    for k in range(ncand):
        p,_=vit(L*20,RM,4.,-.5*((RM-82)/20)**2/5);ctr=float(np.median(RM[p]));c.append(ctr);L=L.copy();L[:,np.abs(RM-ctr)<=6]=-9
    n=max(1,len(Y)//500);H=[]
    for ctr in [None]+c:
        if ctr is None: a=None;Z=Y;m0=[]
        else:
            G,Q,r,mu,var=chain(Y,RM,ctr,12,.38);a,q=angles(G);Z=Y-G@mu;m0=[(a,8,.4)]
        S,S0=rhythm_score(Y,a,st);W=S*20+PR(.2);W=W.copy();fs=[]
        for j in range(nf):
            p,sc=vit(W,FG,3.);pt=FG[p];cen=float(np.median(pt));W[:,np.abs(FG-cen)<=8]-=20
            G2,Q2,r2,mu2,v=chain(Z,np.arange(84,216,2.),cen,14,.42,K=6);b,qf=angles(G2);J=jscore(Y,m0+[(b,5,1.)],st)
            wr=np.array([(Q2[w*500:(w+1)*500].mean(0)@r2) for w in range(n)])
            fs.append(dict(path=pt,sc=sc,J=J,wr=wr,q=qf.mean(),cen=cen))
        H.append(dict(c=ctr,S=S,S0=S0,f=fs))
    return dict(st=st,H=H,n=n)
