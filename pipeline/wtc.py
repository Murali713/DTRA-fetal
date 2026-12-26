
from fhrlib import *
def angles(G): 
    z=G@np.exp(2j*np.pi*ph); return np.unwrap(np.angle(z)),np.abs(z)
def mat_scores(Y,hop=250,L=500,Kh=8,lam=5.):
    st=np.arange(0,max(1,len(Y)-L+1),hop); st=st if st[-1]==len(Y)-L else np.append(st,len(Y)-L); t=np.arange(L)/FE; fo=np.arange(L)//(L//5)
    p=2*np.pi*np.outer(RM/60,t)[:,None,:]*np.arange(1,Kh+1)[None,:,None]; Q=np.concatenate([np.cos(p),np.sin(p)],1); G=np.stack([np.einsum('rit,rjt->rij',Q[:,:,fo==k],Q[:,:,fo==k]) for k in range(5)])
    out=[]
    for s in st:
        y=Y[s:s+L].T; y=y-y.mean(1,keepdims=True); out.append(cvf(G,Q,y,fo,lam*np.eye(2*Kh)))
    return st,np.array(out)
def cvf(G,Q,y,fo,I):
    b=np.stack([np.einsum('rpt,bt->rpb',Q[:,:,fo==k],y[:,fo==k]) for k in range(5)]);Gt,bt=G.sum(0),b.sum(0);sse=np.zeros((Q.shape[0],y.shape[0]))
    for k in range(5):
        be=np.linalg.solve(Gt-G[k]+I,bt-b[k]);sse+=((y[:,fo==k]-np.einsum('rpt,rpb->rbt',Q[:,:,fo==k],be))**2).sum(-1)
    return -np.log(sse/((y**2).sum(1)+1e-9)).sum(1)
def vit(L,grid,sig,prior=0.):
    n,R=L.shape;tr=np.maximum(-.5*((grid[:,None]-grid[None])/sig)**2,-12);D=L[0]+prior;P=[]
    for w in range(1,n): q=D[:,None]+tr;P.append(q.argmax(0));D=q.max(0)+L[w]+prior
    p=[D.argmax()]
    for a in P[::-1]: p.append(a[p[-1]])
    return np.array(p[::-1]),D.max()
def chain(Y,rates,center,half,s2,iters=5,beta=.35,pc=.01,K=8):
    r=rates[np.abs(rates-center)<=half]; adv=r/60/FE*N; lp0=np.full(len(r),-np.log(len(r)*N)); m=bump(0)+.6*bump(s2);mu=np.repeat((m-m.mean())[:,None],Y.shape[1],1);var=np.ones(Y.shape[1])
    for it in range(iters):
        be=beta*min(1,(it+2)/4);LL=-.5*be*sum((Y[:,b,None]-mu[None,:,b])**2/var[b] for b in range(Y.shape[1]))
        ll,G,Q=fb(LL.astype('f8'),adv,pc,lp0);w=G.sum(0)[:,None];mu=smooth((G.T@Y)/(w+3.),K);var=np.maximum(((Y-G@mu)**2).mean(0),.05)
    return G,Q,r,mu,var
FG=np.arange(90,211.)
def fetal_scores(Y,phm,st,L=500,Kf=5,Km=8,lam=5.):
    t=np.arange(L)/FE;fo=np.arange(L)//(L//5);R=len(FG);p=2*np.pi*np.outer(FG/60,t)[:,None,:]*np.arange(1,Kf+1)[None,:,None];Qf=np.concatenate([np.cos(p),np.sin(p)],1);h=np.arange(1,Kf+1);If=lam*np.diag(np.r_[h,h]**1.)
    S=[];S0=[]
    for s in st:
        y=Y[s:s+L].T;y=y-y.mean(1,keepdims=True)
        if phm is None: Q=Qf;I=If;S0.append(0.)
        else:
            a=np.outer(np.arange(1,Km+1),phm[s:s+L]);Bm=np.concatenate([np.cos(a),np.sin(a)],0);Q=np.concatenate([np.repeat(Bm[None],R,0),Qf],1);I=np.zeros((2*Km+2*Kf,)*2);hm=np.arange(1,Km+1);I[:2*Km,:2*Km]=lam*.4*np.diag(np.r_[hm,hm]);I[2*Km:,2*Km:]=If
            g=np.stack([(Bm[:,fo==k]@Bm[:,fo==k].T)[None] for k in range(5)]);S0.append(cvf(g,Bm[None],y,fo,I[:2*Km,:2*Km])[0])
        G=np.stack([np.einsum('rit,rjt->rij',Q[:,:,fo==k],Q[:,:,fo==k]) for k in range(5)]);S.append(cvf(G,Q,y,fo,I))
    return np.array(S),np.array(S0)
def warped(x,ncand=3):
    Y=features(x);st,Lm=mat_scores(Y);c=[];L=Lm.copy()
    for k in range(ncand):
        p,_=vit(L*20,RM,4.,-.5*((RM-82)/20)**2/5);ctr=np.median(RM[p]);c.append(ctr);
        L=L.copy();L[:,np.abs(RM-ctr)<=6]=-9
    H=[dict(c=None,S=fetal_scores(Y,None,st)[0],S0=np.zeros(len(st)))]
    for ctr in c:
        G,Q,r,mu,var=chain(Y,RM,ctr,12,.38);a,q=angles(G);S,S0=fetal_scores(Y,a,st);H.append(dict(c=ctr,S=S,S0=S0,q=q.mean(),mr=(Q@r).mean()))
    return dict(st=st,H=H,n=len(Y)//500)
