from wtc2 import *
PR=lambda pw,mu0=139.,sd0=11.:-.5*((FG-mu0)/sd0)**2*pw
def jscore(Y,phases,st,L=500,lam=5.):
    fo=np.arange(L)//(L//5);out=[]
    for s in st:
        y=Y[s:s+L].T;y=y-y.mean(1,keepdims=True);M=[];I=[]
        for a,K_,l in phases:
            h=np.arange(1,K_+1);an=np.outer(h,a[s:s+L]);M+=[np.cos(an),np.sin(an)];I+=[l*lam*h]*2
        M=np.concatenate(M);I=np.diag(np.concatenate(I).astype(float));G=np.stack([M[:,fo==k]@M[:,fo==k].T for k in range(5)]);out.append(cvf(G[:,None],M[None],y,fo,I)[0])
    return np.array(out)
def resid(Y,G,mu): return Y-G@mu
def v2(x,ncand=3,nf=2,feat={}):
    Y=features(x,**feat);st,Lm=mat_scores(Y);c=[];L=Lm.copy()
    for k in range(ncand):
        p,_=vit(L*20,RM,4.,-.5*((RM-82)/20)**2/5);ctr=float(np.median(RM[p]));c.append(ctr);L=L.copy();L[:,np.abs(RM-ctr)<=6]=-9
    n=max(1,len(Y)//500);H=[]
    for ctr in [None]+c:
        if ctr is None: a=None;Z=Y;m0=[]
        else:
            G,Q,r,mu,var=chain(Y,RM,ctr,12,.38);a,q=angles(G);Z=Y-G@mu;m0=[(a,8,.4)]
        S,S0=fetal_fast(Y,a,st);W=S*20+PR(.2);W=W.copy();fs=[]
        for j in range(nf):
            p,sc=vit(W,FG,3.);pt=FG[p];cen=float(np.median(pt));W[:,np.abs(FG-cen)<=8]-=20
            G2,Q2,r2,mu2,v=chain(Z,np.arange(84,216,2.),cen,14,.42,K=6);b,qf=angles(G2);J=jscore(Y,m0+[(b,5,1.)],st)
            wr=np.array([(Q2[w*500:(w+1)*500].mean(0)@r2) for w in range(n)])
            fs.append(dict(path=pt,sc=sc,J=J,wr=wr,q=qf.mean(),cen=cen))
        H.append(dict(c=ctr,S=S,S0=S0,f=fs))
    return dict(st=st,H=H,n=n)

B5=((25,40),(40,60),(60,90),(90,140),(140,200))
def v2b(x): return v2(x,feat=dict(bands=B5))
