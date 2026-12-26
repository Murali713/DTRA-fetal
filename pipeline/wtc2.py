from wtc import *
import wtc
_c={}
def fbasis(L,Kf):
    if (L,Kf) not in _c:
        t=np.arange(L)/FE;fo=np.arange(L)//(L//5);p=2*np.pi*np.outer(FG/60,t)[:,None,:]*np.arange(1,Kf+1)[None,:,None];Q=np.concatenate([np.cos(p),np.sin(p)],1)
        _c[(L,Kf)]=(Q,fo,np.stack([np.einsum('rit,rjt->rij',Q[:,:,fo==k],Q[:,:,fo==k]) for k in range(5)]))
    return _c[(L,Kf)]
def fetal_fast(Y,phm,st,L=500,Kf=5,Km=8,lam=5.,perband=False):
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
