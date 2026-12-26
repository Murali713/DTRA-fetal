"""Student network: hears the mixture, draws the baby's (and the mother's) beat envelope that the twin-clock teacher found in the easy recording. No CTG value is used."""
import os,sys,pickle,re,time,numpy as np,torch,torch.nn as nn
H=os.path.dirname(os.path.abspath(__file__))
W=lambda i:('B' if i[0]=='b' else 'S',int(re.match(r'[fmb](\d+)',i)[1]))
class TCN(nn.Module):
    def __init__(s,d=5,c=64,o=6,dil=(1,2,4,8,16,32,1,2,4,8,16,32),drop=.1):
        super().__init__();s.i=nn.Conv1d(d,c,6,stride=2,padding=2);s.b=nn.ModuleList([nn.Sequential(nn.GroupNorm(8,c),nn.GELU(),nn.Conv1d(c,c,5,padding=2*k,dilation=k,groups=1),nn.GELU(),nn.Dropout(drop),nn.Conv1d(c,c,1)) for k in dil]);s.o=nn.Sequential(nn.GroupNorm(8,c),nn.GELU(),nn.ConvTranspose1d(c,o,4,stride=2,padding=1))
    def forward(s,x):
        n=x.shape[-1];x=nn.functional.pad(x,(0,n%2));h=s.i(x)
        for b in s.b:h=h+b(h)
        return s.o(h)[...,:n]
def zs(e): e=e-e.mean(0);return e/(e.std()+1e-6)
def load(gmin=.05,bang=True):
    T,M=pickle.load(open(H+'/teacher.pkl','rb'));X=pickle.load(open(H+'/mixes.pkl','rb'));D=[]
    for i,L in X.items():
        if T[i] is None or not np.isfinite(T[i]['gain']) or T[i]['gain']<gmin or (i[0]=='b' and not bang):continue
        y=zs(T[i]['env'])
        for d,s,f,o in L:
            n=min(len(f),len(y));f_=f[:n];yy=np.zeros((n,6),'f4');yy[:,:3]=y[:n];hm=0.
            if d is not None: m=zs(M[d]);k=int(np.ceil((n+o)/len(m)));yy[:,3:]=np.tile(m,(k,1))[o:o+n];hm=1.
            D.append((W(i),None if d is None else W(d),f_.astype('f4'),yy,hm,s))
    return D
def train(D,out,sd,steps=1500,bs=16,L=1000,lr=2e-3,log=False,**k):
    """out: set of held-out women; neither their recordings nor their maternal sounds are used"""
    torch.manual_seed(sd);r=np.random.default_rng(sd);Q=[q for q in D if q[0] not in out and (q[1] is None or q[1] not in out)]
    by={}; [by.setdefault(q[0],[]).append(q) for q in Q];ws=list(by);p=np.array([1. if w[0]=='S' else .6 for w in ws]);p/=p.sum()
    net=TCN(**k);opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()};t=time.time()
    for st in range(steps):
        xs=np.zeros((bs,L,5),'f4');ys=np.zeros((bs,L,6),'f4');hm=np.zeros(bs,'f4')
        for j,w in enumerate(r.choice(len(ws),bs,p=p)):
            q=by[ws[w]][r.integers(len(by[ws[w]]))];f,y=q[2],q[3];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2: s=(len(f)-3)/L;s=max(s,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;tt=np.minimum(o+np.arange(L)*s,len(f)-2);a=tt.astype(int);g=(tt-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;ys[j]=y[a]*(1-g)+y[a+1]*g;hm[j]=q[4]
            if r.random()<.3: xs[j][:,r.integers(5)]=0
            xs[j]+=r.normal(0,.1,xs[j].shape)
        P_=net(torch.tensor(xs).transpose(1,2)).transpose(1,2);y=torch.tensor(ys);h=torch.tensor(hm)[:,None,None]
        l=((P_[...,:3]-y[...,:3])**2).mean()+.5*(((P_[...,3:]-y[...,3:])**2)*h).mean()
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        with torch.no_grad():
            for a,b in net.state_dict().items(): ema[a].mul_(.99).add_(b,alpha=.01) if b.dtype.is_floating_point else ema[a].copy_(b)
        if log and st%250==249: print(st+1,round(l.item(),3),round(time.time()-t),flush=True)
    net.load_state_dict(ema);net.eval();return net
def predict(net,f):
    with torch.no_grad():return net(torch.tensor(f.astype('f4')).T[None])[0].T.numpy()
def folds(ids,k=5):
    w=np.array(sorted({W(i)[1] for i in ids}));np.random.default_rng(0).shuffle(w);return [{('S',int(q)) for q in w[j::k]} for j in range(k)]
