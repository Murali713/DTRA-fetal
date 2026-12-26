"""Label-supervised rivals given the time-aligned CTG value of every 10 s segment (the strongest use of the labels).
tcn: the student's own architecture and inputs, dense output averaged over each segment. cnn: MFCC CNN-BiLSTM on single segments."""
from student import *
import cnn as K
class Dense(nn.Module):
    def __init__(s,c=64): super().__init__();s.n=TCN(o=c);s.o=nn.Sequential(nn.LayerNorm(c),nn.Dropout(.2),nn.Linear(c,1))
    def forward(s,x): return s.o(s.n(x).transpose(1,2))[...,0]
def trains(D,ctg,out,sd,steps=1000,bs=16,L=1000,lr=2e-3):
    torch.manual_seed(sd);r=np.random.default_rng(sd);by={}
    for q in D:
        if q[0] not in out and (q[1] is None or q[1] not in out) and q[6] in ctg: by.setdefault(q[0],[]).append(q)
    ws=list(by);net=Dense();opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()}
    for st in range(steps):
        xs=np.zeros((bs,L,5),'f4');mk=[];ys=[]
        for j,w in enumerate(r.integers(len(ws),size=bs)):
            q=by[ws[w]][r.integers(len(by[ws[w]]))];f=q[2];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2:s=max((len(f)-3)/L,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;tt=np.minimum(o+np.arange(L)*s,len(f)-2);a=tt.astype(int);g=(tt-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;c=ctg[q[6]]
            for k in range(len(c)):
                h=(tt>=500*k)&(tt<500*k+500)
                if np.isfinite(c[k]) and h.sum()*s>350: mk.append((j,h/h.sum()));ys.append((c[k]*s-139)/12)
            if r.random()<.3: xs[j][:,r.integers(5)]=0
            xs[j]+=r.normal(0,.1,xs[j].shape)
        if not ys: continue
        P=net(torch.tensor(xs).transpose(1,2));p=(P[[u[0] for u in mk]]*torch.tensor(np.array([u[1] for u in mk]),dtype=torch.float32)).sum(1)
        l=nn.functional.smooth_l1_loss(p,torch.tensor(ys,dtype=torch.float32));opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        with torch.no_grad():
            for a,b in net.state_dict().items(): ema[a].mul_(.99).add_(b,alpha=.01) if b.dtype.is_floating_point else ema[a].copy_(b)
    net.load_state_dict(ema);net.eval();return net
def preds(net,f):
    with torch.no_grad(): y=net(torch.tensor(f.astype('f4')).T[None])[0].numpy()
    return np.array([y[k*500:k*500+500].mean() for k in range(max(1,len(y)//500))])*12+139
def trainc(ids,F,ctg,ep,sd):
    torch.manual_seed(sd);rng=np.random.default_rng(sd);net=K.Net();mu=139.;opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2);n=ep*len(ids)*4//32;sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,n);ok={i:[k for k in range(len(ctg[i])) if np.isfinite(ctg[i][k]) and (k+1)*500<=len(F[i][0])] for i in ids};ids=[i for i in ids if ok[i]]
    for _ in range(n):
        xs=[];ys=[]
        for i in rng.choice(ids,32):
            f=F[i][rng.integers(len(F[i]))];k=ok[i][rng.integers(len(ok[i]))];s=rng.uniform(.8,1.25) if rng.random()<.8 else 1.;t=np.clip(500*k+250+(np.arange(500)-250)*s+rng.integers(-50,51),0,len(f)-2);a=t.astype(int);g=(t-a)[:,None];xs.append(f[a]*(1-g)+f[a+1]*g);ys.append((ctg[i][k]*s-mu)/12)
        l=nn.functional.smooth_l1_loss(net(torch.tensor(np.array(xs),dtype=torch.float32)),torch.tensor(ys,dtype=torch.float32));opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
    net.eval();return net,mu
