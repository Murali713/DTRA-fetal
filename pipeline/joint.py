"""One network, two lessons: (1) draw the beats found by the twin-clock teacher (all recordings, no label needed); (2) where a time-aligned CTG value exists, also state the 10 s rate.
With labels absent (ctg={}) this is exactly the label-free student plus an unused head."""
from student import *
class Joint(nn.Module):
    def __init__(s,c=64):
        super().__init__();s.n=TCN(o=c);s.e=nn.Conv1d(c,6,1);s.o=nn.Sequential(nn.LayerNorm(c),nn.Dropout(.2),nn.Linear(c,1))
    def forward(s,x): h=s.n(x);return s.e(nn.functional.gelu(h)),s.o(h.transpose(1,2))[...,0]
def loadj(gmin=.05):
    T,M=pickle.load(open(H+'/teacher.pkl','rb'));X=pickle.load(open(H+'/mixes.pkl','rb'));D=[]
    for i,L in X.items():
        ok=T[i] is not None and np.isfinite(T[i]['gain']) and T[i]['gain']>=gmin
        if not ok and i[0]=='b':continue
        for d,s,f,o in L:
            n=len(f) if not ok else min(len(f),len(T[i]['env']));yy=np.zeros((n,6),'f4')
            if ok: yy[:,:3]=zs(T[i]['env'])[:n]
            hm=0.
            if d is not None: m=zs(M[d]);k=int(np.ceil((n+o)/len(m)));yy[:,3:]=np.tile(m,(k,1))[o:o+n];hm=1.
            D.append((W(i),None if d is None else W(d),f[:n].astype('f4'),yy,hm,float(ok),i))
    return D
def train_joint(D,ctg,out,sd,steps=1000,bs=16,L=1000,lr=2e-3,wr=1.):
    torch.manual_seed(sd);r=np.random.default_rng(sd);by={}
    for q in D:
        if q[0] not in out and (q[1] is None or q[1] not in out): by.setdefault(q[0],[]).append(q)
    ws=list(by);p=np.array([1. if w[0]=='S' else .6 for w in ws]);p/=p.sum()
    net=Joint();opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()}
    for st in range(steps):
        xs=np.zeros((bs,L,5),'f4');ys=np.zeros((bs,L,6),'f4');hm=np.zeros(bs,'f4');ok=np.zeros(bs,'f4');mk=[];yr=[]
        for j,w in enumerate(r.choice(len(ws),bs,p=p)):
            q=by[ws[w]][r.integers(len(by[ws[w]]))];f,y=q[2],q[3];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2:s=max((len(f)-3)/L,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;tt=np.minimum(o+np.arange(L)*s,len(f)-2);a=tt.astype(int);g=(tt-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;ys[j]=y[a]*(1-g)+y[a+1]*g;hm[j]=q[4];ok[j]=q[5]
            c=ctg.get(q[6],())
            for k in range(len(c)):
                h=(tt>=500*k)&(tt<500*k+500)
                if np.isfinite(c[k]) and h.sum()*s>350: mk.append((j,h/h.sum()));yr.append((c[k]*s-139)/12)
            if r.random()<.3: xs[j][:,r.integers(5)]=0
            xs[j]+=r.normal(0,.1,xs[j].shape)
        E_,R_=net(torch.tensor(xs).transpose(1,2));P=E_.transpose(1,2);y=torch.tensor(ys);h=torch.tensor(hm)[:,None,None];k_=torch.tensor(ok)[:,None,None]
        l=(((P[...,:3]-y[...,:3])**2)*k_).mean()+.5*(((P[...,3:]-y[...,3:])**2)*h).mean()
        if yr: l=l+wr*nn.functional.smooth_l1_loss((R_[[u[0] for u in mk]]*torch.tensor(np.array([u[1] for u in mk]),dtype=torch.float32)).sum(1),torch.tensor(yr,dtype=torch.float32))
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        with torch.no_grad():
            for a,b in net.state_dict().items(): ema[a].mul_(.99).add_(b,alpha=.01) if b.dtype.is_floating_point else ema[a].copy_(b)
    net.load_state_dict(ema);net.eval();return net
def predj(net,f):
    with torch.no_grad(): e,r=net(torch.tensor(f.astype('f4')).T[None])
    r=r[0].numpy();return e[0].T.numpy(),np.array([r[k*500:k*500+500].mean() for k in range(max(1,len(r)//500))])*12+139
