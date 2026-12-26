"""Listening network: a shared encoder hears each frequency band; attention, learned without labels, decides which bands carry the beats."""
from student import *
class Listen(nn.Module):
    def __init__(s,B=10,c=64,e=16,heads=4,rate=False,att=True):
        super().__init__();s.att=att;s.hd=heads;s.f=nn.Conv1d(1,e,6,stride=2,padding=2);s.p=nn.Parameter(torch.randn(B,e)*.1);s.g=nn.Conv1d(e,e,9,padding=4);s.v=nn.Conv1d(e,c,1);s.a=nn.Sequential(nn.Conv1d(3*e,32,1),nn.GELU(),nn.Conv1d(32,heads,1))
        t=TCN(o=6,c=c);s.b=t.b;s.o=t.o;s.r=nn.Sequential(nn.LayerNorm(c),nn.Dropout(.2),nn.Linear(c,1)) if rate else None
    def forward(s,x,full=False):
        N,B,n=x.shape;x=nn.functional.pad(x,(0,n%2));h=s.f(x.reshape(N*B,1,-1))+s.p.repeat(N,1)[...,None];h=h+nn.functional.gelu(s.g(nn.functional.gelu(h)));T=h.shape[-1]
        pw=nn.functional.avg_pool1d(h.abs(),101,1,50,count_include_pad=False)          # local (4 s) strength of what this band's encoder finds
        gl=h.reshape(N,B,-1,T).mean(1,keepdim=True).expand(-1,B,-1,-1).reshape(N*B,-1,T)  # what all bands agree on
        ag=nn.functional.avg_pool1d(h*gl,101,1,50,count_include_pad=False)            # local agreement of this band with the others
        w=s.a(torch.cat([pw,ag,s.p.repeat(N,1)[...,None].expand(-1,-1,T)],1)).reshape(N,B,s.hd,T)
        w=torch.softmax(w,1) if s.att else torch.full_like(w,1/B);v=s.v(h).reshape(N,B,s.hd,-1,T);z=(w[:,:,:,None]*v).sum(1).reshape(N,-1,T)
        for b in s.b:z=z+b(z)
        out=s.o(z)[...,:n]
        if s.r is not None: q=s.r(z.transpose(1,2))[...,0].repeat_interleave(2,1)[:,:n];return out,q
        return (out,w.mean(2)) if full else out
def load10(gmin=.05):
    T,M=pickle.load(open(H+'/teacher.pkl','rb'));X=pickle.load(open(H+'/mixes10.pkl','rb'));nz=X.pop('noise');D=[]
    for i,L in X.items():
        ok=np.isfinite(T[i]['gain']) and T[i]['gain']>=gmin
        if not ok and i[0]=='b':continue
        for d,s,f,o in L:
            n=min(len(f),len(T[i]['env']));yy=np.zeros((n,6),'f2')
            if ok: yy[:,:3]=zs(T[i]['env'])[:n]
            hm=0.
            if d is not None: m=zs(M[d]);k=int(np.ceil((n+o)/len(m)));yy[:,3:]=np.tile(m,(k,1))[o:o+n];hm=1.
            D.append((W(i),None if d is None else W(d),f[:n],yy,hm,float(ok),i))
    return D,nz
def trainL(D,nz,out,sd,steps=1000,bs=12,L=1000,lr=2e-3,aug=True,att=True,ctg=None,log=False):
    """ctg given: the fully supervised twin (rate loss only, same inputs and augmentation). ctg None: label-free (beats only)."""
    torch.manual_seed(sd);r=np.random.default_rng(sd);by={}
    for q in D:
        if q[0] in out or q[1] in out: continue
        if (ctg is None and q[5]) or (ctg is not None and q[6] in ctg): by.setdefault(q[0],[]).append(q)
    ws=list(by);p=np.array([1. if w[0]=='S' else .6 for w in ws]);p/=p.sum();net=Listen(att=att,rate=ctg is not None);opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()};t0=time.time()
    for st in range(steps):
        xs=np.zeros((bs,L,10),'f4');ys=np.zeros((bs,L,6),'f4');hm=np.zeros(bs,'f4');mk=[];yr=[]
        for j,w in enumerate(r.choice(len(ws),bs,p=p)):
            q=by[ws[w]][r.integers(len(by[ws[w]]))];f,y=q[2],q[3];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2:s=max((len(f)-3)/L,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;tt=np.minimum(o+np.arange(L)*s,len(f)-2);a=tt.astype(int);g=(tt-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;ys[j]=y[a]*(1-g)+y[a+1]*g;hm[j]=q[4]
            if ctg is not None:
                c=ctg[q[6]]
                for k in range(len(c)):
                    h=(tt>=500*k)&(tt<500*k+500)
                    if np.isfinite(c[k]) and h.sum()*s>350: mk.append((j,h/h.sum()));yr.append((c[k]*s-139)/12)
            if aug and r.random()<.7:      # a random microphone: only a stretch of bands survives, the rest is its own noise
                n_=r.integers(2,9);b0=r.integers(0,11-n_);lost=np.ones(10,bool);lost[b0:b0+n_]=False;u=r.integers(len(nz)-L);k_=r.uniform(.6,1.,lost.sum()).astype('f4');xs[j][:,lost]=xs[j][:,lost]*np.sqrt(1-k_**2)+nz[u:u+L][:,lost]*k_
            xs[j]+=r.normal(0,.1,xs[j].shape)
        P=net(torch.tensor(xs).transpose(1,2))
        if ctg is not None:
            if not yr: continue
            l=nn.functional.smooth_l1_loss((P[1][[u[0] for u in mk]]*torch.tensor(np.array([u[1] for u in mk]),dtype=torch.float32)).sum(1),torch.tensor(yr,dtype=torch.float32))
        else:
            P=P.transpose(1,2);y=torch.tensor(ys);h=torch.tensor(hm)[:,None,None];l=((P[...,:3]-y[...,:3])**2).mean()+.5*(((P[...,3:]-y[...,3:])**2)*h).mean()
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        with torch.no_grad():
            for a,b in net.state_dict().items(): ema[a].mul_(.99).add_(b,alpha=.01) if b.dtype.is_floating_point else ema[a].copy_(b)
        if log and st%50==49: print(st+1,round(l.item(),3),round(time.time()-t0),flush=True)
    net.load_state_dict(ema);net.eval();return net
def runL(net,f):
    with torch.no_grad(): o=net(torch.tensor(f.astype('f4')).T[None])
    if net.r is None: return o[0].T.numpy()[:,:3].astype('f2')
    r=o[1][0].numpy();return np.array([r[k*500:k*500+500].mean() for k in range(max(1,len(r)//500))])*12+139
