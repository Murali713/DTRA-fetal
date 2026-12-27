"""Networks asked for by the review: ablations of the final design and standard domain adaptation methods. Same recordings, folds of persons, seeds, steps, network body and mixtures as the final design (design13). Fold j never holds a person of fold j."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import design13 as d13;from design13 import *
from seeds5 import torch;nn=ls.nn;R1=C+'/R1/';OUT=R1+'nets/'
ZS=ls.zs
def body(net,x):
    N,B,n=x.shape;x=nn.functional.pad(x,(0,n%2));h=net.f(x.reshape(N*B,1,-1))+net.p.repeat(N,1)[...,None];h=h+nn.functional.gelu(net.g(nn.functional.gelu(h)));z=net.v(h.reshape(N,B,-1,h.shape[-1]).mean(1))
    for b in net.b: z=z+b(z)
    return z,n
class Rev(torch.autograd.Function):
    @staticmethod
    def forward(c,x,a): c.a=a;return x.view_as(x)
    @staticmethod
    def backward(c,g): return -c.a*g,None
def train(D,nz,out,sd,steps=1000,bs=12,L=1000,lr=2e-3,aug=True,wm=.5,ctg=None,align=None,lam=1.,pz=0.,kg=None):
    """ctg: rates per 10 s for each recording (rate network). align: 'coral' or 'dann'; half of the batch is then labelled source sound (Shiraz), half unlabelled sound of the other hospitals."""
    torch.manual_seed(sd);r=np.random.default_rng(sd);by={}
    for q in D:
        if q[0] in out or q[1] in out: continue
        if ctg is None or q[6] in ctg or (align and q[0][0]!='S'): by.setdefault(q[0],[]).append(q)
    ws=list(by);p=np.array([1. if w[0]=='S' else .6 for w in ws]);src=np.array([w[0]=='S' for w in ws]);p/=p.sum();net=ls.Listen(att=False,rate=ctg is not None);par=list(net.parameters())
    if align=='dann': cl=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,1));par+=list(cl.parameters())
    opt=torch.optim.AdamW(par,lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()}
    for st in range(steps):
        xs=np.zeros((bs,L,10),'f4');ys=np.zeros((bs,L,6),'f4');hm=np.zeros(bs,'f4');mk=[];yr=[]
        if align: pk=np.concatenate([r.choice(np.flatnonzero(src),bs//2),r.choice(np.flatnonzero(~src),bs//2)])
        else: pk=r.choice(len(ws),bs,p=p)
        for j,w in enumerate(pk):
            q=by[ws[w]][r.integers(len(by[ws[w]]))];f,y=q[2],q[3];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2:s=max((len(f)-3)/L,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;tt=np.minimum(o+np.arange(L)*s,len(f)-2);a=tt.astype(int);g=(tt-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;ys[j]=y[a]*(1-g)+y[a+1]*g;hm[j]=q[4]
            if ctg is not None and q[6] in ctg:
                c=ctg[q[6]]
                for k in range(len(c)):
                    h=(tt>=500*k)&(tt<500*k+500)
                    if np.isfinite(c[k]) and h.sum()*s>350: mk.append((j,h/h.sum()));yr.append((c[k]*s-139)/12)
            u0=r.random()
            if aug and kg and u0<.35: xs[j][:,[b for b in range(10) if b not in kg[q[0][0]]]]=0.      # the band gate of the hospital, as in use
            elif aug and u0<.7:      # a random microphone: a stretch of bands survives; the rest is silent (as behind the band gate) or its own noise
                n_=r.integers(2,9);b0=r.integers(0,11-n_);lost=np.ones(10,bool);lost[b0:b0+n_]=False;u=r.integers(len(nz)-L);k_=r.uniform(.6,1.,lost.sum()).astype('f4');xs[j][:,lost]=0. if pz and r.random()<pz else xs[j][:,lost]*np.sqrt(1-k_**2)+nz[u:u+L][:,lost]*k_
            xs[j]+=r.normal(0,.1,xs[j].shape)
        x=torch.tensor(xs).transpose(1,2)
        if ctg is not None:
            if not yr: continue
            z,n=body(net,x);q_=net.r(z.transpose(1,2))[...,0].repeat_interleave(2,1)[:,:n];l=nn.functional.smooth_l1_loss((q_[[u[0] for u in mk]]*torch.tensor(np.array([u[1] for u in mk]),dtype=torch.float32)).sum(1),torch.tensor(yr,dtype=torch.float32))
            if align:
                h=bs//2;fs_,ft=[v.transpose(1,2)[:,::25].reshape(-1,64) for v in (z[:h],z[h:])];ramp=2/(1+np.exp(-10*st/steps))-1
                if align=='coral': l=l+lam*ramp*((torch.cov(fs_.T)-torch.cov(ft.T))**2).sum()/(4*64)
                else: v=cl(Rev.apply(torch.cat([z[:h].mean(2),z[h:].mean(2)]),lam*ramp))[:,0];l=l+nn.functional.binary_cross_entropy_with_logits(v,torch.cat([torch.ones(h),torch.zeros(h)]))
        else:
            P_=net(x).transpose(1,2);y=torch.tensor(ys);h=torch.tensor(hm)[:,None,None];l=((P_[...,:3]-y[...,:3])**2).mean()+wm*(((P_[...,3:]-y[...,3:])**2)*h).mean()
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(par,1.);opt.step();sch.step()
        with torch.no_grad():
            for a,b in net.state_dict().items(): ema[a].mul_(.99).add_(b,alpha=.01) if b.dtype.is_floating_point else ema[a].copy_(b)
    net.load_state_dict(ema);net.eval();return net
X5=(2,13,16,52,55);XP=(3,14,16,19)      # Bangalore women added later: one is held out in each fold; Naples women added later were never in training
def foldsR(): return [o|{('B',X5[j])} for j,o in enumerate(folds13())]
def foldR(i,FO=foldsR()):
    w=W(i) if i[0]!='b' else ('B',int(re.match(r'b(\d+)',i)[1]))
    if w[0]=='P' and w[1] in XP: return XP.index(w[1])
    return next(j for j in range(5) if w in FO[j])
def swap(DD,T):   # other teacher targets for the fetal track; recordings that this teacher finds without a clear beat are dropped
    o=[]
    for q in DD:
        t=T.get(q[6])
        if t is None or not np.isfinite(t['gain']) or t['gain']<.05: continue
        n=min(len(q[2]),len(t['env']));y=q[3][:n].copy();y[:,:3]=ZS(t['env'])[:n];o.append((q[0],q[1],q[2][:n],y,*q[4:]))
    return o
def allT(): t={**P('S5/teacher12.pkl')};t.update(P('D13/p_teach.pkl')['T']);return t
def data17(T=None):   # mixtures with a randomised maternal heart (mix17.py)
    T=T or allT();D=[]
    for i,L in P('R1/mixes17.pkl').items():
        t=T.get(i)
        if t is None or not np.isfinite(t['gain']) or t['gain']<.05: continue
        for d,s,f,e in L:
            n=min(len(f),len(t['env']));yy=np.zeros((n,6),'f2');yy[:,:3]=ZS(t['env'])[:n];hm=0.
            if d is not None: yy[:,3:]=e[:n];hm=1.
            D.append((W(i),None if d is None else W(d),f[:n],yy,hm,1.,i))
    return D
def per10(r): n=len(r)//500;return np.array([r[k*500:k*500+500].mean() for k in range(n)]) if n else np.array([np.mean(r)])
def few(DD,out,n,sd):   # n persons of each new hospital (Bangalore, Naples), nested over n; Shiraz sound stays
    r=np.random.default_rng(1000+sd);keep=set()
    for h in 'BP': w=sorted({q[0] for q in DD if q[0][0]==h and q[0] not in out});r.shuffle(w);keep|={tuple(map(lambda v:v if isinstance(v,str) else int(v),a)) for a in w[:n]}
    return [q for q in DD if q[0][0]=='S' or q[0] in keep]
class Lazy(dict):
    def __missing__(s,k):
        if k=='ctg': v={i:c for i,c in P('lib/ctg.pkl').items()}
        elif k=='teach': v={i:np.asarray(per10(t['rate']),float) for i,t in allT().items() if t is not None and np.isfinite(t['gain']) and t['gain']>=.05}
        elif k=='pseudo': v=P('R1/pseudo.pkl')
        elif k=='D17': v=data17()
        elif k=='E17': v=dataE(s['D17'])
        elif k=='keep': import teach12 as t12;v={**t12.KEEP,'P':P('D13/p_teach.pkl')['keep'],'E':P('W14/ephno_x.pkl')[1]}
        s[k]=v;return v
def dataE(DD):   # the hospitals and the training part of the exercise sound, with randomised maternal heart
    import design16 as d16
    T=P('W14/e_teach16.pkl');D=list(DD)
    for i,L in P('R1/mixes17e.pkl').items():
        t=T.get(i)
        if t is None or not np.isfinite(t['gain']) or t['gain']<.05: continue
        for d,s,f,e in L:
            n=min(len(f),len(t['env']));yy=np.zeros((n,6),'f2');yy[:,:3]=ZS(t['env'])[:n];hm=0.
            if d is not None: yy[:,3:]=e[:n];hm=1.
            D.append((d16.W(i),None if d is None else W(d),f[:n],yy,hm,1.,i))
    return D
def job(name,s,j,DD,nz,FO,Z):
    """Final design: 'D18'. All other names change exactly one part of it."""
    if name=='E18':
        import design15 as d15
        return train(Z['E17'],nz,d15.foldsE()[j],s,pz=.5,kg=Z['keep'])
    out=FO[j] if j<9 else set();N=Z['D17'];B=dict(pz=.5,kg=Z['keep'])
    if name=='D18': return train(N,nz,out,s,**B)
    if name=='supervised': return train(N,nz,out,s,ctg=Z['ctg'],**B)
    if name=='rate targets': return train(N,nz,out,s,ctg=Z['teach'],**B)
    if name=='self-training': return train(N,nz,out,s,ctg={**Z['pseudo'],**Z['ctg']},**B)
    if name.startswith(('coral','dann')): return train(N,nz,out,s,ctg=Z['ctg'],align=name.split('_')[0],lam=float(name.split('_')[1]),**B)
    if name=='no maternal mixing': return train([q for q in N if q[1] is None],nz,out,s,**B)
    if name=='no random filter': return train(DD,nz,out,s,**B)
    if name=='no blocked bands': return train(N,nz,out,s,aug=False)
    if name=='fetal track only': return train(N,nz,out,s,wm=0.,**B)
    if name=='one clock teacher': return train(swap(N,P('R1/teach_one.pkl')),nz,out,s,**B)
    if name=='no band selection': return train(swap(N,P('R1/teach_fixed.pkl')),nz,out,s,pz=.5)
    if name.startswith('few'): return train(few(N,out,int(name.split('_')[1]),s),nz,out,s,**B)
    raise KeyError(name)
def run(jobs):
    os.makedirs(OUT,exist_ok=True);DD,nz=data13();FO=foldsR();Z=Lazy()
    for name,s,j in jobs:
        f=f"{OUT}{name.replace(' ','_')}__{s}_{j}"
        if os.path.exists(f+'.pt'): continue
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time();n=job(name,s,j,DD,nz,FO,Z);torch.save(n.state_dict(),f+'.tmp');os.replace(f+'.tmp',f+'.pt');print(name,s,j,round(time.time()-t),flush=True)
if __name__=='__main__':
    q=[tuple(l.rstrip('\n').split('|')) for l in open(R1+sys.argv[1])];run([(a,int(b),int(c)) for a,b,c in q])
