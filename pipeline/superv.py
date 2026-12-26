"""Label-supervised networks on the SAME mixtures as the student: (a) the student's own architecture, (b) a transformer. They learn from the CTG rate, not from beats."""
from student import *
class Reg(nn.Module):
    def __init__(s,kind,c=64):
        super().__init__();s.k=kind
        if kind=='tcn': s.n=TCN(o=c)
        else:
            s.i=nn.Sequential(nn.Conv1d(5,c,7,stride=2,padding=3),nn.GELU(),nn.Conv1d(c,c,5,stride=2,padding=2));s.p=nn.Parameter(torch.randn(1,600,c)*.02);s.n=nn.TransformerEncoder(nn.TransformerEncoderLayer(c,4,128,.1,batch_first=True,norm_first=True,activation='gelu'),4)
        s.o=nn.Sequential(nn.LayerNorm(c),nn.Dropout(.2),nn.Linear(c,1))
    def forward(s,x):
        if s.k=='tcn': h=s.n(x).mean(-1)
        else: z=s.i(x).transpose(1,2);h=s.n(z+s.p[:,:z.shape[1]]).mean(1)
        return s.o(h)[:,0]
def trainr(D,ref,out,sd,kind,steps=1000,bs=24,L=1000,lr=2e-3):
    torch.manual_seed(sd);r=np.random.default_rng(sd);by={}
    for q in D:
        if q[0] not in out and (q[1] is None or q[1] not in out) and q[6] in ref: by.setdefault(q[0],[]).append(q)
    ws=list(by);net=Reg(kind);lr=lr if kind=='tcn' else 1e-3;opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15)
    for st in range(steps):
        xs=np.zeros((bs,L,5),'f4');ys=np.zeros(bs,'f4')
        for j,w in enumerate(r.integers(len(ws),size=bs)):
            q=by[ws[w]][r.integers(len(by[ws[w]]))];f=q[2];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2:s=max((len(f)-3)/L,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;tt=np.minimum(o+np.arange(L)*s,len(f)-2);a=tt.astype(int);g=(tt-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;ys[j]=(ref[q[6]]*s-139)/12;xs[j]+=r.normal(0,.1,xs[j].shape)
        l=nn.functional.smooth_l1_loss(net(torch.tensor(xs).transpose(1,2)),torch.tensor(ys));opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
    net.eval();return net
def predr(net,f,L=1000):
    s=np.arange(0,max(1,len(f)-L+1),500);x=np.stack([np.pad(f[a:a+L],((0,L-len(f[a:a+L])),(0,0))) for a in s]).astype('f4')
    with torch.no_grad():return np.full(max(1,len(f)//500),np.median(net(torch.tensor(x).transpose(1,2)).numpy())*12+139)
def loadr():
    T,M=pickle.load(open(H+'/teacher.pkl','rb'));X=pickle.load(open(H+'/mixes.pkl','rb'))
    return [(W(i),None if d is None else W(d),f,None,0,s,i) for i,L in X.items() for d,s,f,o in L if i[0]=='f']
