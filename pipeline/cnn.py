"""MFCC + CNN-BiLSTM competitor (idea of Moya-Albor 2026; re-implemented). Trained on development women only."""
import sys,os,pickle,re,zlib,numpy as np,torch,torch.nn as nn,time
from scipy.signal import butter,sosfiltfilt
from scipy.fft import dct
torch.set_num_threads(2)
FS=1000;BP=butter(4,[25,200],'bandpass',fs=FS,output='sos');SN=[99,5,0,-5,-10]
def mix(x,n,snr,seed):
    rng=np.random.default_rng(seed); n=np.tile(n,int(np.ceil((len(x)+len(n))/len(n)))); o=rng.integers(len(n)-len(x)); n=n[o:o+len(x)]
    g=sosfiltfilt(BP,np.stack([x,n])).std(1); return x+n*(g[0]/g[1])*10**(-snr/20)
def seed(i,snr): return zlib.crc32(f'{i}|{snr}'.encode())
def fbank(nf=20,f=128,lo=20,hi=400):
    m=lambda q:2595*np.log10(1+q/700);im=lambda q:700*(10**(q/2595)-1);p=im(np.linspace(m(lo),m(hi),nf+2));q=np.fft.rfftfreq(256,1/FS)
    return np.array([np.clip(np.minimum((q-p[k])/(p[k+1]-p[k]),(p[k+2]-q)/(p[k+2]-p[k+1])),0,None) for k in range(nf)])
FB=fbank()
def mfcc(x):
    y=sosfiltfilt(butter(4,[20,400],'bandpass',fs=FS,output='sos'),x);ix=np.arange(0,len(y)-128+1,20)[:,None]+np.arange(128);P=np.abs(np.fft.rfft(y[ix]*np.hanning(128),256))**2
    c=dct(np.log(P@FB.T+1e-10),norm='ortho')[:,:13];c=np.pad(c,((3,4),(0,0)),'edge');return ((c-c.mean(0))/(c.std(0)+1e-6)).astype('f4')
class Net(nn.Module):
    def __init__(s,d=13):
        super().__init__();L=[];c=d
        for o in(32,64,64): L+=[nn.Conv1d(c,o,7,padding=3),nn.BatchNorm1d(o),nn.ReLU(),nn.MaxPool1d(2)];c=o
        s.c=nn.Sequential(*L);s.l=nn.LSTM(64,64,batch_first=True,bidirectional=True);s.o=nn.Sequential(nn.Dropout(.3),nn.Linear(128,1))
    def forward(s,x): h,_=s.l(s.c(x.transpose(1,2)).transpose(1,2));return s.o(h.mean(1))[:,0]
def train(ids,F,ref,ep,sd):
    torch.manual_seed(sd);rng=np.random.default_rng(sd);net=Net();mu=np.mean([ref[i] for i in ids]);opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2);n=ep*len(ids)*4//32;sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,n)
    for k in range(n):
        xs=[];ys=[]
        for i in rng.choice(ids,32):
            f=F[i][rng.integers(len(F[i]))];o=rng.integers(max(1,len(f)-500+1));z=f[o:o+500];s_=1.
            if rng.random()<.8:   # tempo augmentation widens the narrow label range
                s_=rng.uniform(.8,1.25);m=int(500*s_)
                if len(f)>m: o=rng.integers(len(f)-m+1);g=f[o:o+m];t=np.linspace(0,m-1,500);a=t.astype(int);w=(t-a)[:,None];z=g[a]*(1-w)+g[np.minimum(a+1,m-1)]*w
                else: s_=1.
            if len(z)<500:z=np.pad(z,((0,500-len(z)),(0,0)))
            xs.append(z);ys.append((ref[i]*s_-mu)/12)
        l=nn.functional.smooth_l1_loss(net(torch.tensor(np.array(xs),dtype=torch.float32)),torch.tensor(ys,dtype=torch.float32));opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
    net.eval();return net,mu
def predict(m,x):
    net,mu=m;f=mfcc(x);n=max(1,len(x)//10000);w=np.array([np.pad(f[k*500:(k+1)*500],((0,500-len(f[k*500:(k+1)*500])),(0,0))) for k in range(n)])
    with torch.no_grad(): return net(torch.tensor(w,dtype=torch.float32)).numpy()*12+mu
def build(d,nmix=8):
    don=sorted(d['N']);F={}
    for i in d['X']:
        r=np.random.default_rng(seed(i,1234));F[i]=[mfcc(d['X'][i])]
        for k in range(nmix):
            F[i].append((don[r.integers(len(don))] if i not in d['N'] else i,r.uniform(-10,8),int(r.integers(1e9))))
        F[i]=[F[i][0]]+[mfcc(mix(d['X'][i],d['N'][a],s,q)) for a,s,q in F[i][1:]]
    return F
wom=lambda i:int(re.match(r'f(\d+)',i)[1])
def cv(d,ep=60,seeds=(0,)):
    F=build(d);W=np.array(sorted({wom(i) for i in d['X']}));np.random.default_rng(0).shuffle(W);R={}
    for k in range(5):
        te=set(W[k::5]);tr=[i for i in d['X'] if wom(i) not in te];ms=[train(tr,F,d['ref'],ep,s) for s in seeds]
        for i in d['X']:
            if wom(i) in te and i in d['N']:
                for s in SN: x=d['X'][i] if s==99 else mix(d['X'][i],d['N'][i],s,seed(i,s));R[(i,s)]=np.mean([predict(m,x) for m in ms],0)
    return R
