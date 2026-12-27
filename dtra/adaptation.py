"""Label-free adaptation: two-clock teacher (M2), mixtures with randomly filtered maternal sound, band gate and blocked bands, training of the dual-track network (M3)."""
import numpy as np
import torch
from torch import nn
from scipy.signal import butter,sosfiltfilt
from . import rhythm as rh
from .method import DualTrackNet,band_gain,gate,kept_bands

BP=butter(4,[25,200],'bandpass',fs=rh.FS,output='sos')
MIN_GAIN,MIN_SINGLE=.05,100.
KNOTS=np.log(np.array([20,40,80,160,320,500.]))                    # random maternal filter: knots (Hz), 9 dB

def band_groups(kept):
    """The kept bands joined with their neighbours into at most three groups."""
    return tuple((rh.B10[a[0]][0],rh.B10[a[-1]][1]) for a in np.array_split(kept,min(3,len(kept))))
def _three(e): return (e if e.shape[1]>=3 else np.concatenate([e]+[e.mean(1,keepdims=True)]*(3-e.shape[1]),1))[:,:3].astype('f4')
def teacher(x,groups):
    """Target envelope of the fetus and its gain for one recording (1 kHz), or None. No heart rate label is used."""
    if len(x)<12000: return None
    o=rh.two_clocks(x,feat=dict(bands=groups));nw=len(o['st']);best=None
    for h in o['H']:
        for f in h['f']:
            if np.isnan(f['wr']).any() or np.isnan(f['J']).any(): continue
            q=10*nw*f['J'].mean()-.5*((np.median(f['wr'])-139)/11)**2*.5*nw-(0 if h['c'] is None else 2*nw)
            if best is None or q>best[0]: best=(q,h,f)
    if best is None: return None
    _,h,f=best;Y=rh.features(x,bands=groups);Z=Y;grid=np.arange(84,216,2.);gain=float(f['J'].mean()-h['S0'].mean())
    if h['c'] is not None and h['c']>=MIN_SINGLE and not (np.isfinite(gain) and gain>=MIN_GAIN):      # one provable clock in the fetal range
        G,Q,r,mu,_=rh.chain(Y,grid,h['c'],14,.42,K=6);b,_=rh.angles(G);g=float(rh.jscore(Y,[(b,5,1.)],np.arange(0,len(Y)-499,250)).mean())
        if np.isfinite(g) and g>=MIN_GAIN: return dict(target=_three(G@mu),gain=g,rate=(Q@r).astype('f4'))
    if h['c'] is not None: G,Q,r,mu,_=rh.chain(Y,rh.RM,h['c'],12,.38);Z=Y-G@mu
    G,Q,r,mu,_=rh.chain(Z,grid,f['cen'],14,.42,K=6);return dict(target=_three(G@mu),gain=gain,rate=(Q@r).astype('f4'))
def maternal_target(z):
    """Envelope of one clock fitted to a recording of the maternal heart (1 kHz)."""
    Y=rh.features(z);_,L=rh.mat_scores(Y);p,_=rh.vit(L*20,rh.RM,4.,-.5*((rh.RM-82)/20)**2/5);G,_,_,mu,_=rh.chain(Y,rh.RM,float(np.median(rh.RM[p])),12,.38);return (G@mu).astype('f4')
def _standard(e): e=e-e.mean(0);return e/(e.std()+1e-6)
def random_filter(z,rg,sd=9.):
    """Smooth gain curve with six normally distributed knots (dB) between 20 and 500 Hz."""
    F=np.fft.rfft(z);f=np.fft.rfftfreq(len(z),1/rh.FS);g=np.interp(np.log(np.maximum(f,20)),KNOTS,rg.normal(0,sd,len(KNOTS)));return np.fft.irfft(F*10**(g/20),len(z))
def maternal_stretch(z,m,n,rg):
    """n samples of maternal sound with a random tempo (0.8 to 1.3) and a random filter (80%), and the target envelope m of the same stretch."""
    q=rg.uniform(.8,1.3);k=int(round(len(z)*q));v=np.interp(np.arange(k)/q,np.arange(len(z)),z);u=np.tile(v,int(np.ceil((n+k)/k))+1);o=int(rg.integers(k));u=u[o:o+n];t=((np.arange(n//20)*20+10+o)%k)/q/20
    if rg.random()<.8: u=random_filter(u,rg)
    return u,np.stack([np.interp(t,np.arange(len(m))+.5,m[:,c]) for c in range(3)],1)
def examples(sounds,mothers,groups,mixtures=14,seed=0,kept=None):
    """sounds: person -> list of recordings; mothers: person -> maternal recording; kept: bands of the gate of this hospital.
    Returns (person, mother, input, target, mask, kept)."""
    rg=np.random.default_rng(seed);M={k:(z,_standard(maternal_target(z))) for k,z in mothers.items()};names=sorted(M);D=[]
    for w,L in sounds.items():
        for x in L:
            t=teacher(x,groups)
            if t is None or not t['gain']>=MIN_GAIN: continue
            y=_standard(t['target'])
            for k in range(mixtures+1):
                d=None;v=x;yy=np.zeros((len(y),6),'f4');yy[:,:3]=y
                if k: d=names[rg.integers(len(names))];u,m=maternal_stretch(*M[d],len(x),rg);g=sosfiltfilt(BP,np.stack([x,u])).std(1);v=x+u*(g[0]/g[1])*10**(-rg.uniform(-13,8)/20);n=min(len(m),len(yy));yy[:n,3:]=m[:n]
                Y=rh.envelopes(v);n=min(len(Y),len(yy));D.append((w,d,Y[:n],yy[:n],float(k>0),kept))
    return D
def train(D,seed=0,held_out=(),steps=1000,batch=12,L=1000,lr=2e-3):
    """One network. Persons in held_out are removed as recorded persons and as mothers."""
    torch.manual_seed(seed);r=np.random.default_rng(seed);noise=rh.envelopes(np.random.default_rng(5).normal(size=600000));by={}
    for q in D:
        if q[0] not in held_out and q[1] not in held_out: by.setdefault(q[0],[]).append(q)
    who=list(by);net=DualTrackNet();opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.15);ema={a:b.clone() for a,b in net.state_dict().items()}
    for _ in range(steps):
        xs=np.zeros((batch,L,10),'f4');ys=np.zeros((batch,L,6),'f4');mask=np.zeros(batch,'f4')
        for j in range(batch):
            q=by[who[r.integers(len(who))]];_,_,f,y,mask[j],kept=q[r.integers(len(q))];s=r.uniform(.78,1.28);m=int(L*s)+1
            if len(f)<m+2: s=max((len(f)-3)/L,.78);m=min(int(L*s)+1,len(f)-2)
            o=r.integers(len(f)-m-1) if len(f)>m+1 else 0;t=np.minimum(o+np.arange(L)*s,len(f)-2);a=t.astype(int);g=(t-a)[:,None].astype('f4');xs[j]=f[a]*(1-g)+f[a+1]*g;ys[j]=y[a]*(1-g)+y[a+1]*g
            p=r.random()
            if p<.35 and kept is not None: xs[j]=gate(xs[j],kept)                                       # band gate of the hospital, as in use
            elif p<.7:                                                                                   # simulated microphone: a stretch of bands is kept
                k=r.integers(2,9);b=r.integers(0,11-k);lost=np.ones(10,bool);lost[b:b+k]=False;u=r.integers(len(noise)-L);w=r.uniform(.6,1.,lost.sum()).astype('f4');xs[j][:,lost]=0 if r.random()<.5 else xs[j][:,lost]*np.sqrt(1-w**2)+noise[u:u+L][:,lost]*w
            xs[j]+=r.normal(0,.1,xs[j].shape)
        P=net(torch.tensor(xs).transpose(1,2)).transpose(1,2);y=torch.tensor(ys);h=torch.tensor(mask)[:,None,None];loss=((P[...,:3]-y[...,:3])**2).mean()+.5*(((P[...,3:]-y[...,3:])**2)*h).mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        with torch.no_grad():
            for a,b in net.state_dict().items(): ema[a].mul_(.99).add_(b,alpha=.01) if b.dtype.is_floating_point else ema[a].copy_(b)
    net.load_state_dict(ema);net.eval();return net
def adapt(sounds,mothers,seeds=range(5),**kw):
    """Complete label-free adaptation to a hospital. Returns the networks and the indices of the kept bands, the two inputs of DTRA."""
    kept=kept_bands(band_gain([x for L in sounds.values() for x in L]));D=examples(sounds,mothers,band_groups(kept),kept=kept);return [train(D,s,**kw) for s in seeds],kept
