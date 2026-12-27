"""Proposed method. M1: band gain and band gate; M3: dual-track network; M4: rate paths and owner decision; consensus with a label-trained rate.
The teacher (M2) and the training are in adaptation.py. Research code: the output is a rate estimate, not a diagnosis."""
import os
from fractions import Fraction
import numpy as np
import torch
from torch import nn
from scipy.signal import resample_poly
from . import rhythm as rh

WEIGHTS=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'weights')
GRID=np.arange(56,217,1.)
TAU_F,TAU_M,R_MIN=.5,1.,110.                    # limits of the owner decision
PRIOR_MEAN,PRIOR_SD,PRIOR_WEIGHT,STEP=139.,16.,.1,1.5
_grid={}

# M1 -----------------------------------------------------------------------
def band_gain(sounds):
    """Mean rhythm score of each band along its best path over unlabelled recordings (1 kHz)."""
    out=[]
    for x in sounds:
        Y=rh.envelopes(x).astype(float);s=np.arange(0,len(Y)-499,250);S=np.asarray(rh.rhythm_score(Y,None,s,perband=True)[0])
        out.append([S[np.arange(len(S)),rh.vit(S[:,:,b]*20,rh.FG,3.)[0],b].mean() for b in range(10)])
    return np.mean(out,0)
def kept_bands(gain): return [b for b in range(len(gain)) if gain[b]>=.5*np.max(gain)]
def gate(Y,kept):
    """Eq. (8): bands outside the kept set are closed at the input of the network."""
    Y=np.array(Y,'f4');Y[:,np.setdiff1d(np.arange(Y.shape[1]),kept)]=0;return Y

# M3 -----------------------------------------------------------------------
class DualTrackNet(nn.Module):
    """Shared encoder per band, mean over the bands, twelve dilated blocks. Output: fetal (0-2) and maternal (3-5) track groups."""
    def __init__(s,bands=10,c=64,e=16,dilations=(1,2,4,8,16,32)*2,drop=.1):
        super().__init__();s.f=nn.Conv1d(1,e,6,stride=2,padding=2);s.p=nn.Parameter(torch.randn(bands,e)*.1);s.g=nn.Conv1d(e,e,9,padding=4);s.v=nn.Conv1d(e,c,1)
        s.b=nn.ModuleList([nn.Sequential(nn.GroupNorm(8,c),nn.GELU(),nn.Conv1d(c,c,5,padding=2*d,dilation=d),nn.GELU(),nn.Dropout(drop),nn.Conv1d(c,c,1)) for d in dilations])
        s.o=nn.Sequential(nn.GroupNorm(8,c),nn.GELU(),nn.ConvTranspose1d(c,6,4,stride=2,padding=1))
    def forward(s,x):
        n_,B,n=x.shape;x=nn.functional.pad(x,(0,n%2));h=s.f(x.reshape(n_*B,1,-1))+s.p.repeat(n_,1)[...,None];h=h+nn.functional.gelu(s.g(nn.functional.gelu(h)))
        z=s.v(h).reshape(n_,B,-1,h.shape[-1]).mean(1)
        for b in s.b: z=z+b(z)
        return s.o(z)[...,:n]
def load_networks(folder,fold=9,seeds=range(5)):
    """Networks of all seeds. Fold 9: trained without a held-out fold; folds 0-4: persons of the fold were excluded."""
    N=[]
    for s in seeds:
        n=DualTrackNet();d=torch.load(os.path.join(folder,f'net_{s}_{fold}.pt'),map_location='cpu',weights_only=True);k=set(n.state_dict());n.load_state_dict({a:b for a,b in d.items() if a in k});n.eval();N.append(n)
    return N
def tracks(nets,Y):
    """Mean of the output tracks over the networks, frames x 6."""
    x=torch.tensor(np.asarray(Y,'f4')).T[None]
    with torch.no_grad(): return np.mean([n(x)[0].T.numpy() for n in nets],0).astype('f4')

# M4 -----------------------------------------------------------------------
def _fold(Y,step=100):
    Z=Y-Y.mean(0);Z=(Z/(Z.std()+1e-6)).astype(float);n=len(Z);s=np.arange(0,n-499,step);s=s if s[-1]==n-500 else np.append(s,n-500);g,c=rh.FG,rh._c;rh.FG,rh._c=GRID,_grid
    try: S=np.asarray(rh.rhythm_score(Z,None,s)[0])
    finally: rh.FG,rh._c=g,c
    return s,S.astype('f4')
def _path(S,s,n,lowest,sd=11.,weight=0.):
    g=(GRID>=lowest)&(GRID<211);G=GRID[g];p,_=rh.vit(S[:,g].astype(float),G,STEP,-.5*((G-PRIOR_MEAN)/sd)**2*weight);t=(np.arange(n//500)+.5)*500
    return np.interp(t,s+250,G[p]),np.interp(t,s+250,S[:,g][np.arange(len(p)),p])
def owner_decision(rf,rm,hf,hm):
    """Eq. (13): the maternal path is the fetal rate if the fetal track holds no rhythm and the maternal path is a clear rhythm of 110 bpm or more."""
    return rm if np.median(hf)<TAU_F and np.median(hm)>=TAU_M and np.median(rm)>=R_MIN else rf
def rates(T):
    """One rate per 10 s from the tracks T (frames x 6)."""
    n=len(T);s,F=_fold(T[:,:3]);M=_fold(T[:,3:])[1];rf,_=_path(F,s,n,90,PRIOR_SD,PRIOR_WEIGHT);_,hf=_path(F,s,n,84);rm,hm=_path(M,s,n,56);return owner_decision(rf,rm,hf,hm)
def consensus(b,l,w=.7,tau=10.,s=3.):
    """Eq. (15): rate b moved towards the label-trained rate l; the shift is bounded by 3.71 bpm."""
    b,l=np.asarray(b,float),np.asarray(l,float);return b+(l-b)*w/(1+np.exp((np.abs(b-l)-tau)/s))

class DTRA:
    """estimate(x, fs) returns one fetal heart rate per 10 s. Networks: folder of trained weights or a list from adaptation.train.
    bands: kept bands of the hospital (indices 0-9), from kept_bands(band_gain(unlabelled recordings)). Without this input, the
    bands are selected from the recording itself."""
    def __init__(self,networks='design18_four_hospitals',fold=9,bands=None):
        self.nets=networks if isinstance(networks,(list,tuple)) else load_networks(networks if os.path.isdir(networks) else os.path.join(WEIGHTS,networks),fold);self.bands=bands
    def tracks(self,x,fs):
        x=prepare(x,fs);k=self.bands if self.bands is not None else kept_bands(band_gain([x]));return tracks(self.nets,gate(rh.envelopes(x),k))
    def estimate(self,x,fs): return rates(self.tracks(x,fs))
def prepare(x,fs):
    """First channel, 1 kHz, standardised."""
    x=np.asarray(x,float);x=x if x.ndim==1 else x[:,0]
    if fs!=rh.FS: q=Fraction(rh.FS,int(fs));x=resample_poly(x,q.numerator,q.denominator)
    if len(x)<10*rh.FS: raise ValueError('at least 10 s of sound is needed')
    return ((x-x.mean())/(x.std()+1e-9)).astype('f4')
