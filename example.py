"""Heart rate of a synthetic abdominal sound: fetal beat of 142 bpm, louder maternal beat of 81 bpm. Usage: python example.py [recording.wav]"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from dtra import DTRA

def beats(rate,second,f1,f2,n,fs=1000,seed=0):
    """Two short tones per beat with small variations of the interval."""
    r=np.random.default_rng(seed);x=np.zeros(n);t=.2
    while t<n/fs-.5:
        for d,f,a in((0,f1,1.),(second,f2,.7)): k=int((t+d)*fs);u=np.arange(120)/fs;x[k:k+120]+=a*np.sin(2*np.pi*f*u)*np.exp(-((u-.03)/.014)**2)
        t+=60/rate*(1+r.normal(0,.01))
    return x

if __name__=='__main__':
    if len(sys.argv)>1: from scipy.io import wavfile;fs,x=wavfile.read(sys.argv[1])
    else: fs,n=1000,60000;x=beats(142,.16,52,68,n,seed=1)+2*beats(81,.32,38,50,n,seed=2)+np.random.default_rng(0).normal(0,.12,n)
    for k,v in enumerate(DTRA().estimate(x,fs)): print(f'{10*k:4d}-{10*k+10:d} s  {v:6.1f} bpm')
