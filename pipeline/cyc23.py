"""Bhaskaran and Arora (2024, online 2023), Biomed. Signal Process. Control 88:105010: cyclic repetition frequency with validation, written from the article. Choices it leaves open are marked [open].
4th-order Butterworth band-pass; analytic signal x of one window; S(a,f)=X(f+a/2)X*(f-a/2), the transform of the cyclic autocorrelation; phi(a)=sum over f of |S|, i.e. the autocorrelation of |X|; largest, then second largest peak; valid if within 15 bpm of the last valid rate (state 1) and at least 2 harmonic peaks."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,hilbert,find_peaks
def window(e,fs,nfft=32768):
    X=np.abs(np.fft.fft((e-e.mean())*np.hanning(len(e)),nfft))[:nfft//2]         # window shape [open]
    A=np.fft.irfft(np.abs(np.fft.rfft(X,2*nfft))**2)[:int(14*nfft/fs)];a=np.arange(len(A))*fs/nfft
    p,_=find_peaks(A);pa=a[p];q=p[(pa>=80/60)&(pa<=200/60)];q=q[np.argsort(-A[q])][:2];r=[]
    for z in q: r.append((60*a[z],sum(np.any(np.abs(pa-k*a[z])<=.12) for k in (2,3,4))))      # harmonics 2 to 4, 0.12 Hz tolerance [open]
    return r
def rate10(x,fs=1000,band=(20,200),win=4):
    y=hilbert(sosfiltfilt(butter(4,band,'bandpass',fs=fs,output='sos'),np.asarray(x,float)));L=int(win*fs);n=len(y)//L;o=np.full(n,np.nan);prev=None
    for k in range(n):
        for f,h in window(y[k*L:k*L+L],fs):
            if h>=2 and (prev is None or abs(f-prev)<=15): o[k]=prev=f;break
    m=len(x)//(10*fs);t=(np.arange(n)+.5)*win;v=np.array([np.nanmean(o[(t>=10*k)&(t<10*k+10)]) if np.isfinite(o[(t>=10*k)&(t<10*k+10)]).any() else np.nan for k in range(m)]);g=np.isfinite(v)
    return (np.interp(np.arange(m),np.flatnonzero(g),v[g]) if g.any() else np.full(m,139.)),float(g.mean())
