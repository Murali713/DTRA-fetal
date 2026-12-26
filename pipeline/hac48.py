"""Bhaskaran and Arora (2024), Biomed. Signal Process. Control 92:106018: automatic filter selection with Hilbert autocorrelation (HAC), written from the article. No public code exists; choices the article leaves open are marked [open].
4 s windows; 50 Hz comb; 48 Butterworth band-passes (low edge 10, 20, 30 Hz; width 30 to 190 Hz); Hilbert envelope; autocorrelation; largest and second largest peak at lags 0.3 to 0.75 s; LFP = lag x strongest frequency of the autocorrelation's spectrum, valid within 0.95 to 1.05; states 0, 1, 2 with the 15 bpm rule."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,hilbert,find_peaks,iirnotch,filtfilt,decimate
BANDS=[(lo,lo+w) for w in range(30,200,10) for lo in (10,20,30) if lo+w<=200]
def fseries(x,fs=1000):
    x=np.asarray(x,float)
    for h in range(50,200,50): b,a=iirnotch(h,30,fs);x=filtfilt(b,a,x)
    E=[]
    for lo,hi in BANDS: E.append(np.abs(hilbert(sosfiltfilt(butter(4,[lo,hi],'bandpass',fs=fs,output='sos'),x)))[::10])   # envelope at 100 Hz [open]
    E=np.array(E);n=E.shape[1]//400;F=np.fft.rfftfreq(4096,.01);fr=(F>=80/60)&(F<=200/60);C=np.full((n,len(BANDS),2,2),np.nan)   # window, band, peak, (rate, LFP)
    for k in range(n):
        e=E[:,k*400:k*400+400];e=e-e.mean(1,keepdims=True);Z=np.fft.rfft(e,1024);ac=np.fft.irfft(np.abs(Z)**2)[:,:400];ac=ac/(ac[:,:1]+1e-12);S=np.abs(np.fft.rfft(ac,4096))
        for b in range(len(BANDS)):
            a=ac[b,29:77];p,_=find_peaks(a);p=p[(p>0)&(p<len(a)-1)]
            if len(p)==0: continue
            p=p[np.argsort(-a[p])][:2]
            for j,q in enumerate(p):
                y0,y1,y2=a[q-1],a[q],a[q+1];d=.5*(y0-y2)/(y0-2*y1+y2+1e-12);tau=(q+29+np.clip(d,-.5,.5))*.01;f=F[fr][np.argmax(S[b][fr])];C[k,b,j]=(60/tau,tau*f)
    return C
def hac48(x,fs=1000):
    C=fseries(x,fs);n=len(C);out=np.full(n,np.nan);band=None;prev=None
    for k in range(n):
        R,L=C[k,...,0],C[k,...,1];ok=(L>.95)&(L<1.05);got=False
        if band is not None:                         # state 1: keep the band
            for j in (0,1):
                if np.isfinite(R[band,j]) and abs(R[band,j]-prev)<=15:
                    out[k]=R[band,j];got=True
                    if ok[band,j]: prev=R[band,j]
                    break
            if not got:                              # state 2: any band within 15 bpm, the closest one
                d=np.abs(R-prev);d[~np.isfinite(d)]=99
                if d.min()<=15:
                    b,j=np.unravel_index(d.argmin(),d.shape);out[k]=R[b,j];got=True
                    if ok[b,j]: band,prev=b,R[b,j]
                else: band=None                      # no band: back to state 0 [open]
        if band is None:                             # state 0: LFP closest to 1; largest peak first
            for j in (0,1):
                q=np.abs(L[:,j]-1);q[~ok[:,j]]=9
                if q.min()<9: band=int(q.argmin());prev=R[band,j];out[k]=prev;break
    return out
def rate10(x,fs=1000):
    """one value per 10 s: mean of the valid 4 s values whose window touches it; repeats the nearest where none is valid [open], 139 if none at all"""
    o=hac48(x,fs);m=len(x)//(10*fs);t=np.arange(len(o))*4+2;y=np.array([np.nanmean(o[(t>=10*k)&(t<10*k+10)]) if np.isfinite(o[(t>=10*k)&(t<10*k+10)]).any() else np.nan for k in range(m)]);g=np.isfinite(y)
    return (np.interp(np.arange(m),np.flatnonzero(g),y[g]) if g.any() else np.full(m,139.)),g.mean() if m else 0
