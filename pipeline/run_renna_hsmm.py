"""Runs the authors' renna_hsmm_pretrained.py unchanged; only where the toolbox's heart-cycle search range is empty (rates above 150 bpm) the shortest allowed systole of 0.2 s is used instead of stopping."""
import sys,os,runpy,numpy as np,pyPCG.lr_hsmm as L
o=L._get_hr_sys
def safe(sig,fs,pre=(25,400),lo=30,hi=120):
    try: return o(sig,fs,pre,lo,hi)
    except ValueError:
        import scipy.signal as sg
        s=L._spike_removal(sg.sosfiltfilt(sg.butter(4,pre,'bandpass',output='sos',fs=fs),sig),fs);y=L._h_envelope_feature(s,fs);y=y-y.mean();c=sg.correlate(y,y);c=c[len(y):];a=round(60/hi*fs);b=round(60/lo*fs);return 60/((np.argmax(c[a:b])+a)/fs),.2
L._get_hr_sys=safe
os.chdir(os.environ.get('FHR_EXT','ext')+'/bench/methods/renna');sys.path.insert(0,'.');T,O=sys.argv[1:3];sys.argv=['renna_hsmm_pretrained.py',T,O];runpy.run_path('renna_hsmm_pretrained.py',run_name='__main__')
