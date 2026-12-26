"""Downloads selected EPHNOGRAM recordings one at a time (PhysioNet, ODC-BY), checks the checksum, keeps ECG and main heart sound at 1 kHz, removes the big file."""
import subprocess,os,hashlib,numpy as np
from scipy.signal import resample_poly
O=os.environ.get('FHR_EXT','ext')+'/ephno/';B='https://physionet.org/files/ephnogram/1.0.0/';S=O+'SHA256SUMS.txt'
if not os.path.exists(S): subprocess.run(['curl','-sSL','--fail',B+'SHA256SUMS.txt','-o',S])
H={l.split()[1]:l.split()[0] for l in open(S) if l.strip()}
for k in (1,2,29,31,32,33,34,36,47,55,56,59,60,61,62,64,65,66,67,68,69,35,39,46,52,25):
    n=f'ECGPCG{k:04d}';f=O+n+'.dat';o=O+f'small/{n}.npz'
    if os.path.exists(o): continue
    h=subprocess.run(['curl','-sSL','--fail',B+f'WFDB/{n}.hea'],capture_output=True,text=True).stdout.splitlines();_,nc,fs,L=h[0].split()[:4];nc=int(nc);names=[l.split()[-1] for l in h[1:1+nc]]
    r=subprocess.run(['curl','-sSL','--fail','--retry','3','--retry-delay','20','--max-time','900',B+f'WFDB/{n}.dat','-o',f]).returncode;d=open(f,'rb').read();ok=hashlib.sha256(d).hexdigest()==H.get(f'WFDB/{n}.dat')
    x=np.frombuffer(d,'<i2').reshape(-1,nc);y=[resample_poly(x[:,names.index(c)].astype('f4'),1,int(fs)//1000).astype('f4') for c in('ECG','PCG')];np.savez(o,ecg=y[0],pcg=y[1],sat=np.mean(np.abs(x[:,names.index('PCG')].astype(int))>=32700));os.remove(f);print(n,'checksum',ok,nc,fs,x.shape[0]//int(fs),'s',flush=True)
print('done')
