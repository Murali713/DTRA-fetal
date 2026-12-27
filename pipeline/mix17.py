"""Mixtures with a randomised maternal heart: as before (same teacher targets, 14 mixtures, level -13 to +8 dB), but the maternal sound passes a random smooth filter (a random microphone and body transmission) and a random change of tempo. No recording of another dataset is added."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mix10 import *
import site13 as s13,listen as ls
from scipy.signal import resample
C=os.path.dirname(H.rstrip('/'));NB=14;KN=np.log(np.array([20,40,80,160,320,500.]))
def shape(z,rg,sd=9.):   # gain curve with six knots in frequency, standard deviation in dB
    F=np.fft.rfft(z);f=np.fft.rfftfreq(len(z),1e-3);g=np.interp(np.log(np.maximum(f,20)),KN,rg.normal(0,sd,len(KN)));return np.fft.irfft(F*10**(g/20),len(z))
def one(a):
    i,x,kind=a;p=pool();ms=sorted(p['Xm']);M=pickle.load(open(H+'/teacher.pkl','rb'))[1] if one.M is None else one.M;one.M=M;rg=np.random.default_rng(seed(i,1717));out=[(None,99,f10(x).astype('f2'),None)];own='m'+re.match(r'[fb](\d+)',i)[1] if i[0] in 'fb' else ''
    for k in range(NB):
        d=own if (i[0]=='f' and own in p['Xm'] and k%4==0) else ms[rg.integers(len(ms))];s=float(rg.uniform(-13,8));m=p['Xm'][d];q=float(rg.uniform(.8,1.3))      # q>1: slower heart
        n=int(round(len(m)*q));m2=np.interp(np.arange(n)/q,np.arange(len(m)),m);e=ls.zs(M[d]);z=np.tile(m2,int(np.ceil((len(x)+n)/n))+1);o=int(rg.integers(n));z=z[o:o+len(x)]
        if rg.random()<.8: z=shape(z,rg)
        if kind=='p': z=s13.lim(z,f'{i}{k}')
        g=sosfiltfilt(BP,np.stack([x,z])).std(1);f=f10(x+z*(g[0]/g[1])*10**(-s/20)).astype('f2');t=((np.arange(len(f))*20+10+o)%n)/q/20;yy=np.stack([np.interp(t,np.arange(len(e))+.5,e[:,c]) for c in range(3)],1).astype('f2');out.append((d,s,f,yy))
    return i,out
one.M=None
if __name__=='__main__':
    import time;t=time.time();T=pickle.load(open(C+'/S5/teacher12.pkl','rb'));Q=pickle.load(open(C+'/D13/p_teach.pkl','rb'));T.update(Q['T']);p=pool();m=pickle.load(open(H+'/mend.pkl','rb'))['X'];ok=lambda i:T.get(i) is not None and np.isfinite(T[i]['gain']) and T[i]['gain']>=.05
    J=[(i,x,i[0]) for i,x in {**p['Xf'],**{'n'+i:x for i,x in m.items()},**{i:Q['X'][i] for i in Q['T']}}.items() if ok(i)];print(len(J),flush=True)
    with mp.get_context('fork').Pool(int(sys.argv[1]) if len(sys.argv)>1 else 2) as q: X=dict(q.imap_unordered(one,J,chunksize=2))
    pickle.dump(X,open(C+'/R1/mixes17.pkl','wb'));print('saved',len(X),round(time.time()-t),flush=True)
