"""Fourth hospital (PhysioNet Fetal PCG Database, 22 women with intact files, 333 Hz sound). Same teacher, mixtures and strict test as for Bangalore. The recorder stops at 166 Hz, so all sound of this site, mixtures included, is limited to 150 Hz over a faint white floor: nothing above it can help any method."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mix10 import *
import teach12 as t12;from wtc2 import fetal_fast,FG;from wtc import vit;from bank import B10
from scipy.signal import butter,sosfiltfilt
C=os.path.dirname(H.rstrip('/')) if os.path.basename(H.rstrip('/'))=='lib' else H;O=C+'/D13/';LPF=butter(8,150,fs=1000,output='sos');NB=4   # bands 25-140 Hz lie inside the recorder's range
def lim(x,k): y=sosfiltfilt(LPF,x);return (y+np.random.default_rng(seed(k,31)).normal(0,1e-3*y.std(),len(y))).astype('f4')
def stat(Y):
    s=np.arange(0,len(Y)-499,250);S=np.asarray(fetal_fast(Y.astype(float),None,s,perband=True)[0]);r=[]
    for b in range(10): q,_=vit(S[:,:,b]*20,FG,3.);r.append(S[np.arange(len(q)),q,b].mean())
    return np.array(r)
def go(a):
    i,x=a;p=pool();ms=sorted(p['Xm']);rg=np.random.default_rng(seed(i,777));out=[(None,99,f10(x).astype('f2'),None)]
    for k in range(14):
        d=ms[rg.integers(len(ms))];s=float(rg.uniform(-13,8));m=lim(p['Xm'][d],d);z=np.tile(m,int(np.ceil((len(x)+len(m))/len(m))));o=int(rg.integers(len(z)-len(x))//20*20);z=z[o:o+len(x)];g=sosfiltfilt(BP,np.stack([x,z])).std(1);out.append((d,s,f10(x+z*(g[0]/g[1])*10**(-s/20)).astype('f2'),o//20))
    return i,out
def st1(a): return a[0],stat(a[1])
if __name__=='__main__':
    P0,_,_=pickle.load(open(O+'site_p.pkl','rb'));X={i:lim(x,i) for i,x in P0.items()};tr={i:x for i,x in X.items() if int(i.split('_')[1])%3==0}
    with mp.Pool(2) as q:
        F=dict(zip(X,q.map(f10,X.values(),chunksize=4)));G=dict(q.imap_unordered(st1,[(i,F[i]) for i in tr],chunksize=4));g=np.mean(list(G.values()),0);keep=[j for j in range(NB) if g[j]>=.5*g[:NB].max()]
        print('gain',g.round(3),'kept',[B10[j] for j in keep],flush=True);t12.BS['P']=t12.groups(keep)
    with mp.Pool(2) as q:
        T=dict(q.imap_unordered(t12.teacher,[(i,x,'P') for i,x in tr.items()],chunksize=2));print('teacher',len(T),'gain >= .05',sum(t is not None and t['gain']>=.05 for t in T.values()),flush=True)
        M=dict(q.imap_unordered(go,[(i,x) for i,x in tr.items()],chunksize=2))
    pickle.dump(dict(X=X,F=F,G=G,keep=keep,T=T),open(O+'p_teach.pkl','wb'));pickle.dump(M,open(O+'p_mix.pkl','wb'));print('built',flush=True)
