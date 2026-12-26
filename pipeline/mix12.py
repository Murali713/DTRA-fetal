"""Mixtures for the Mendeley recordings: same donors, levels and code as for the other sites."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mix10 import *
_M=None
def go2(a):
    i,x=a;p=pool();ms=sorted(p['Xm']);rg=np.random.default_rng(seed(i,777));out=[(None,99,f10(x).astype('f2'),None)]
    for k in range(14):
        d=ms[rg.integers(len(ms))];s=float(rg.uniform(-13,8));m=p['Xm'][d];z=np.tile(m,int(np.ceil((len(x)+len(m))/len(m))));o=int(rg.integers(len(z)-len(x))//20*20);z=z[o:o+len(x)];g=sosfiltfilt(BP,np.stack([x,z])).std(1);out.append((d,s,f10(x+z*(g[0]/g[1])*10**(-s/20)).astype('f2'),o//20))
    return i,out
if __name__=='__main__':
    m=pickle.load(open(H+'/mend.pkl','rb'))['X']
    with mp.Pool(2) as q: X=dict(q.imap_unordered(go2,[('n'+i,x) for i,x in m.items()]))
    pickle.dump(X,open(H+'/mixes12n.pkl','wb'));print('ok',len(X))
