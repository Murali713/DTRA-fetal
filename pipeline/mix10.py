import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bank import *
import multiprocessing as mp,pickle
def go(i,n=14):   # the same donors, SNRs and offsets as teach.mixes, with ten bands
    p=pool();x=p['Xf'][i];ms=sorted(p['Xm']);rg=np.random.default_rng(seed(i,777));out=[(None,99,f10(x).astype('f2'),None)];own='m'+re.match(r'[fb](\d+)',i)[1]
    for k in range(n):
        d=own if (i[0]=='f' and own in p['Xm'] and k%4==0) else ms[rg.integers(len(ms))];s=float(rg.uniform(-13,8));m=p['Xm'][d]
        z=np.tile(m,int(np.ceil((len(x)+len(m))/len(m))));o=int(rg.integers(len(z)-len(x))//20*20);z=z[o:o+len(x)];g=sosfiltfilt(BP,np.stack([x,z])).std(1);out.append((d,s,f10(x+z*(g[0]/g[1])*10**(-s/20)).astype('f2'),o//20))
    return i,out
if __name__=='__main__':
    p=pool();T=pickle.load(open(H+'/teacher.pkl','rb'))[0]
    with mp.Pool(2) as q: X=dict(q.imap_unordered(go,[i for i in p['Xf'] if T[i] is not None],chunksize=2))
    r=np.random.default_rng(5);X['noise']=f10(r.normal(size=600000)).astype('f2');pickle.dump(X,open(H+'/mixes10.pkl','wb'));print('mixes10',len(X))
