
import os; os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,pickle,multiprocessing as mp
sys.path.insert(0,os.path.dirname(__file__))
from v2 import *
B5=((25,40),(40,60),(60,90),(90,140),(140,200));H=os.path.dirname(__file__)
P=None
def pool():
    global P
    if P is None:P=pickle.load(open(H+'/pool.pkl','rb'))
    return P
def teacher(i):
    x=pool()['Xf'][i]
    if len(x)<12000:return i,None
    o=v2(x);nw=len(o['st']);bs=None
    for h in o['H']:
        for f in h['f']:
            if np.isnan(f['wr']).any() or np.isnan(f['J']).any():continue
            s=10*nw*f['J'].mean()-.5*((np.median(f['wr'])-139)/11)**2*.5*nw-(0 if h['c'] is None else 2*nw)
            if bs is None or s>bs[0]:bs=(s,h,f)
    if bs is None:return i,None
    _,h,f=bs;Y=features(x);Z=Y
    if h['c'] is not None:G,Q,r,mu,v=chain(Y,RM,h['c'],12,.38);Z=Y-G@mu
    G,Q,r,mu,v=chain(Z,np.arange(84,216,2.),f['cen'],14,.42,K=6);e=G@mu
    return i,dict(env=e.astype('f4'),rate=(Q@r).astype('f4'),gain=float(f['J'].mean()-h['S0'].mean()),q=float(f['q']),wr=f['wr'],c=h['c'])
def mteacher(i):
    x=pool()['Xm'][i];Y=features(x);st,L=mat_scores(Y);p,_=vit(L*20,RM,4.,-.5*((RM-82)/20)**2/5);G,Q,r,mu,v=chain(Y,RM,float(np.median(RM[p])),12,.38);return i,(G@mu).astype('f4')
W=lambda i:(i[0]=='b',int(re.match(r'[fmb](\d+)',i)[1]))
def mixes(i,n=14):
    p=pool();x=p['Xf'][i];ms=sorted(p['Xm']);rg=np.random.default_rng(seed(i,777));out=[(None,99,features(x,bands=B5).astype('f4'),None)]
    own='m'+re.match(r'[fb](\d+)',i)[1]
    for k in range(n):
        d=own if (i[0]=='f' and own in p['Xm'] and k%4==0) else ms[rg.integers(len(ms))];s=float(rg.uniform(-13,8));m=p['Xm'][d]
        z=np.tile(m,int(np.ceil((len(x)+len(m))/len(m))));o=int(rg.integers(len(z)-len(x))//20*20);z=z[o:o+len(x)];g=sosfiltfilt(BP,np.stack([x,z])).std(1)
        out.append((d,s,features(x+z*(g[0]/g[1])*10**(-s/20),bands=B5).astype('f4'),o//20))
    return i,out
if __name__=='__main__':
    p=pool()
    with mp.Pool(2) as q:
        T=dict(q.imap_unordered(teacher,list(p['Xf']),chunksize=2));M=dict(q.imap_unordered(mteacher,list(p['Xm'])));pickle.dump((T,M),open(H+'/teacher.pkl','wb'));print('teacher',flush=True)
        X=dict(q.imap_unordered(mixes,[i for i in p['Xf'] if T[i] is not None],chunksize=2))
    pickle.dump(X,open(H+'/mixes.pkl','wb'));print('mixes')
