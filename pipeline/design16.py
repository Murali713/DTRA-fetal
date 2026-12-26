"""Design 16 (one-clock rule). Four hospitals plus adult exercise sound, label-free, to test adaptation against exact ECG truth. Fold j holds out persons."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import design13 as d13;from design13 import *
_w=d13.W
def W(i): return ('E',int(i[1:3])) if i[0]=='e' else _w(i)
def data15():
    D,nz=data13();T=P('W14/e_teach16.pkl');M=P('lib/teacher.pkl')[1]
    for i,L in P('W14/e_mix.pkl').items():
        t=T.get(i)
        if t is None or not np.isfinite(t['gain']) or t['gain']<.05: continue
        for d,s,f,o in L:
            n=min(len(f),len(t['env']));yy=np.zeros((n,6),'f2');yy[:,:3]=ls.zs(t['env'])[:n];hm=0.
            if d is not None: m=ls.zs(M[d]);k=int(np.ceil((n+o)/len(m)));yy[:,3:]=np.tile(m,(k,1))[o:o+n];hm=1.
            D.append((W(i),None if d is None else W(d),f[:n],yy,hm,1.,i))
    return D,nz
def foldsE():
    w=np.arange(11);np.random.default_rng(0).shuffle(w);return [{('E',int(b)) for b in w[j::5]} for j in range(5)]
if __name__=='__main__':
    DD,nz=data15();FO=foldsE();print(len(DD),flush=True)
    for s,j in [(s,j) for s in range(5) for j in range(5)]:
        f=f'{C}/W14/fnet_{s}_{j}'
        if os.path.exists(f+'.pt'): continue
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time();n=ls.trainL(DD,nz,FO[j],s,att=False);s5.torch.save(n.state_dict(),f+'.tmp');os.replace(f+'.tmp',f+'.pt');print(s,j,round(time.time()-t),flush=True)
