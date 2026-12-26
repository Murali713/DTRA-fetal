"""One label-free network for four hospitals. Fold j holds out women of every site at once."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import design12 as d12
from design12 import *
_W=d12.W
def W(i): return ('P',int(i[1:3])) if i[0]=='p' else _W(i)
d12.W=W
def data13():
    D,nz=data();T=P('D13/p_teach.pkl')['T'];M=P('lib/teacher.pkl')[1]
    for i,L in P('D13/p_mix.pkl').items():
        t=T.get(i)
        if t is None or not np.isfinite(t['gain']) or t['gain']<.05: continue
        for d,s,f,o in L:
            n=min(len(f),len(t['env']));yy=np.zeros((n,6),'f2');yy[:,:3]=ls.zs(t['env'])[:n];hm=0.
            if d is not None: m=ls.zs(M[d]);k=int(np.ceil((n+o)/len(m)));yy[:,3:]=np.tile(m,(k,1))[o:o+n];hm=1.
            D.append((W(i),None if d is None else W(d),f[:n],yy,hm,1.,i))
    return D,nz
def folds13():
    fo=folds();w=sorted({W(i) for i in P('D13/p_teach.pkl')['F']});np.random.default_rng(0).shuffle(w);return [fo[j]|{('P',int(b)) for a,b in w[j::5]} for j in range(5)]
if __name__=='__main__':
    O=C+'/D13/';DD,nz=data13();FO=folds13();print(len(DD),{k:len({q[0] for q in DD if q[0][0]==k}) for k in 'SBNP'},flush=True)
    te={**{q:x for q,x in P('mic_dev.pkl').items()},**P('dev_f10.pkl'),**P('bmix2_f10.pkl'),**{('n'+i,s):x for (i,s),x in P('mend_f10.pkl').items()},**P('D13/p_test.pkl')[2]};lk={**P('mic_test.pkl'),**P('test_f10.pkl')}   # full nets (fold 9) are for the 24 set-aside Shiraz women
    for s,j in [(s,j) for s in range(5) for j in range(5)]+[(s,9) for s in range(5)]:
        f=f'{O}net_{s}_{j}'
        if os.path.exists(f+'.pkl'): continue
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time();out=FO[j] if j<9 else set();net=ls.trainL(DD,nz,out,s,att=False);R={q:ls.runL(net,x) for q,x in (te if j<9 else lk).items() if j==9 or W(q[0]) in out}
        s5.torch.save(net.state_dict(),f+'.pt');pickle.dump(R,open(f+'.tmp','wb'));os.replace(f+'.tmp',f+'.pkl');print(s,j,len(R),round(time.time()-t),flush=True)
