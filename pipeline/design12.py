"""Design 12: one label-free network per seed and fold, trained on unlabelled sound of all three sites with the self-tuning teacher. Fold j holds out women of every site at once."""
import os,sys,re,pickle,time,numpy as np
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import seeds5 as s5,listen as ls,student as st_;C=s5.C;P=s5.P
def W(i):
    if i[0]=='n': a=re.match(r'nB(\d+)_P(\d+)',i);return ('N',int(a[1])*10+int(a[2]))
    return st_.W(i)
def data(gmin=.05,sites='SBN'):
    T=P('S5/teacher12.pkl');M=P('lib/teacher.pkl')[1];X=P('lib/mixes10.pkl');nz=X.pop('noise');X.update(P('lib/mixes12n.pkl'));D=[]
    for i,L in X.items():
        t=T.get(i)
        if W(i)[0] not in sites or t is None or not np.isfinite(t['gain']) or t['gain']<gmin: continue
        for d,s,f,o in L:
            n=min(len(f),len(t['env']));yy=np.zeros((n,6),'f2');yy[:,:3]=ls.zs(t['env'])[:n];hm=0.
            if d is not None: m=ls.zs(M[d]);k=int(np.ceil((n+o)/len(m)));yy[:,3:]=np.tile(m,(k,1))[o:o+n];hm=1.
            D.append((W(i),None if d is None else W(d),f[:n],yy,hm,1.,i))
    return D,nz
def folds():
    fo=st_.folds(list(P('lib/dev.pkl')['X']));wb=sorted({st_.W(q[0]) for q in P('bmix2_f10.pkl')});np.random.default_rng(0).shuffle(wb);wn=sorted({W('n'+i) for i,_ in P('mend_f10.pkl')});np.random.default_rng(0).shuffle(wn)
    return [set(fo[j])|{tuple(w) if w[0]!='N' else ('N',int(w[1])) for w in [(a,int(b)) for a,b in list(wb[j::5])+list(wn[j::5])]} for j in range(5)]
if __name__=='__main__':
    O=C+'/S12/';os.makedirs(O,exist_ok=True);DD,nz=data();FO=folds();print(len(DD),{k:len({q[0] for q in DD if q[0][0]==k}) for k in 'SBN'},flush=True)
    te={**{q:x for q,x in P('mic_dev.pkl').items()},**P('dev_f10.pkl'),**P('bmix2_f10.pkl'),**{('n'+i,s):x for (i,s),x in P('mend_f10.pkl').items()}};lk={**P('mic_test.pkl'),**P('test_f10.pkl')}
    for s,j in [(s,j) for s in range(5) for j in range(5)]+[(s,9) for s in range(5)]:
        f=f'{O}net_{s}_{j}'
        if os.path.exists(f+'.pkl'): continue
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time();out=FO[j] if j<9 else set();net=ls.trainL(DD,nz,out,s,att=False);R={q:ls.runL(net,x) for q,x in (te if j<9 else lk).items() if j==9 or W(q[0]) in out}
        s5.torch.save(net.state_dict(),f+'.pt');pickle.dump(R,open(f+'.tmp','wb'));os.replace(f+'.tmp',f+'.pkl');print(s,j,len(R),round(time.time()-t),flush=True)
