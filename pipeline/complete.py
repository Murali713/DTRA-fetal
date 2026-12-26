"""Completes the comparison: the methods that were not yet scored in the larger test (Bangalore, Naples), in the third exact-heartbeat test and at Shiraz. Same stretches, mixtures, references and error measure as confirm.py, confirm2.py and score17.py. No setting is changed; networks with labels are the ones trained at Shiraz."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,multiprocessing as mp,re,inspect
import confirm as c1,comp as CP,cnn as K_,hac48,cyc23,bank,torch,listen as ls,score13 as sc,site13 as s13
from score5 import *;from fhrlib import mix,seed
torch.set_num_threads(1);LV=(5,0,-5,-10);NET={}
def tw(k):
    if k not in NET: n=ls.Listen(att=False,rate=True);n.load_state_dict(torch.load(f'{C}/Lf/twin_{k}.pt'));n.eval();NET[k]=n
    return NET[k]
def cn(k):
    if ('c',k) not in NET: d=K_.Net();d.load_state_dict(torch.load(f'{C}/final/segcnn_{k}.pt'));d.eval();NET['c',k]=d
    return NET['c',k]
def labelled(y,f):
    c=ev.smo(np.mean([K_.predict((cn(k),139.),y) for k in range(5)],0),.25);return {'Label-trained network':np.mean([ls.runL(tw(k),f) for k in range(5)],0),'CNN-BiLSTM':c,'TS+CNN':ev.ts_cnn(CP.ts_acf(y),c)}
def far(a):
    i,x,r,ds=a;res={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{i}|{d}|confirm',s)).astype('f4');f=bank.f10(y);m=len(f)//500;st,S=c1.perb(f)
        e={**labelled(y,f),'Folding 140-350 Hz':mich.dec(S[:,:,4:8].sum(-1),st,m,*RM['fixed 140-350'][1]),'Filter selection (2024)':hac48.rate10(y)[0],'Cyclic with validation (2023)':cyc23.rate10(y,1000,(20,200),4)[0],'check':np.interp((np.arange(m)+.5)*500,st+250,FRg[vit(S[:,:,:3].sum(-1)*2,FRg,3,ev.prior(.3))[0]])}
        res[(d,s)]={k:float(np.nanmean(np.abs(sc.pad(v)-r))) for k,v in e.items()}
    return i,res
def exa(a):
    q,x,r,ds,j=a;res={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{q}|{d}|ecg3',s)).astype('f4');f=bank.f10(y);o=labelled(y,f);res[(d,s)]={k:sc.pad(v) for k,v in o.items()}
    return q,r,res
class Stop(Exception): pass
def jobs(main,ns):   # runs the original main up to its pool and hands back its job list, so that stretches and donors are identical
    src=inspect.getsource(main);src=src[:src.index("    with mp.get_context('fork')")]+"    return J\n";exec(src,ns);return ns['main']()
if __name__=='__main__':
    t=time.time();J1=jobs(c1.main,vars(c1));import confirm2 as c2
    s=open(c2.__file__).read();s=s[s.index("if __name__=='__main__':"):];s="def main():\n    if 1:\n"+"\n".join('    '+l for l in s.split('\n')[1:] if 'time.sleep' not in l);s=s[:s.index("        with mp.get_context")]+"        return J\n";ns=dict(vars(c2));exec(s,ns);J2=ns['main']()
    import score17 as s7;src=inspect.getsource(s7.main).replace("if v[0]==w and k not in used","if v[0]==w and k not in used");ns7=dict(vars(s7));src=src[:src.index("    print('pieces'")]+"    return J\n";exec(src,ns7);J3=ns7['main']()
    print('jobs',len(J1),len(J2),len(J3),round(time.time()-t),flush=True)
    with mp.get_context('fork').Pool(2) as p:
        for nm,fn,J in (('exa',exa,J3),('far',far,J1+J2)):
            R=[];t=time.time()
            for z,o in enumerate(p.imap_unordered(fn,J)):
                R.append(o)
                if z%10==9: print(nm,z+1,round(time.time()-t),flush=True);pickle.dump(R,open(f'{C}/CF/complete_{nm}.pkl','wb'))
            pickle.dump(R,open(f'{C}/CF/complete_{nm}.pkl','wb'));print('saved',nm,flush=True)
