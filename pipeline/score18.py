"""Scores the final method (design 18: band gate, random maternal filter; frozen_protocol_final18.json) in every test. One file per job in R1/s18_<part>/, so that a stopped run can go on. usage: score18.py part [part ...]"""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import time,re,multiprocessing as mp,review_nets as rn,review_pred as rp,gate as gt,own16,site13 as s13,design13 as d13,bank,complete as cp,torch,listen as ls,hac48,cyc23,confirm as c1,fhrlib as FH,comp as CP,score13 as sc
from score5 import *;from fhrlib import mix,seed
torch.set_num_threads(1);R1=C+'/R1/';F2=rn.foldsR();NET={};S5=range(5);LV=(5,0,-5,-10)
def net(n,s,j,rate=False):
    k=(n,s,j)
    if k not in NET: a=ls.Listen(att=False,rate=rate);a.load_state_dict(torch.load(f"{R1}nets/{n.replace(' ','_')}__{s}_{j}.pt"));a.eval();NET[k]=a
    return NET[k]
def fold(i):
    if i[0] in 'bp': return rn.foldR(i)
    return next((j for j in range(5) if rn.W(i) in F2[j]),9)
def cut(f,keep): f=np.asarray(f,'f4').copy();f[:,np.setdiff1d(np.arange(10),keep)]=0;return f
def ours(f,keep,j,name='D18',sds=S5): return rp.track(own16.six([net(name,s,j) for s in sds],cut(f,keep)))
def sup(f,keep,j,sds=S5): return np.mean([ls.runL(net('supervised',s,j,True),cut(f,keep)) for s in sds],0)
slim=lambda t:{k:(np.asarray(v,'f4') if k!='switch' else v) for k,v in t.items()}
def classic(y,f):   # every compared method that needs no new training
    m=len(f)//500;st,S=c1.perb(f);cu={**FH.curves(y),**CP.comps(y)};fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),st,m,*RM[k][1])
    e={**cp.labelled(y,f),'Folding, band chosen per recording':sc.own_band(S,st,m),'Folding, told the band':np.interp((np.arange(m)+.5)*500,st+250,FRg[vit(S[:,:,:3].sum(-1)*2,FRg,3,ev.prior(.3))[0]]),'Folding 25-200 Hz':fx(slice(0,5),'fixed 25-200'),'Folding all bands':fx(slice(0,10),'all bands'),'Folding 140-350 Hz':fx(slice(4,8),'fixed 140-350'),'Filter selection (2024)':hac48.rate10(y)[0],'Cyclic with validation (2023)':cyc23.rate10(y,1000,(20,200),4)[0],**{k:ev.classic(k,cu) for k in ev.CLASSIC}};e.pop('Label-trained network')
    return {k:np.asarray(v,'f4') for k,v in e.items()}
MK={k:v[1] for k,v in pickle.load(open(R1+'mic_keep.pkl','rb')).items()}
def shiraz(a):   # stored inputs of the 79 women: levels and simulated microphones
    i,F=a;j=fold(i);return i,{q:(slim(ours(f,MK[q[1]] if isinstance(q,tuple) else gt.KEEP['S'],j)),np.asarray(sup(f,MK[q[1]] if isinstance(q,tuple) else gt.KEEP['S'],j),'f4')) for q,f in F.items()}
def far(a):      # larger test, five donors
    i,x,r,ds=a;j=fold(i);k=gt.KEEP[gt.site(i)];o={}
    for d,M,s in [(None,None,99)]+[(d,M,s) for d,M in ds for s in LV]:
        y=x if d is None else mix(x,M,s,seed(f'{i}|{d}|confirm',s)).astype('f4');f=bank.f10(y);o[(d,s)]=(slim(ours(f,k,j)),np.asarray(sup(f,k,9),'f4'))
    return i,r,o
def first(a):    # first tests, one stretch per woman
    i,F=a;j=fold(i);k=gt.KEEP[gt.site(i)];return i,{q:(slim(ours(f,k,j)),np.asarray(sup(f,k,9),'f4')) for q,f in F.items()}
def shz(a):      # Shiraz with maternal sound of five other women
    i,x,c,ds,j,gc=a;o={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{i}|{d}|confirm',s)).astype('f4');f=bank.f10(y);m=len(f)//500;st,S=c1.perb(f);o[(d,s)]=(slim(ours(f,gt.KEEP['S'],j)),np.asarray(sup(f,gt.KEEP['S'],j),'f4'),np.asarray(mich.dec(S[:,:,4:8].sum(-1),st,m,*RM['fixed 140-350'][1]),'f4'))
    return i,o
def circ(a):     # final test: maternal sound of pregnant women, other recorder
    i,x,r,ds=a;sh=i[0]=='f';j=fold(i);k=gt.KEEP[gt.site(i)];o={}
    for d,N in ds:
        for s in LV:
            y=mix(x,N,s,seed(f'{i}|{d}|circor',s)).astype('f4');f=bank.f10(y);o[(d,s)]=(slim(ours(f,k,j)),np.asarray(sup(f,k,j if sh else 9),'f4'),classic(y,f))
    return i,r,o
def exer(a):     # exact heartbeats, third set of segments
    import score17 as s7
    q,x,r,ds,j=a;k=gt.KEEP['E'];o={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{q}|{d}|ecg3',s)).astype('f4');f=bank.f10(y);Y6=own16.six([net('E18',z,j) for z in S5],cut(f,k));o[(d,s)]=(slim(rp.track(Y6)),slim(ours(f,k,9)),np.asarray(sup(f,k,9),'f4'),slim(ours(f,range(10),9)))
    return f'{q[0]}-{q[1]}',q,r,o
def exdev(a):    # development segments as recorded: which track holds the true rhythm
    q,x,r,ds,j=a[:5];f=bank.f10(x);return f'{q[0]}-{q[1]}',q,r,slim(rp.track(own16.six([net('E18',z,j) for z in S5],cut(f,gt.KEEP['E']))))
def group(D,n=1):
    o={}
    for q,f in D.items(): o.setdefault(q[0],{})[q[1] if len(q)==2 else q[1:]]=f
    return o
def circjobs():
    O=P('R1/circor.pkl');ws=sorted(O);J=[];J1,J2=P('R1/farjobs.pkl')
    for i,x,r,ds in J1+J2: g=np.random.default_rng(seed(i,'circor')).choice(len(ws),2,replace=False);J.append((i,x,r,[(ws[z],s13.lim(O[ws[z]][0],ws[z]) if i[0]=='p' else O[ws[z]][0]) for z in g]))
    dv=P('lib/dev.pkl');te=P('lib/test.pkl')
    for i in allid:
        x=(dv if i in dv['X'] else te)['X'][i];g=np.random.default_rng(seed(i,'circor')).choice(len(ws),2,replace=False);J.append((i,x,CT[i],[(ws[z],np.tile(O[ws[z]][0],1+len(x)//90000)) for z in g]))
    return J
def exjobs():
    import inspect,score17 as s7;src=inspect.getsource(s7.main);src=src[:src.index("    print('pieces'")]+"    return J\n";ns=dict(vars(s7));exec(src,ns);return ns['main']()
def jobs(p):
    if p=='shiraz': A=group(P('dev_f10.pkl'));[A.setdefault(i,{}).update(v) for D in (P('test_f10.pkl'),P('mic_dev.pkl'),P('mic_test.pkl')) for i,v in group(D).items()];return shiraz,list(A.items())
    if p=='far': J1,J2=P('R1/farjobs.pkl');return far,J1+J2
    if p=='first': A=group(P('bmix2_f10.pkl'));A.update(group(P('D13/p_test.pkl')[2]));return first,list(A.items())
    if p=='shz': import review_final as rf;return shz,rf.shzjobs()
    if p=='circ': return circ,circjobs()
    if p=='exer': return exer,[(j[0],*j[1:]) for j in exjobs()]
    if p=='exdev': import m4cache as m4;return exdev,m4.ejobs('ecg',3,set(),lambda q:np.unique(np.linspace(0,len(q)-1,8).astype(int)))
def do(a):
    k=_D[1]+re.sub(r'[^A-Za-z0-9]','-',str(a[0]))+'.pkl'
    if not os.path.exists(k): o=_D[0](a);pickle.dump(o,open(k+'.tmp','wb'));os.replace(k+'.tmp',k)
    return 1
def merged(p): d=R1+'s18_'+p+'/';return [pickle.load(open(d+f,'rb')) for f in sorted(os.listdir(d)) if f.endswith('.pkl')]
if __name__=='__main__':
    for p in sys.argv[1:]:
        fn,J=jobs(p);_D=(fn,R1+'s18_'+p+'/');os.makedirs(_D[1],exist_ok=True);t=time.time();print(p,len(J),flush=True)
        with mp.get_context('fork').Pool(2) as q:
            for z,_ in enumerate(q.imap_unordered(do,J)):
                if z%25==24: print(p,z+1,round(time.time()-t),flush=True)
        pickle.dump(merged(p),open(R1+f's18_{p}.pkl','wb'));print('saved',p,round(time.time()-t),flush=True)
