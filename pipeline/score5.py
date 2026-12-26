"""Scores the Shiraz women with any number of seeds. Settings are the ones fixed earlier; only the seeds change."""
import os,sys,pickle,itertools,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev,mich;from mich import FRg,cmpr,werr;from wtc2 import fetal_fast;from wtc import vit;from scipy.stats import wilcoxon
P=lambda f:pickle.load(open(C+'/'+f,'rb'));F=P('F.pkl').set_index('id');D0=P('consensus_dev.pkl');T=P('consensus_test.pkl');L=P('locked_results.pkl');RM=P('mic_simple.pkl');al=P('aligned_dev.pkl')['best']
ids=list(P('lib/dev.pkl')['X']);ti=list(L['CTt']);allid=sorted(ids)+ti;CT={i:np.array(F.ctg[i],float) for i in allid}
def load(n,sds):
    R={}
    for sd in sds:
        f=f'L/{n}_{sd}.pkl'
        if os.path.exists(C+'/'+f): ds=[P(f)]
        else: ds=[P(f'S5/{n}_{sd}_{j}.pkl') for j in range(5)]
        for d in ds:
            for q,y in d.items(): R.setdefault(q,[]).append(np.asarray(y,'f4'))
    assert all(len(v)==len(sds) for v in R.values()) and len({q[0] for q in R})==len(ids),n
    return {q:np.mean(v,0) for q,v in R.items()}
def beat(Y):
    Z=Y-Y.mean(0);Z=(Z/(Z.std()+1e-6)).astype(float);n=len(Z);s=np.arange(0,n-499,100);s=s if s[-1]==n-500 else np.append(s,n-500);S=np.asarray(fetal_fast(Z,None,s)[0]);p,_=vit(S,FRg,1.5,ev.prior(.1));return np.interp((np.arange(n//500)+.5)*500,s+250,FRg[p])
def cons(b,l,T_,w,s): m=min(len(b),len(l));b,l=b[:m],l[:m];return b+(l-b)*w/(1+np.exp((np.abs(b-l)-T_)/s))
GC=list(itertools.product((3,5,7,10,15,25),(.3,.5,.7,.9),(1.,3.)))
def nest(B,Lb):
    w=np.array(sorted({ev.wom(i) for i in ids}));np.random.default_rng(0).shuffle(w);FO=[set(int(q) for q in w[j::5]) for j in range(5)];K={i:[q for q in B if q[0]==i] for i in ids}
    seg=lambda e,i:np.mean([np.mean([abs(e[k][z]-CT[i][z]) for z in range(min(len(e[k]),len(CT[i]))) if np.isfinite(CT[i][z])]) for k in K[i]])
    res={g:{q:cons(B[q],Lb[q],*g) for q in B} for g in GC};M={g:np.array([seg(e,i) for i in ids]) for g,e in res.items()};out={};ch=[]
    for te in FO:
        tr=np.array([ev.wom(i) not in te for i in ids]);g=min(GC,key=lambda g:M[g][tr].mean());ch.append(g)
        for i in ids:
            if ev.wom(i) in te: out.update({q:res[g][q] for q in K[i]})
    return out,ch
def cnn(sds):
    a=P('seg_cnn.pkl');e={q:[v[s] for s in sds if s<3] for q,v in a.items()}
    for s in sds:
        if s>=3:
            for j in range(5):
                for q,y in P(f'S5/segcnn_{s}_{j}.pkl').items(): e[q].append(y)
    assert all(len(v)==len(sds) for v in e.values());return {q:ev.smo(np.mean(v,0),.25) for q,v in e.items()}
def holm(p):
    s=sorted(p,key=p.get);m=0;H={}
    for r,k in enumerate(s): m=max(m,min(1,p[k]*(len(s)-r)));H[k]=m
    return H
j_=lambda a,b,n:{**{q:v for q,v in a.items() if len(q)==n},**{q:v for q,v in b.items() if len(q)==n}}
def run(sds):
    net={q:beat(y) for q,y in load('listen',sds).items()};YT=load('twin10',sds);C1,ch=nest(net,YT);cn=cnn(sds);MCc=P('MCc.pkl');ts={q:ev.ts_cnn(m['ts'],cn[q]) for q,m in MCc.items()}
    mich.setup(allid,CT);PT=L['PT'];O5={'Consensus':j_(C1,T['cT'],2),'Label-free':j_(net,T['nT'],2)};R5={'Label-trained network':j_(YT,T['yT'],2),'Folding 140-350 Hz':j_(D0['simp'],T['R5']['simple 140-350'],2),'TS+CNN':j_(ts,PT['TS+CNN (all labels)'],2),'CNN-BiLSTM':j_(cn,PT['CNN-BiLSTM (all labels)'],2),**{k:j_(al[k][2],PT[k],2) for k in('Cyclic','Template subtraction','Autocorrelation','NMF','NMF+HMM')}}
    O12={'Consensus':j_(C1,T['cT'],3),'Label-free':j_(net,T['nT'],3)};R12={'Label-trained network':j_(YT,T['yT'],3),**{k:j_(RM[k][2],T['R12'][k],3) for k in('fixed 140-350','fixed 200-450','all bands','fixed 25-200')}}
    A=[];B=[]
    for o,e in O5.items():
        H=holm({k:wilcoxon(ev.women(e,CT,allid).mean(1),ev.women(r,CT,allid).mean(1)).pvalue for k,r in R5.items()})
        for k,r in {**O5,**R5}.items(): s=ev.summary(r,CT,allid);A.append([o,k,*s['mae'].round(2),round(s['mean'],2),round(s['within10'],1),round(s['within5'],1),*np.round(ev.compare(e,r,CT,allid),0),H.get(k,np.nan)])
    for o,e in O12.items():
        H=holm({k:wilcoxon(werr(e).mean((1,2)),werr(r).mean((1,2))).pvalue for k,r in R12.items()})
        for k,r in {**O12,**R12}.items(): W=werr(r);c=cmpr(e,r);B.append([o,k,*W.mean((0,2)).round(2),W.mean().round(2),c[0],*c[1],H.get(k,np.nan)])
    A=pd.DataFrame(A,columns=['ours','method','orig','+5','0','-5','-10','mean','within10','within5','ours lower %','low','high','Holm p']);B=pd.DataFrame(B,columns=['ours','method','original','low mic','mid mic','high mic','mean','ours lower %','low','high','Holm p'])
    return A,B,dict(O5=O5,R5=R5,O12=O12,R12=R12,choice=ch,follow={k:ev.summary(e,CT,allid)['follow'].round(2).tolist() for k,e in O5.items()})
