"""Recalculates every result table of the paper from the score files in scores/. Needs only numpy, pandas and scipy; no training, no download. Usage: python tables.py [output folder]"""
import sys,os,numpy as np,pandas as pd
from scipy.stats import wilcoxon,friedmanchisquare,rankdata
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));OUT=sys.argv[1] if len(sys.argv)>1 else os.path.join(H,'results','tables');os.makedirs(OUT,exist_ok=True)
LV=['orig','+5','0','-5','-10'];LP=LV
def holm(p):
    k=sorted(p,key=p.get);a=0;H_={}
    for i,x in enumerate(k): a=max(a,min(1,p[x]*(len(k)-i)));H_[x]=a
    return H_
def table(A,ref,skip=(),cols=LV):
    """A: method -> people x conditions. Paired Wilcoxon over people with Holm correction; bootstrap over people (5000 draws, seed 0)."""
    a=A[ref].mean(1);n=len(a);ix=np.random.default_rng(0).integers(n,size=(5000,n));H_=holm({m:wilcoxon(a,A[m].mean(1)).pvalue for m in A if m!=ref and m not in skip});r=[]
    for m,b in A.items():
        q=np.quantile(100*(1-a[ix].mean(1)/b.mean(1)[ix].mean(1)),[.025,.975]) if m!=ref else (np.nan,np.nan);r.append([m,*b.mean(0).round(2),round(b.mean(),2),round(np.std(b.mean(1),ddof=1),2),int((a<b.mean(1)).sum()) if m!=ref else np.nan,round(100*(1-a.mean()/b.mean()),0) if m!=ref else np.nan,*np.round(q,0),H_.get(m,np.nan)])
    return pd.DataFrame(r,columns=['method',*cols,'mean','sd over people','reference better in','reduction %','low','high','Holm p']).sort_values('mean')
D=pd.read_csv(H+'/scores/person_errors.csv.gz',dtype={'condition':str})
def get(test,cols=LV):
    d=D[D.test==test];o={}
    for m,g in d.groupby('method',sort=False): o[m]=g.pivot(index='person',columns='condition',values='mae')[cols].to_numpy()
    return o
def exact(n,lo=0,hi=999):
    W=pd.read_csv(H+'/scores/exact_heartbeat_windows.csv.gz',keep_default_na=True,dtype={'level':str});W=W[(W.test==n)&(W.true_rate>=lo)&(W.true_rate<hi)];o={};W=W.assign(donor=W.donor.fillna(''),level=W.level.replace({'5':'+5'}),**{'Always 139':139.})
    for m in W.columns[7:]:
        if W[m].isna().all(): continue
        e=(W[m].fillna(139.)-W.true_rate).abs();g=e.groupby([W.person,W.piece,W.level,W.donor]).mean().groupby(['person','piece','level']).mean().groupby(['person','level']).mean().unstack('level');o[m]=g[LV].to_numpy()
    return o
def independent():
    """Reference from three methods without folding (Bangalore and Naples): mean over persons under added maternal sound and on the original sound, test against DTRA."""
    W=pd.read_csv(H+'/scores/independent_reference_windows.csv.gz',dtype={'level':str,'donor':str});W=W[W.independent_reference.notna()];W=W.assign(donor=W.donor.fillna(''));M=list(W.columns[7:]);r=[]
    for n,g in (('maternal sound',W[W.level!='orig']),('original',W[W.level=='orig'])):
        e=g[M].fillna(139.).sub(g.independent_reference,axis=0).abs().groupby([g.person,g.segment,g.level,g.donor]).mean().groupby(['person','segment','level']).mean().groupby(['person','level']).mean().groupby('person').mean()
        for m in M: r.append([n,m,len(e),round(e[m].mean(),2),int((e.Ours<e[m]).sum()) if m!='Ours' else np.nan,wilcoxon(e.Ours,e[m]).pvalue if m!='Ours' else np.nan])
    return pd.DataFrame(r,columns=['sound','method','persons','mean','reference better in','p'])
def mendeley():
    """One Doppler value per recording, 20 recordings of eight women: mean over women, test against DTRA."""
    W=pd.read_csv(H+'/scores/mendeley_recordings.csv');M=list(W.columns[3:]);e=W[M].sub(W.doppler,axis=0).abs().groupby(W.person).mean()
    return pd.DataFrame([[m,len(e),round(e[m].mean(),2),wilcoxon(e.Ours,e[m]).pvalue if m!='Ours' else np.nan] for m in M],columns=['method','persons','mean','p'])
def networks():
    """Adaptation methods, ablations and number of persons, one seed for every variant: mean over persons and the test against the full method with the same seed."""
    N=pd.read_csv(H+'/scores/network_comparison.csv');r=[]
    for (t,m),g in N.groupby(['test','method'],sort=False):
        a=N[(N.test==t)&(N.method=='DTRA, one seed')].set_index('person').mae;b=g.set_index('person').mae.reindex(a.index);r.append([t,m,len(a),round(b.mean(),2),round(100*(b.mean()/a.mean()-1),0),int((a<b).sum()),wilcoxon(a,b).pvalue if (a-b).abs().sum()>0 else np.nan])
    return pd.DataFrame(r,columns=['test','method','persons','mean','change %','full method better in','p'])
def nemenyi(A):
    M=np.stack([a.mean(1) for a in A.values()],1);R=np.apply_along_axis(rankdata,1,M);k,n=M.shape[1],M.shape[0]
    from scipy.stats import studentized_range
    return pd.DataFrame(dict(method=list(A),rank=R.mean(0))).sort_values('rank'),studentized_range.ppf(.95,k,np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*n)),friedmanchisquare(*M.T).pvalue
def main():
    U4=LV[1:];sk=('Ours, earlier answer step','Ours, not adapted','Ours, not adapted, no gate')
    T={'shiraz_consensus':table(get('shiraz_levels'),'Consensus (ours)',('Label-free network (ours)',)),'shiraz_label_free':table(get('shiraz_levels'),'Label-free network (ours)',('Consensus (ours)',)),
     'shiraz_microphones':table(get('shiraz_microphones',['original','low mic','mid mic','high mic']),'Consensus (ours)',('Label-free network (ours)',),['original','low mic','mid mic','high mic']),
     'naples_first_test':table(get('naples_first_test'),'Ours, adapted'),'larger_test_43':table(get('bangalore_naples_larger_test'),'Ours',('Ours, fetal track',)),
     'unseen_recorder_43':table(get('unseen_recorder_bangalore_naples',U4),'Ours',cols=U4),'unseen_recorder_shiraz':table(get('unseen_recorder_shiraz',U4),'Ours',('Consensus',),U4),'unseen_recorder_shiraz_consensus':table(get('unseen_recorder_shiraz',U4),'Consensus',('Ours',),U4),
     'shiraz_confirmation':table(get('shiraz_confirmation'),'Consensus',('Ours',))}
    for n in (1,2,3): T[f'exact_test{n}_all']=table(exact(n),'Ours',sk)
    T['exact_test3_110_up']=table(exact(3,110),'Ours',sk);T['exact_test3_below_110']=table(exact(3,0,110),'Ours',sk)
    T['published']=pd.DataFrame({h:{m:v.mean().round(2) for m,v in get('published_'+h).items()} for h in('shiraz','bangalore','naples')}).rename_axis('method').reset_index()
    if os.path.exists(H+'/scores/network_comparison.csv'): T['adaptation_and_ablation']=networks()
    T['independent_reference']=independent();T['mendeley']=mendeley()
    for k,t in T.items(): t.to_csv(f'{OUT}/{k}.csv',index=False);print('\n==',k);print(t.to_string(index=False))
    for k,A in(('shiraz_levels',get('shiraz_levels')),('bangalore_naples_larger_test',{m:v for m,v in get('bangalore_naples_larger_test').items() if m!='Ours, fetal track'}),('exact_test3_110_up',{m:v for m,v in exact(3,110).items() if m not in sk})):
        r,cd,p=nemenyi(A);r.to_csv(f'{OUT}/ranks_{k}.csv',index=False);print('\n== ranks',k,'critical difference',round(cd,2),'Friedman p',p);print(r.round(2).to_string(index=False))
if __name__=='__main__': main()
