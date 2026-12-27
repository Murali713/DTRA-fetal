"""Collects the scores of the adaptation methods, the ablations and the number of persons in one table. usage: net18.py CACHE PROJECT"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import re;from score5 import *
PK=sys.argv[2];LN={99:'orig',5:'+5',0:'0',-5:'-5',-10:'-10'};RR=P('R1/pred.pkl')
err=lambda y,r:float(np.nanmean(np.abs(np.pad(np.asarray(y,float)[:len(r)],(0,max(0,len(r)-len(y))),constant_values=np.nan)-r)))
def rows(f):
    o=[]
    for k,i,r in P(f'R1/{f}.pkl'):
        for (n,ns,g),z in r.items():
            for c,y in z.items():
                if k in('confirm','review'): o.append((k,n,g,re.split('[#_]',i)[0],i,LN[c[1]],str(c[0] or ''),err(y,RR[k][i][0])))
                else: o.append((k,n,g,f'S{ev.wom(i)}',i,LN[c] if k=='lev' else c[1],'' if k=='lev' else str(c[0]),err(y,CT[i])))
    return pd.DataFrame(o,columns=['t','m','g','person','i','c','d','e'])
A=rows('uda1');
if os.path.exists(C+'/R1/uda2.pkl'): A=pd.concat([A,rows('uda2')])
B=rows('abl1');K=[(A,'adapt')];E=[]
def add(q,test):   # mean over donors, stretches, conditions, person
    a=q.groupby(['m','person','i','c']).e.mean().groupby(['m','person','c']).mean().groupby(['m','person']).mean().reset_index(name='mae');a.insert(0,'test',test);E.append(a.rename(columns={'m':'method'}))
T={'confirm':'same','review':'unseen','lev':'shiraz_levels','mic':'microphones'}
for k in ('confirm','review'):
    q=A[(A.t==k)&(A.c!='orig')].copy();q['m']=np.where(q.m=='D18','DTRA, one seed',q.m+np.where(q.g,', gate',', no gate'));add(q,'adaptation_'+T[k])
key=['t','i','c','d'];B['m']=np.where(B.m=='D18','no gate in use',B.m);D0=A[(A.m=='D18')].merge(B[B.m=='no maternal mixing'][key],on=key);D0['m']='DTRA, one seed'
for k in T: add(pd.concat([D0,B])[lambda q:q.t==k],'ablation_'+T[k])
if os.path.exists(C+'/R1/few1.pkl'):
    F=rows('few1');D1=A[A.m=='D18'].merge(F[F.m=='few_0'][key],on=key);D1['m']='DTRA, one seed';F['m']='persons_'+F.m.str[4:];D2=D1.assign(m='persons_99')
    for k in ('confirm','review'): add(pd.concat([D1,D2,F])[lambda q:q.t==k],'persons_'+T[k])
N=pd.concat(E);N['mae']=N.mae.round(4);N.to_csv(PK+'/scores/network_comparison.csv',index=False);print(N.groupby(['test','method'],sort=False).mae.agg(['mean','size']).round(2).to_string())
