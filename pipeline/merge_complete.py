"""Adds the scores of complete.py and shiraz_fill.py to the score files. Checks: folding in the told band must give the values already stored."""
import os,sys,pickle,numpy as np,pandas as pd
C=sys.argv[1];K=sys.argv[2];LN={99:'orig',5:'+5',0:'0',-5:'-5',-10:'-10'};D=pd.read_csv(K+'/scores/person_errors.csv.gz',dtype={'condition':str,'person':str})
F=pickle.load(open(C+'/CF/complete_far.pkl','rb'));rows=[(i.split('#')[0].split('_')[0],i,LN[s],m,v) for i,r in F for (d,s),o in r.items() for m,v in o.items()]
A=pd.DataFrame(rows,columns=['person','piece','condition','method','mae']);A=A.groupby(['method','person','piece','condition']).mae.mean().groupby(['method','person','condition']).mean().reset_index()
o=D[(D.test=='bangalore_naples_larger_test')&(D.method=='Folding, told the band')].set_index(['person','condition']).mae;c=A[A.method=='check'].set_index(['person','condition']).mae;j=pd.concat([o,c],axis=1).dropna();print('pieces',len(F),'persons',A.person.nunique(),'check against stored',len(j),abs(j.iloc[:,0]-j.iloc[:,1]).max())
A=A[A.method!='check'];A.insert(0,'test','bangalore_naples_larger_test')
S=pickle.load(open(C+'/CF/shiraz_fill.pkl','rb'));w=S.pop('women');sp=sorted(D[D.test=='shiraz_levels'].person.unique());ids=[next(p for p in sp if int(p[1:])==int(x)) for x in w];B=pd.DataFrame([('shiraz_levels',m,ids[a],LN[s],v[a,b]) for m,v in S.items() if m!='Folding 140-350 Hz' for a in range(len(w)) for b,s in enumerate([99,5,0,-5,-10])],columns=['test','method','person','condition','mae'])
key=['test','method','person','condition'];new=pd.concat([A[key+['mae']],B]);D=D[~D.set_index(['test','method']).index.isin(new.set_index(['test','method']).index)];pd.concat([D,new]).to_csv(K+'/scores/person_errors.csv.gz',index=False,float_format='%.4f')
# third exact-heartbeat test: TS+CNN windows
E=pickle.load(open(C+'/CF/complete_exa.pkl','rb'));W=pd.read_csv(K+'/scores/exact_heartbeat_windows.csv.gz',dtype={'level':str});g=W[W.test==3];lk={}
for q,r,o in E:
    nm=q if isinstance(q,str) else f'{q[0]}_{q[1]}'
    for (d,s),v in o.items(): lk[(nm,str(d) if d is not None else 'nan',{99:'orig',5:'5',0:'0',-5:'-5',-10:'-10'}[s])]=v
print(list(lk)[:2],g[['piece','donor','level']].iloc[[0,20]].to_string());hit=0;v=[];chk=[]
for t in W.itertuples():
    if t.test!=3: v.append(np.nan);continue
    z=lk.get((t.piece,str(t.donor),str(t.level)));hit+=z is not None;v.append(np.nan if z is None else z['TS+CNN'][int(t.window)])
    if z is not None: chk.append(abs(z['CNN-BiLSTM'][int(t.window)]-W.at[t.Index,'CNN-BiLSTM']))
print('windows matched',hit,len(g),'CNN check',np.nanmax(chk) if chk else None);W['TS+CNN']=v;W.to_csv(K+'/scores/exact_heartbeat_windows.csv.gz',index=False)
