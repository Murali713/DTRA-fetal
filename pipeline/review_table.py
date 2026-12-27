"""Puts the per-window output of review_pred.py into one table and adds the independent reference."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickle,re,numpy as np,pandas as pd
C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));R=pickle.load(open(C+'/R1/pred.pkl','rb'));import review_pred as rp
DO=rp.donors();IND=['Autocorrelation','Cyclic with validation (2023)','Filter selection (2024)'];rows=[]
def indep(e):   # at least two of three methods that do not fold agree within 5 bpm on the clean sound
    V=np.array([e[k] for k in IND]);o=np.full(9,np.nan)
    for w in range(9):
        v=np.sort(V[:,w]);p=[(v[1]-v[0],v[:2]),(v[2]-v[1],v[1:])];d,q=min(p,key=lambda z:z[0])
        if d<=5: o[w]=v.mean() if v[2]-v[0]<=5 else q.mean()
    return o
for st in ('confirm','review'):
    for i,(r,o) in R[st].items():
        clean=R['confirm'][i][1][(None,99)][0];r2=indep(clean);w=re.split('[#_]',i)[0]
        for (d,s),(e,t) in o.items():
            q=pd.DataFrame({'test':st,'person':w,'segment':i,'donor':'' if d is None else str(d),'level':{99:'orig',5:'+5'}.get(s,str(s)),'window':range(9),'reference':r,'independent_reference':r2,**e,'evidence':np.where(t['switch'],t['hm'],t['hy']),'fetal_track_evidence':t['hf'],'maternal_rate':t['m'],'maternal_evidence':t['hm'],'switch':t['switch'],'donor_rate':DO[d][1] if st=='review' else np.nan});rows.append(q)
D=pd.concat(rows);D.round(3).to_csv(C+'/R1/review_windows.csv.gz',index=False);print(D.shape)
