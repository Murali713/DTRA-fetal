"""Writes the scores of the final method into scores/ (errors per person and estimates per window). usage: merge18.py CACHE PROJECT"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import shutil,re;from score5 import *
PK=sys.argv[2];R1=C+'/R1/';S=PK+'/scores/';old=PK+'/scores_v1/'
if not os.path.exists(old): shutil.copytree(S,old)
R=lambda n:pickle.load(open(R1+n+'.pkl','rb'));LN={99:'orig',5:'+5',0:'0',-5:'-5',-10:'-10'};MN={'orig':'original','low':'low mic','mid':'mid mic','high':'high mic'};LV5=list(LN.values())
D=pd.read_csv(old+'person_errors.csv.gz',dtype={'condition':str,'person':str});new=[]
def put(test,method,q):   # q: person, segment, condition, donor, e -> mean over donors, segments
    a=q.groupby(['person','segment','condition','donor']).e.mean().groupby(['person','segment','condition']).mean().groupby(['person','condition']).mean().reset_index();a=a.rename(columns={'e':'mae'});a.insert(0,'method',method);a.insert(0,'test',test);new.append(a[['test','method','person','condition','mae']])
err=lambda y,r:float(np.nanmean(np.abs(np.pad(np.asarray(y,float)[:len(r)],(0,max(0,len(r)-len(y))),constant_values=np.nan)-r)))
P43=lambda i:re.split('[#_]',i)[0]
# Shiraz: levels, microphones, consensus with nested settings
Z=dict(R('s18_shiraz'));net={(i,*(q if isinstance(q,tuple) else (q,))):v[0]['rate'] for i,o in Z.items() for q,v in o.items()};lab={(i,*(q if isinstance(q,tuple) else (q,))):v[1] for i,o in Z.items() for q,v in o.items()}
co={q:cons(net[q],lab[q],10,.7,3.) for q in net}      # settings of the consensus: 10 bpm, 0.7, 3 bpm for every person
gc=lambda i:(10,.7,3.);fx=lambda v,n:np.pad(np.asarray(v,float)[:n],(0,max(0,n-len(v))),constant_values=np.nan)
W=pd.read_csv(old+'shiraz_windows.csv.gz',dtype={'level':str});W['level']=W.level.replace({'5':'+5'})
for m,E in (('Consensus (ours)',co),('Label-free network (ours)',net),('Label-trained network',lab)):
    r=[(f'S{ev.wom(q[0])}',q[0],LN[q[1]],'',err(v,CT[q[0]])) for q,v in E.items() if len(q)==2];put('shiraz_levels',m,pd.DataFrame(r,columns=['person','segment','condition','donor','e']))
    r=[(f'S{ev.wom(q[0])}',q[0],MN[q[2]],str(q[1]),err(v,CT[q[0]])) for q,v in E.items() if len(q)==3];put('shiraz_microphones',m,pd.DataFrame(r,columns=['person','segment','condition','donor','e']))
    look={(q[0],LN[q[1]]):v for q,v in E.items() if len(q)==2};W[m]=[round(float(look[(a,b)][c]),2) if c<len(look[(a,b)]) else np.nan for a,b,c in zip(W.recording,W.level,W.window)]
W.to_csv(S+'shiraz_windows.csv.gz',index=False)
rows=[]
for i,o in R('s18_shz'):
    for (d,s),(b,l,f) in o.items():
        for m,v in (('Consensus',cons(b['rate'],l,*gc(i))),('Ours',b['rate']),('Label-trained network',l),('Folding 140-350 Hz',f)): rows.append((m,f'S{ev.wom(i)}',i,LN[s],str(d or ''),err(v,CT[i])))
rows=pd.DataFrame(rows,columns=['m','person','segment','condition','donor','e'])
for m,g in rows.groupby('m',sort=False): put('shiraz_confirmation',m,g)
# larger test, 43 women
rows=[]
for i,r,o in R('s18_far'):
    for (d,s),(b,l) in o.items():
        for m,v in (('Ours',b['rate']),('Label-trained network',l),('Ours, fetal track',b['fr'])): rows.append((m,P43(i),i,LN[s],str(d or ''),err(v,r)))
rows=pd.DataFrame(rows,columns=['m','person','segment','condition','donor','e'])
for m,g in rows.groupby('m',sort=False): put('bangalore_naples_larger_test',m,g)
# first tests
F=dict(R('s18_first'));sel=P('bmix_sel.pkl');pt=P('D13/p_test.pkl');x0=D[(D.test=='naples_first_test')]
refs={**{i:np.asarray(v[1],float) for i,v in sel.items()},**{i:np.asarray(v[1] if isinstance(v,(tuple,list)) else v,float) for i,v in pt[0].items()}}
rows=[]
for i,o in F.items():
    for s,(b,l) in o.items():
        for m,v in (('Ours, adapted',b['rate']),('Label-trained network',l)): rows.append((m,i,LN[s],err(v,refs[i])))
rows=pd.DataFrame(rows,columns=['m','i','condition','e']);rows['donor']='';rows['segment']=rows.i
for h,t in (('b','bangalore_first_test'),('p','naples_first_test')):
    g=rows[rows.i.str[0]==h];g=g.assign(person=g.i.str.replace(r'_.*','',regex=True) if h=='b' else 'P'+g.i.str[1:3].astype(int).astype(str))
    for m,q in g.groupby('m',sort=False): put(t,m,q)
# final test: maternal sound of pregnant women, other recorder
O=P('R1/circor.pkl');win=[]
for i,r,o in R('s18_circ'):
    sh=i[0]=='f';r=np.asarray(r,float)
    for (d,s),(b,l,e) in o.items():
        c=cons(b['rate'],l,*gc(i)) if sh else np.full(len(b['rate']),np.nan);n=min(len(r),len(b['rate']));mr=np.resize(O[d][1],n)
        win.append(pd.DataFrame({'group':'shiraz' if sh else 'bangalore_naples','person':f'S{ev.wom(i)}' if sh else P43(i),'segment':i,'donor':d,'level':LN[s],'window':range(n),'reference':r[:n],'Ours':b['rate'][:n],'Consensus':fx(c,n),'Label-trained network':fx(l,n),**{k:fx(v,n) for k,v in e.items()},'fetal_track':b['fr'][:n],'evidence':(b['hm'] if b['switch'] else b['hy'])[:n],'maternal_track':b['m'][:n],'maternal_evidence':b['hm'][:n],'switch':bool(b['switch']),'maternal_reference':mr}))
Q=pd.concat(win);Q.round(3).to_csv(S+'unseen_recorder_windows.csv.gz',index=False)
for g_,q in Q.groupby('group'):
    for m in list(Q.columns[7:Q.columns.get_loc('fetal_track')]):
        if q[m].isna().all(): continue
        a=q[['person','segment','donor']].copy();a['condition']=q.level;a['e']=(q[m]-q.reference).abs();put('unseen_recorder_'+g_,m,a)
# exact heartbeats, third set
if os.path.exists(R1+'s18_exer.pkl'):
    X=pd.read_csv(old+'exact_heartbeat_windows.csv.gz',dtype={'level':str,'donor':str});X['level']=X.level.replace({'5':'+5'});X['donor']=X.donor.fillna('');look={}
    for k,q,r,o in R('s18_exer'):
        for (d,s),(b,na,l,ng) in o.items(): look[(f'{q[0]}_{q[1]}',d or '',LN[s])]=(b['rate'],b['fr'],na['rate'],l,ng['rate'])
    t3=X.test==3;v=[look[(a,b,c)] for a,b,c in zip(X.piece[t3],X.donor[t3],X.level[t3])];w_=X.window[t3].to_numpy()
    for m,k in (('Ours',0),('Ours, earlier answer step',1),('Ours, not adapted',2),('Label-trained network',3),('Ours, not adapted, no gate',4)): X.loc[t3,m]=[round(float(a[k][c]),2) if c<len(a[k]) else np.nan for a,c in zip(v,w_)]
    X.to_csv(S+'exact_heartbeat_windows.csv.gz',index=False)
ev_=[]      # evidence of every window of the proposed method, for the coverage curve
for i,r,o in R('s18_far'):
    for (d,s_),(b,l) in o.items(): n=min(len(r),len(b['rate']));ev_.append(pd.DataFrame(dict(test='larger',person=P43(i),reference=np.asarray(r,float)[:n],rate=b['rate'][:n],evidence=(b['hm'] if b['switch'] else b['hy'])[:n])))
for i,o in Z.items():
    for q_,(b,l) in o.items():
        if not isinstance(q_,tuple): n=min(len(CT[i]),len(b['rate']));ev_.append(pd.DataFrame(dict(test='shiraz',person=f'S{ev.wom(i)}',reference=np.asarray(CT[i],float)[:n],rate=b['rate'][:n],evidence=(b['hm'] if b['switch'] else b['hy'])[:n])))
if os.path.exists(R1+'s18_exer.pkl'):
    pe=dict(zip(X.piece,X.person))
    for k,q_,r,o in R('s18_exer'):
        for (d,s_),(b,na,l,ng) in o.items(): r=np.asarray(r,float);n=min(len(r),len(b['rate']));ev_.append(pd.DataFrame(dict(test='exercise',person=pe[f'{q_[0]}_{q_[1]}'],reference=np.where(r[:n]>=110,r[:n],np.nan),rate=b['rate'][:n],evidence=(b['hm'] if b['switch'] else b['hy'])[:n])))
pd.concat(ev_).round(3).to_csv(S+'evidence_windows.csv.gz',index=False)
N=pd.concat(new);N['mae']=N.mae.round(4);drop=['bangalore_naples_final_step','shiraz_final_step'];D=D[~D.test.isin(drop)&~((D.test=='naples_first_test')&D.method.isin(['Ours, before adapting','Ours consensus, adapted']))]
D=D[~D.set_index(['test','method']).index.isin(N.set_index(['test','method']).index)];D=pd.concat([D,N]);D.to_csv(S+'person_errors.csv.gz',index=False)
print(N.groupby(['test','method']).mae.mean().round(2).to_string())
