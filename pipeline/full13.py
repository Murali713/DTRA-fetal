"""Four-hospital network on every site: Shiraz (79 women), Bangalore, Mendeley with the silence test. Rules as frozen for design 12; the 95% silence level is taken again from scrambled sound of this network."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import design13 as d13,score12 as s,score13 as sc;from score5 import *;import torch,listen as ls
O=C+'/D13/';FO=d13.folds13();W13=d13.W
def beat2(Y):
    Z=Y-Y.mean(0);Z=(Z/(Z.std()+1e-6)).astype(float);n=len(Z);st=np.arange(0,n-499,100);st=st if st[-1]==n-500 else np.append(st,n-500);S=np.asarray(fetal_fast(Z,None,st)[0]);p,_=vit(S,FRg,1.5,ev.prior(.1));return S[np.arange(len(p)),p].mean()
N=sc.nets('D13',range(5));L9={}
for k in range(5):
    for q,y in P(f'D13/net_{k}_9.pkl').items(): L9.setdefault(q,[]).append(y.astype('f4'))
L9={q:np.mean(v,0) for q,v in L9.items()};YT=load('twin10',range(5));net={q:beat(y) for q,y in N.items() if q[0][0]=='f'};nT={q:beat(y) for q,y in L9.items()};C1,ch=nest(net,YT);cT={q:cons(nT[q],T['yT'][q],10,.7,3.) for q in nT if q in T['yT']}
A,B,X=P('S5/score_shiraz.pkl');mich.setup(allid,CT);O5={'Consensus':j_(C1,cT,2),'Label-free':j_(net,nT,2)};O12={'Consensus':j_(C1,cT,3),'Label-free':j_(net,nT,3)};r=[]
for o,e in O5.items():
    H=holm({k:wilcoxon(ev.women(e,CT,allid).mean(1),ev.women(v,CT,allid).mean(1)).pvalue for k,v in X['R5'].items()});m=ev.summary(e,CT,allid);print(o,'five levels',m['mae'].round(2),round(m['mean'],2),'<=10',round(m['within10'],1),'locked',round(ev.summary(e,CT,ti)['mean'],2),flush=True)
    for k,v in {**O5,**{'main version '+k:v for k,v in X['O5'].items()},**X['R5']}.items(): q=ev.summary(v,CT,allid);r.append(['5lev',o,k,*q['mae'].round(2),round(q['mean'],2),*np.round(ev.compare(e,v,CT,allid),0),H.get(k,np.nan)])
for o,e in O12.items():
    H=holm({k:wilcoxon(werr(e).mean((1,2)),werr(v).mean((1,2))).pvalue for k,v in X['R12'].items()})
    for k,v in {**O12,**X['R12']}.items(): c=cmpr(e,v);w=werr(v);r.append(['mics',o,k,*w.mean((0,2)).round(2),np.nan,w.mean().round(2),c[0],*c[1],H.get(k,np.nan)])
SH=pd.DataFrame(r,columns=['test','ours','against','orig','+5','0','-5','-10','mean','lower %','lo','hi','Holm']);print(SH.to_string(),flush=True)
bn={q:beat(y) for q,y in N.items() if q[0][0]=='b'};WB=s.bangerr(bn);print('Bangalore',WB.mean(0).round(2),WB.mean().round(2),'per seed',[s.bangerr({q:beat(y) for q,y in sc.nets('D13',(k,)).items() if q[0][0]=='b'}).mean().round(2) for k in range(5)],flush=True)
src={('n'+i):x for (i,_),x in P('mend_f10.pkl').items()};src.update({i:x for (i,q),x in P('dev_f10.pkl').items() if q==99});src.update({i:x for (i,q),x in P('bmix2_f10.pkl').items() if q==99});src.update({i:x for (i,q),x in P('D13/p_test.pkl')[2].items() if q==99});nul={}
def scr(x): g=np.random.default_rng(1);n=len(x)//12;return np.concatenate([x[k*12:k*12+12] for k in g.permutation(n)])
for j in range(5):
    ns=[]
    for k in range(5): n=ls.Listen(att=False);n.load_state_dict(torch.load(f'{O}net_{k}_{j}.pt'));n.eval();ns.append(n)
    for i,x in src.items():
        if W13(i) in FO[j]: nul[i]=beat2(np.mean([ls.runL(n,scr(x)).astype('f4') for n in ns],0))
TH=float(np.quantile(list(nul.values()),.95));E,ref,_,_,_=P('S12/mend_score.pkl');D={q:s.dec(y) for q,y in N.items() if q[0][0]=='n'};mu=s.sitemean(D,'n');i20=list(_ if isinstance(_,dict) else E['Always 139']);ev2={i:beat2(N[('n'+i,99)]) for i in i20}
est={i:float(np.median(D[('n'+i,99)][0])) for i in i20};fin={i:est[i] if ev2[i]>TH else mu['n'+i[:5]] for i in i20};MM=lambda e:np.mean([np.mean([abs(e[i]-ref[i]) for i in i20 if i[:5]==w]) for w in sorted({i[:5] for i in i20})])
print('Mendeley threshold',round(TH,3),'heard',sum(v>TH for v in ev2.values()),'four-hospital with silence test',round(MM(fin),2),'alone',round(MM(est),2),{k:round(MM(e),2) for k,e in E.items()})
ph={q:beat2(y)>TH for q,y in N.items() if q[0][0]=='p'};print('fourth hospital recordings heard',sum(ph.values()),'of',len(ph))
pickle.dump(dict(O5=O5,O12=O12,SH=SH,WB=WB,TH=TH,mend=(est,fin,ev2),ch=ch),open(O+'full13.pkl','wb'));print('scored',flush=True)
