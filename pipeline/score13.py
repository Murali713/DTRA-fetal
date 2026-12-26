"""Scoring of the fourth hospital and of the four-hospital network. All settings fixed in frozen_protocol_site13.json."""
from score5 import *
import torch,listen as ls,cnn as K_
def nets(d,sds):
    R={}
    for s in sds:
        for k in range(5):
            for q,y in P(f'{d}/net_{s}_{k}.pkl').items(): R.setdefault(q,[]).append(y.astype('f4'))
    return {q:np.mean(v,0) for q,v in R.items()}
def st5(n): s=np.arange(0,n-499,250);return s if s[-1]==n-500 else np.append(s,n-500)
pad=lambda v:np.pad(np.asarray(v,float)[:9],(0,9-min(9,len(v))),constant_values=np.nan)
def own_band(S,s,m):   # band chosen for each recording by its own evidence
    b=[];
    for j in range(S.shape[2]): q,_=vit(S[:,:,j]*2,FRg,3,ev.prior(.3));b.append((S[np.arange(len(q)),q,j].mean(),j,q))
    return np.interp((np.arange(m)+.5)*500,s+250,FRg[max(b)[2]])
def rivals(sel,XX,QF,CU,told):
    tw=[];cn=[]
    for k in range(5):
        b=ls.Listen(att=False,rate=True);b.load_state_dict(torch.load(f'{C}/Lf/twin_{k}.pt'));b.eval();tw.append(b);d=K_.Net();d.load_state_dict(torch.load(f'{C}/final/segcnn_{k}.pt'));d.eval();cn.append(d)
    B={}
    for q,f in QF.items():
        m=len(f)//500;s=st5(len(f));S=np.asarray(fetal_fast(f.astype(float),None,s,perband=True)[0]);fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),s,m,*RM[k][1]);l=np.mean([ls.runL(b,f) for b in tw],0);c=ev.smo(np.mean([K_.predict((d,139.),XX[q]) for d in cn],0),.25)
        r={'Label-trained network':l,'CNN-BiLSTM':c,'TS+CNN':ev.ts_cnn(CU[q]['ts'],c),'Folding 25-200 Hz':fx(slice(0,5),'fixed 25-200'),'Folding 140-350 Hz':fx(slice(4,8),'fixed 140-350'),'Folding all bands':fx(slice(0,10),'all bands'),'Folding, band chosen per recording':own_band(S,s,m),'Folding, told the band':np.interp((np.arange(m)+.5)*500,s+250,FRg[vit(S[:,:,told].sum(-1)*2,FRg,3,ev.prior(.3))[0]]),'Always 139':np.full(9,139.),**{k:ev.classic(k,CU[q]) for k in ev.CLASSIC}}
        for k,v in r.items(): B.setdefault(k,{})[q]=pad(v)
    return B
def table(sel,O,R):
    ii=list(sel);W={k:np.array([[np.nanmean(np.abs(pad(e[(i,s)])-sel[i][1])) for s in ev.SN] for i in ii]) for k,e in {**O,**R}.items()};ix=np.random.default_rng(0).integers(len(ii),size=(5000,len(ii)));r=[]
    for o in O:
        a=W[o].mean(1);H=holm({k:wilcoxon(a,W[k].mean(1)).pvalue for k in R})
        for k,w in W.items(): b=w.mean(1);r.append([o,k,*w.mean(0).round(2),b.mean().round(2),np.median(b).round(2),round(100*(1-a.mean()/b.mean())),*np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975]).round(0),round(H.get(k,np.nan),4)])
    return pd.DataFrame(r,columns=['ours','method','orig','+5','0','-5','-10','mean','median woman','lower %','low','high','Holm p']),W
