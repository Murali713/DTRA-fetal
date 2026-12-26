"""Five-seed scoring for Bangalore, Mendeley and the part-removal tests."""
from score5 import *
def bang(five=True):
    sel=P('bmix_sel.pkl');O=P('Lf/bmix2_out.pkl');O2=P('Lf/bmix2_seeds.pkl');CU=P('bmix2_cur.pkl');QF=P('bmix2_f10.pkl');pad=lambda v:np.pad(np.asarray(v,float)[:9],(0,9-min(9,len(v))),constant_values=np.nan)
    G={}
    for n in('shz','bfold','bcnn','blab'):
        for s in range(5):
            for j in range(5):
                f=f'{C}/S5/{n}_{s}_{j}.pkl'
                if os.path.exists(f):
                    for q,y in pickle.load(open(f,'rb')).items(): G[(n,s)+q]=np.asarray(y,'f4')
    B={};SEED={}
    for q in QF:
        m=len(QF[q])//500;s=np.arange(0,len(QF[q])-499,250);s=s if s[-1]==len(QF[q])-500 else np.append(s,len(QF[q])-500);S=np.asarray(fetal_fast(QF[q].astype(float),None,s,perband=True)[0]);fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),s,m,*RM[k][1])
        ad=[O[('B',0)+q],O2[(1,)+q],O2[(2,)+q],G[('bfold',3)+q],G[('bfold',4)+q]];no=[O[('A',k)+q] for k in range(3)]+[G[('shz',k)+q] for k in(3,4)];lb=[O[('Bt',0)+q]]+[G[('blab',k)+q] for k in(1,2,3,4)];ad=[a.astype('f4') for a in ad];no=[a.astype('f4') for a in no]
        cb=ev.smo((3*O[('Bc',0)+q]+G[('bcnn',3)+q]+G[('bcnn',4)+q])/5,.25);l0=np.mean([O[('twin',k)+q] for k in range(5)],0);c0=ev.smo(np.mean([O[('cnn',k)+q] for k in range(5)],0),.25);b=beat(np.mean(ad,0))
        d={'OURS label-free, adapted':b,'OURS consensus, adapted':cons(b,l0,10,.7,3.),'ours, not adapted':beat(np.mean(no,0)),'Label-trained network + Bangalore file rates':np.mean(lb,0),'CNN-BiLSTM + Bangalore file rates':cb,'TS+CNN + Bangalore file rates':ev.ts_cnn(CU[q]['ts'],cb),'Label-trained network':l0,'CNN-BiLSTM':c0,'TS+CNN':ev.ts_cnn(CU[q]['ts'],c0),'fixed 25-200':fx(slice(0,5),'fixed 25-200'),'fixed 140-350':fx(slice(4,8),'fixed 140-350'),'fixed 200-450':fx(slice(5,10),'fixed 200-450'),'all bands':fx(slice(0,10),'all bands'),'fixed 25-90 (told the band)':np.interp((np.arange(m)+.5)*500,s+250,FRg[vit(S[:,:,:3].sum(-1)*2,FRg,3,ev.prior(.3))[0]]),'always 139':np.full(9,139.),**{k:ev.classic(k,CU[q]) for k in ev.CLASSIC},**{f'seed {k} adapted':beat(a) for k,a in enumerate(ad)},**{f'seed {k} not adapted':beat(a) for k,a in enumerate(no)}}
        for k,v in d.items(): B.setdefault(k,{})[q]=pad(v)
    ii=list(sel);W={k:np.array([[np.nanmean(np.abs(e[(i,s)]-sel[i][1])) for s in ev.SN] for i in ii]) for k,e in B.items()};ix=np.random.default_rng(0).integers(len(ii),size=(5000,len(ii)));own=lambda k:k.lower().startswith('ours') or k.startswith('seed');r=[]
    for o in('OURS label-free, adapted','OURS consensus, adapted'):
        a=W[o].mean(1);H=holm({k:wilcoxon(a,w.mean(1)).pvalue for k,w in W.items() if not own(k)})
        for k,w in W.items(): b=w.mean(1);r.append([o,k,*w.mean(0).round(1),b.mean().round(2),round(100*(1-a.mean()/b.mean())),*np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975]).round(0),round(H.get(k,np.nan),4)])
    return pd.DataFrame(r,columns=['ours','method','orig','+5','0','-5','-10','mean','lower %','low','high','Holm p']),W,ii
def ablate():
    mich.setup(ids,CT);res={};r=[]
    for n in('listen','clean','noaug','noatt'):
        for tag,sds in(('5 seeds',range(5)),*[(f'seed {s}',(s,)) for s in range(5)]):
            e={q:beat(y) for q,y in load(n,sds).items()};a={q:v for q,v in e.items() if len(q)==2};b={q:v for q,v in e.items() if len(q)==3};res[(n,tag)]=(a,b);r.append([n,tag,round(ev.summary(a,CT,ids)['mean'],2),round(werr(b).mean(),2)])
    c=[]
    for n in('clean','noaug','noatt'):
        x,y=res[('listen','5 seeds')],res[(n,'5 seeds')];c.append([n,*np.round(ev.compare(x[0],y[0],CT,ids),0),cmpr(x[1],y[1])[0],*cmpr(x[1],y[1])[1]])
    return pd.DataFrame(r,columns=['network','seeds','five levels','four mics']),pd.DataFrame(c,columns=['removed','5lev full lower %','lo','hi','mic full lower %','lo','hi'])
