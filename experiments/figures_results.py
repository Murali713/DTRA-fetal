"""Result figures 4-16. Reads scores/ only (scores/figure_data.pkl and scores/map_data.pkl hold the example signals)."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
import tables as mt
from scipy.signal import stft
WHICH=set(map(int,sys.argv[2:]));FD=pickle.load(open(H+'/scores/figure_data.pkl','rb'));MD=pickle.load(open(H+'/scores/map_data.pkl','rb'));ex=FD['ex'];LV=mt.LV;XL=['orig.','+5','0','−5','−10'];TURBO='turbo';LIGHT=matplotlib.colors.LinearSegmentedColormap.from_list('light',['#FFFFFF','#E8F1FA','#A9CDE8','#4F9BCB','#F2A03D','#D7301F'])
COL={'DTRA':RED,'DTRA-L':MAG,'Supervised':SKY,'TS + CNN':ORA,'CNN–BiLSTM':BLU,'Known band':GRY,'Selected band':GRN,'25–200 Hz':OLI,'All bands':BRO,'Autocorr.':GOL,'Cyclic':TEA,'Template s.':PUR,'NMF':'#E07B54','NMF + HMM':'#8C8C8C','Filter sel.':'#008FB3','Cyclic val.':'#D4669F'}
NAME={'Label-trained network':'Supervised','TS+CNN':'TS + CNN','CNN-BiLSTM':'CNN–BiLSTM','Folding, told the band':'Known band','Folding, band chosen per recording':'Selected band','Folding 25-200 Hz':'25–200 Hz','Folding all bands':'All bands','Autocorrelation':'Autocorr.','Cyclic':'Cyclic','Template subtraction':'Template s.','NMF':'NMF','NMF+HMM':'NMF + HMM','Filter selection (2024)':'Filter sel.','Cyclic with validation (2023)':'Cyclic val.'}
boot=lambda a,n=5000:np.quantile(a[np.random.default_rng(0).integers(len(a),size=(n,len(a)))].mean(1),[.025,.975],axis=0)
SHOW=lambda k: k+' (proposed)' if k in('DTRA','DTRA-L') else k
def three():
    """Error of 15 methods for every person and level in the three main tests."""
    s=mt.get('shiraz_levels');p=mt.get('published_shiraz');S={'DTRA':s['Label-free network (ours)'],**{NAME[k]:s[k] for k in NAME if k in s},'Known band':s['Folding 140-350 Hz'],'Filter sel.':p['Filter selection, 48 bands (2024)'],'Cyclic val.':p['Cyclic with validation (2023)']}
    b=mt.get('bangalore_naples_larger_test');B={'DTRA':b['Ours'],**{NAME[k]:b[k] for k in NAME if k in b}};e=mt.exact(3,110);E={'DTRA':e['Ours'],**{NAME[k]:e[k] for k in NAME if k in e}}
    m=['DTRA']+[x for x in NAME.values()];return [{k:T[k] for k in m} for T in (S,B,E)],s
T3,SH=three() if not WHICH or WHICH&{9,10,11,12,13} else (None,None)
best=lambda ax,x,y,t='best',c=GRN,**k:ax.text(x,y,'✓ '+t,color=c,fontsize=10,fontweight='bold',fontfamily=['Liberation Serif','DejaVu Sans'],**k)
def fig4():
    f,A=plt.subplots(3,4,figsize=(6.85,5.6),gridspec_kw=dict(hspace=.72,wspace=.3,height_ratios=(.75,1,1)));K=[('S','f40',99),('S','f40',-10),('B','b48',99),('B','b48',-10)];tt=['Shiraz','−10 dB','Bangalore','−10 dB']
    fr=np.geomspace(20,450,70)
    for c,k in enumerate(K):
        y=ex[k]['y'][2000:6000].astype(float);t=np.arange(4000)/1000;a=A[0,c];a.plot(t,y,color=BLU if k[2]==99 else RED,lw=0.36);a.set_ylim(-8,8);a.set_title(f'({"abcd"[c]}) {tt[c]}',loc='left')
        F_1,t1,Z=stft(y,1000,nperseg=128,noverlap=116,nfft=512);a=A[1,c];Q=20*np.log10(np.abs(Z)+1e-9);im=a.pcolormesh(t1,F_1,Q,cmap=TURBO,vmin=-52,vmax=-8,rasterized=True,shading='gouraud');a.set_ylim(0,450);a.set_title(f'({"efgh"[c]}) STFT',loc='left')
        Y=np.fft.fft(y,8192);w=np.fft.fftfreq(8192,.001);W=np.array([np.abs(np.fft.ifft(Y*np.exp(-.5*((w-q)/(q/6))**2)*(w>0)*2))[:4000] for q in fr]);W=20*np.log10(W+1e-6);o=slice(500,2000);a=A[2,c];im2=a.pcolormesh(np.arange(1500)[::4]/1000,fr,W[:,o][:,::4],cmap='inferno',vmin=-25,vmax=12,rasterized=True,shading='gouraud');a.set_yscale('log');a.set_yticks([25,50,100,200,400],['25','50','100','200','400']);a.minorticks_off();a.set_xticks([0,.5,1],['0','0.5','1']);a.set_title(f'({"ijkl"[c]}) Wavelet',loc='left')
        for r in range(3):
            A[r,c].set_xlabel('Time (s)')
            if r<2: A[r,c].set_xlim(0,4);A[r,c].set_xticks([0,2,4])
            if c: A[r,c].set_yticklabels([])
    for r,l in enumerate(('Amplitude','Hz','Hz')): A[r,0].set_ylabel(l)
    for r,q in((1,im),(2,im2)): p=A[r,3].get_position();ca=f.add_axes([p.x1+.015,p.y0,.013,p.height]);f.colorbar(q,cax=ca);ca.set_title('dB',fontsize=10)
    save(f,'fig04')
def fig5():
    f,A=plt.subplots(1,4,figsize=(6.85,2.2),gridspec_kw=dict(wspace=.16));lab=['25','40','60','90','140','200','250','300','350','400'];Z=(('S','Shiraz','Shiraz'),('B','Bangalore','Bangalore, clear stretches'),('P','Naples',None),('N','Mendeley','Mendeley'))
    for a,(k,t,q),l in zip(A,Z,'abcd'):
        g=np.asarray(FD['GP'] if k=='P' else FD['G'][k]);g=g/g.max()*100;kp=g>=50
        a.bar(np.arange(10)[kp],g[kp],color='#F2A65A',ec='#111111',lw=0.66,width=.82,label='gain, band kept');a.bar(np.arange(10)[~kp],np.maximum(g[~kp],1),color='#BFC5CC',ec='#111111',lw=0.66,width=.82,label='gain, band rejected');a.axhline(50,color=RED,lw=1.19,ls='--')
        if q: v=FD['share'][q]*100;m=v.mean(0);lo,hi=boot(v);a.errorbar(range(10),m,yerr=[m-lo,hi-m],color=BLU,marker='o',ms=4.5,lw=1.45,elinewidth=0.98,capsize=2,label='correct windows')
        a.set_title(f'({l}) {t}',loc='left');a.set_xticks([0,3,6,9],[lab[q] for q in(0,3,6,9)]);a.set_ylim(0,110);a.set_xlabel('Edge (Hz)')
        if l!='a': a.set_yticklabels([])
    A[0].set_ylabel('Percent');h,l=A[0].get_legend_handles_labels();f.legend(h,l,loc='lower center',bbox_to_anchor=(.5,1.0),ncols=3);save(f,'fig05')
def fig6():
    f,A=plt.subplots(3,3,figsize=(6.85,4.3),gridspec_kw=dict(hspace=.5,wspace=.08));K=[('S','f40','Shiraz',[4,5,6,7,8,9]),('B','b48','Bangalore',[0,1]),('P','p26_0','Naples',[0,1,2])];z=lambda v:(v-v.mean())/v.std();t=np.arange(250)/50
    for c,(h,i,n,b) in enumerate(K):
        o=ex[(h,i,-10)];w=slice(100,350)
        for r,(v,co,tt) in enumerate(((o['f'][w][:,b].mean(1),'#111111',n+', input'),(o['Y'][w,0],RED,'Fetal track'),(o['Y'][w,3],PUR,'Maternal track'))):
            a=A[r,c];a.plot(t,z(v),color=co,lw=1.25);a.set_xlim(0,5);a.set_ylim(-2.6,4.2);a.set_yticks([-2,0,2,4]);a.set_title(f"({'abcdefghi'[r*3+c]}) {tt}",loc='left',color=co)
            if r<2: a.set_xticklabels([])
            else: a.set_xlabel('Time (s)')
            if c: a.set_yticklabels([])
    A[1,0].set_ylabel('Standardised envelope');save(f,'fig06')
def fig7():
    P=[('clean','Reference (clean)'),('Ours','Proposed (DTRA)'),('Folding, band chosen per recording','Selected band'),('Folding, told the band','Known band'),('Folding all bands','All bands'),('Template subtraction','Template subtr.'),('Autocorrelation','Autocorrelation'),('Cyclic','Cyclic frequency'),('NMF','NMF')]
    e=MD['err'];P=P[:2]+sorted(P[2:],key=lambda q:e[q[0]]);f,A=plt.subplots(3,3,figsize=(6.85,4.6),gridspec_kw=dict(hspace=.42,wspace=.1));R=np.arange(90,211)
    for a,(k,n),l in zip(A.flat,P,'abcdefghi'):
        M=MD['M'][k];M=np.maximum(M,np.median(M,1,keepdims=True));M=(M-M.min(1,keepdims=True))/(np.ptp(M,1,keepdims=True)+1e-9);t=np.linspace(5,85,len(M));im=a.pcolormesh(t,R,M.T,cmap=TURBO,vmin=0,vmax=1,rasterized=True,shading='gouraud');a.set_title(f'({l}) {n}',loc='left',color=GRN if k=='Ours' else '#111111');a.plot((np.arange(9)+.5)*10,MD['ref'],color='white',lw=1.8,ls=(0,(2,1.4)));a.set_xlim(5,85);a.set_ylim(90,210);a.set_yticks([100,150,200]);a.set_xticks([20,50,80])
        if k!='clean': a.text(.975,.07,('✓ ' if k=='Ours' else '')+f'{e[k]:.1f} bpm',transform=a.transAxes,ha='right',va='bottom',fontsize=10,color='white' if k=='Ours' else '#111111',fontfamily=['Liberation Serif','DejaVu Sans'],fontweight='bold',bbox=dict(fc=GRN if k=='Ours' else 'white',ec=GRN if k=='Ours' else '#111111',lw=0.86,pad=2))
        if k=='Ours': [s.set(color=GRN,lw=1.98) for s in a.spines.values()]
        if a not in A[2]: a.set_xticklabels([])
        else: a.set_xlabel('Time (s)')
        if a not in A[:,0]: a.set_yticklabels([])
        else: a.set_ylabel('Rate (bpm)')
    ca=f.add_axes([.92,.11,.015,.77]);f.colorbar(im,cax=ca);ca.set_title('Score',fontsize=10,pad=10);save(f,'fig07')
def fig8():
    W=pd.read_csv(H+'/scores/shiraz_windows.csv.gz',dtype={'level':str});W=W[W.level.isin(['-10'])];g=W.groupby('recording');n=g.ctg.count();rg=(g.ctg.max()-g.ctg.min())[n>=8].sort_values(ascending=False);K=list(rg.index[:3]);print(rg.head(4).to_dict())
    f,A=plt.subplots(2,3,figsize=(6.85,3.9),sharex='col',gridspec_kw=dict(height_ratios=(2.2,1),hspace=.1,wspace=.3));S=(('CNN-BiLSTM','CNN–BiLSTM',BLU,'s','--'),('Folding 140-350 Hz','known band',GOL,'^','-.'),('Consensus (ours)','DTRA-L (proposed)',RED,'o','-'))
    for c,k in enumerate(K):
        w=W[W.recording==k].sort_values('window');t=(w.window+.5)*10;a,b=A[0,c],A[1,c];a.plot(t,w.ctg,color='#111111',lw=2.11,marker='D',ms=4.5,label='CTG')
        for q,(m,n_,co,mk,ls) in enumerate(S): a.plot(t,w[m],color=co,marker=mk,ls=ls,ms=4.5,lw=1.39,label=n_);b.bar(t+(q-1)*2.7,(w[m]-w.ctg).abs(),width=2.6,color=co,ec='#111111',lw=0.35)
        a.set_title(f'({"abc"[c]}) Recording {k}',loc='left');b.set_xlabel('Time (s)');b.set_ylim(0,None);b.set_xticks([0,40,80])
    A[0,0].set_ylabel('Rate (bpm)');A[1,0].set_ylabel('Error (bpm)');h,l=A[0,0].get_legend_handles_labels();f.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.94),ncols=4);save(f,'fig08')
def fig9():
    b=mt.D[mt.D.test=='bangalore_naples_larger_test'];per=sorted(b.person.unique());ib=np.array([p[0]=='b' for p in per]);S,B,E=T3;Z=((S,None,'Shiraz, 79 women'),(B,ib,'Bangalore, 19 women'),(B,~ib,'Naples, 24 women'),(E,None,'Exercise, 10 adults'))
    f,A=plt.subplots(2,2,figsize=(6.85,4.3),gridspec_kw=dict(wspace=.17,hspace=.5));A=A.ravel();K=[('Autocorr.','v',':'),('Template s.','P','--'),('Filter sel.','X','-.'),('Known band','D',':'),('Selected band','s','--'),('DTRA','o','-')]
    for a,(T,ix,t),l in zip(A,Z,'abcd'):
        for k,mk,ls in K:
            v=T[k] if ix is None else T[k][ix];m=v.mean(0)
            if k=='DTRA': lo,hi=boot(v);a.errorbar(range(5),m,yerr=[m-lo,hi-m],color=RED,marker=mk,ms=5.5,lw=1.85,capsize=2.5,elinewidth=1.2,label='proposed (DTRA)',zorder=9)
            else: a.plot(range(5),m,color=COL[k],marker=mk,ls=ls,ms=5,lw=1.32,label={'Autocorr.':'autocorrelation','Template s.':'template subtraction','Filter sel.':'filter selection','Known band':'folding, known band','Selected band':'folding, selected band'}[k])
        a.set_title(f'({l}) {t}',loc='left',fontsize=10);a.set_xticks(range(5),XL);a.set_xlabel('Fetal to maternal level (dB)');a.set_yscale('log');a.set_ylim(.05,65);a.set_yticks([.1,1,10],['0.1','1','10']);a.margins(x=.05)
    A[0].set_ylabel('MAE (bpm)');A[2].set_ylabel('MAE (bpm)');h,l=A[0].get_legend_handles_labels();o=[5,4,3,2,1,0];f.legend([h[i] for i in o],[l[i] for i in o],loc='lower center',bbox_to_anchor=(.5,.94),ncols=3);save(f,'fig09')
def rank_all():
    from scipy.stats import rankdata,studentized_range
    M=np.vstack([np.stack([T[k].mean(1) for k in T3[0]],1) for T in T3]);R=np.apply_along_axis(rankdata,1,M).mean(0);k,n=M.shape[1],len(M);return dict(zip(T3[0],R)),studentized_range.ppf(.95,k,np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*n)),n
def fig10():
    R,cd,n=rank_all();K=sorted(R,key=R.get);f=plt.figure(figsize=(6.85,2.95))
    b=f.add_axes([0,0,1,1]);N=len(K);X=lambda r:(r-1)/(N-1)*100;b.set_xlim(-46,146);b.set_ylim(0,40);b.axis('off');b.plot([X(1),X(N)],[33,33],color='#111111',lw=1.32)
    for r in range(1,N+1): b.plot([X(r)]*2,[33,34.2 if r%2 else 33.7],color='#111111',lw=1.06);r%2 and b.text(X(r),35,str(r),ha='center',va='bottom',fontsize=10)
    b.plot([X(1),X(1+cd)],[39,39],color='#111111',lw=1.58);[b.plot([x,x],[38.2,39.8],color='#111111',lw=1.32) for x in(X(1),X(1+cd))];b.text(X(1+cd)+2,39,f'CD = {cd:.2f}',va='center',fontsize=10);b.text(78,39,'mean rank, 132 persons',va='center',ha='center',fontsize=10)
    h=(N+1)//2;cl=[]
    for i in range(N):
        j=max(q for q in range(N) if R[K[q]]-R[K[i]]<cd)
        if j>i and not any(p<=i and j<=q for p,q in cl): cl.append((i,j))
    for q,(i,j) in enumerate(cl): b.plot([X(R[K[i]])-.5,X(R[K[j]])+.5],[31-1.25*(q%3)]*2,color=RED,lw=2.64,solid_capstyle='butt',zorder=6)
    for q,k in enumerate(K):
        left=q<h;y=25-3.35*(q if left else N-1-q);x=X(R[k]);c=GRN if k=='DTRA' else '#111111';b.plot([x,x,-3 if left else 103],[33,y,y],color=c,lw=1.58 if k=='DTRA' else .85);b.text(-4 if left else 104,y,f'{SHOW(k)}  {R[k]:.1f}' if left else f'{R[k]:.1f}  {k}',ha='right' if left else 'left',va='center',fontsize=10,color=c)
    print('ranks',{k:round(v,2) for k,v in sorted(R.items(),key=lambda z:z[1])},'CD',cd,'n',n);save(f,'fig10')
def fig11():
    f,A=plt.subplots(2,1,figsize=(6.85,5.),gridspec_kw=dict(hspace=.82));S=dict(T3[0]);S={'DTRA-L':SH['Consensus (ours)'],**S}
    for a,(T,t,lg,own) in zip(A,((S,'(a) Shiraz, 79 women',False,'DTRA-L'),(T3[1],'(b) Bangalore and Naples, 43 women',True,'DTRA'))):
        K=sorted(T,key=lambda k:T[k].mean());a.axvspan(-.5,.5+sum('DTRA' in k for k in K[:2])-1,color='#BFE6C8',zorder=0)
        for i,k in enumerate(K):
            v=T[k].mean(1);c=COL[k];a.boxplot(v,positions=[i],widths=.64,patch_artist=True,showfliers=False,boxprops=dict(fc=matplotlib.colors.to_rgba(c,.42),ec='#111111',lw=0.79),medianprops=dict(color='#111111',lw=1.58),whiskerprops=dict(lw=0.92),capprops=dict(lw=0.92),zorder=3);j=np.random.default_rng(i).uniform(-.23,.23,len(v));a.plot(i+j,v,'o',ms=3.1,color=c,mec='#111111',mew=0.26,zorder=4);a.plot(i,v.mean(),'D',ms=6,color='white',mec='#111111',mew=1.05,zorder=6)
        a.set_xticks(range(len(K)),[SHOW(k) for k in K],rotation=45,ha='right',rotation_mode='anchor');a.set_xlim(-.5,len(K)-.5);[l.set_color(GRN) for l in a.get_xticklabels() if l.get_text().startswith('DTRA')];a.set_title(t,loc='left');a.set_ylabel('MAE (bpm)')
        a.set_yscale('log');a.set_ylim((.7,60) if not lg else (.05,60));a.set_yticks([1,3,10,30] if not lg else [.1,.3,1,3,10,30],['1','3','10','30'] if not lg else ['0.1','0.3','1','3','10','30']);a.minorticks_off();best(a,-.42,44,t='',va='center');print(t,K)
    save(f,'fig11')
def fig12():
    """Grouped bars: reduction of the error by DTRA for each compared method and test, 95% bootstrap interval over persons."""
    f,a=plt.subplots(figsize=(6.85,2.15));o=sorted([k for k in T3[0] if k!='DTRA'],key=lambda k:np.mean([1-Q['DTRA'].mean()/Q[k].mean() for Q in T3]))
    for t,(T,n,c) in enumerate(zip(T3,('Shiraz','Bangalore and Naples','Exercise'),('#4F81C7','#D9534A','#4FA96B'))):
        x=T['DTRA'].mean(1);ix=np.random.default_rng(0).integers(len(x),size=(5000,len(x)));M=[]
        for k in o: y=T[k].mean(1);M.append((100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[ix].mean(1)/y[ix].mean(1)),[.025,.975])))
        M=np.array(M);p=np.arange(len(o))+(t-1)*.27;print(n,dict(zip(o,M.round(1).tolist())))
        a.bar(p,M[:,0],width=.25,color=c,ec='#111111',lw=.6,label=n,zorder=3);a.errorbar(p,M[:,0],yerr=[M[:,0]-M[:,1],M[:,2]-M[:,0]],fmt='none',ecolor='#111111',elinewidth=1.,capsize=1.8,capthick=1.,zorder=4)
        [a.plot(u,m[2]+7,'o',ms=5.5,color='white',mec='#111111',mew=1.2,zorder=6) for u,m in zip(p,M) if m[1]<=0]
    a.axhline(0,color='#111111',lw=1.,zorder=5);a.set_xticks(range(len(o)),o,rotation=35,ha='right',rotation_mode='anchor');a.tick_params(axis='x',length=0);a.set_xlim(-.55,len(o)-.45);a.set_ylim(-18,112);a.set_yticks([0,25,50,75,100]);a.set_ylabel('Reduction by DTRA (%)',y=.42);a.grid(axis='y',color='#D5D9DF',lw=.7,zorder=0);a.set_axisbelow(True);a.legend(loc='lower center',bbox_to_anchor=(.5,1.),ncols=3);save(f,'fig12')
def fig13():
    BL=matplotlib.colors.LinearSegmentedColormap.from_list('b',['#FFFFFF','#DCEAF7','#9CC7E6']);W=pd.read_csv(H+'/scores/shiraz_windows.csv.gz');X=pd.read_csv(H+'/scores/exact_heartbeat_windows.csv.gz',dtype={'level':str});X=X[X.test==3]
    f,A=plt.subplots(2,4,figsize=(6.85,4.2),gridspec_kw=dict(wspace=.12,hspace=.62))
    for r,(D,y,E,lb,M) in enumerate(((W,'ctg',[0,130,140,150,999],['<130','130–','140–','≥150'],(('Consensus (ours)','DTRA-L'),('Label-free network (ours)','DTRA'),('Folding 140-350 Hz','Known band'),('TS+CNN','TS + CNN'))),(X,'true_rate',[0,110,130,150,999],['<110','110–','130–','≥150'],(('Ours','DTRA'),('Folding, told the band','Known band'),('Folding, band chosen per recording','Selected band'),('Filter selection (2024)','Filter sel.'))))):
        for c,(k,n) in enumerate(M):
            a=A[r,c];C=pd.crosstab(pd.cut(D[y],E,right=False,labels=range(4)),pd.cut(D[k].fillna(139),E,right=False,labels=range(4)),dropna=False).to_numpy(float);acc=100*np.trace(C)/C.sum();P=100*C/C.sum(1,keepdims=True);print(n,'n',C.sum(1),'acc',acc.round(1),'balanced',np.diag(P).mean().round(1));print(P.round(0));a.imshow(P,cmap=BL,vmin=0,vmax=100,aspect='auto')
            for i in range(4):
                for j in range(4): a.text(j,i,f'{P[i,j]:.0f}',ha='center',va='center',fontsize=10,color='#111111' if i==j else '#444444')
                a.add_patch(Rectangle((i-.5,i-.5),1,1,fill=False,ec=GRN if n.startswith('DTRA') else '#111111',lw=1.2,zorder=5))
            a.set_xticks(range(4),lb,rotation=45,ha='right',rotation_mode='anchor');a.set_yticks(range(4),lb if c==0 else []);a.tick_params(length=0);a.set_title(f'({"abcdefgh"[4*r+c]}) {n}',loc='left',color=GRN if n.startswith('DTRA') else '#111111')
            if r: a.set_xlabel('Estimate (bpm)')
        A[r,0].set_ylabel(('CTG' if r==0 else 'Exact rate')+' (bpm)')
    save(f,'fig13')
def fig14():
    W=pd.read_csv(H+'/scores/shiraz_windows.csv.gz');f,A=plt.subplots(1,4,figsize=(6.85,2.6),gridspec_kw=dict(wspace=.12))
    for a,(k,n),l in zip(A,(('Consensus (ours)','DTRA-L'),('Label-free network (ours)','DTRA'),('Label-trained network','Supervised'),('TS+CNN','TS + CNN')),'abcd'):
        d=W[k]-W.ctg;m=(W[k]+W.ctg)/2;im=a.hexbin(m,d,gridsize=(26,22),extent=(110,190,-45,45),cmap=TURBO,mincnt=1,norm=matplotlib.colors.LogNorm(1,150),lw=0.35,rasterized=True);b,s=d.mean(),d.std();a.axhline(b,color='#111111',lw=1.45);[a.axhline(b+u*1.96*s,color=RED,lw=1.32,ls='--') for u in(-1,1)];a.set_title(f'({l}) {n}',loc='left',color=GRN if n.startswith('DTRA') else '#111111');a.set_xlim(110,190);a.set_ylim(-45,45);a.set_xlabel('Mean (bpm)');a.set_xticks([120,150,180]);a.text(.5,.045,f'{b:+.1f} ± {1.96*s:.1f}'.replace('-','−'),transform=a.transAxes,ha='center',fontsize=10,bbox=dict(fc='white',ec='#111111',lw=0.79,pad=2));l!='a' and a.set_yticklabels([])
    A[0].set_ylabel('Difference (bpm)');ca=f.add_axes([.915,.11,.013,.77]);f.colorbar(im,cax=ca,ticks=[1,10,100]).ax.set_yticklabels(['1','10','100']);ca.set_title('n',fontsize=10);save(f,'fig14')
def fig15():
    T=FD['tracks'];f,(a,b,c)=plt.subplots(1,3,figsize=(6.85,3.),gridspec_kw=dict(wspace=.45));print(T.to_string());lb=['95','110','120','140','160'];v=T.to_numpy(float)
    for j,(co,mk,n,ls) in enumerate(((RED,'o','fetal','-'),(PUR,'s','maternal','--'))): m=v[:,3+j];lo,hi=v[:,5+2*j],v[:,6+2*j];a.errorbar(np.arange(5)+(j-.5)*.1,m,yerr=[np.maximum(m-lo,0),np.maximum(hi-m,0)],color=co,marker=mk,ms=6,lw=1.5,ls=ls,capsize=3,elinewidth=1.2,label=n)
    a.set_ylim(0,108);a.set_ylabel('Correct windows (%)');a.set_xticks(range(5),lb);a.set_xlabel('True rate from (bpm)');a.set_title('(a) Tracks',loc='left');a.legend(loc='lower right')
    E=mt.exact(3,110);ST=(('Folding, told the band','folding, known band',GRY,'D',':'),('Filter selection (2024)','filter selection','#008FB3','X','-.'),('Ours, not adapted','band gate only',GOL,'v','--'),('Ours, earlier answer step','without owner decision',BLU,'s','--'),('Ours','proposed (DTRA)',RED,'o','-'))
    for m,n,co,mk,ls in ST: b.plot(range(5),E[m].mean(0),color=co,marker=mk,ls=ls,ms=5.5,lw=1.7 if m=='Ours' else 1.4,label=n,zorder=5 if m=='Ours' else 3)
    b.set_xticks(range(5),XL);b.set_ylim(0,31);b.set_xlabel('Level (dB)');b.set_ylabel('MAE (bpm)');b.set_title('(b) ≥110 bpm',loc='left')
    R=[mt.exact(3,lo,hi) for lo,hi in ((95,110),(110,120),(120,140),(140,160),(160,180))]
    for m,n,co,mk,ls in ST: g=[np.nanmean(e[m]) for e in R];c.plot(range(5),g,color=co,marker=mk,ls=ls,ms=5.5,lw=1.7 if m=='Ours' else 1.4,zorder=5 if m=='Ours' else 3)
    c.axvline(.5,color='#111111',lw=1.06,ls=':');c.set_xticks(range(5),lb);c.set_ylim(0,36);c.set_xlabel('True rate from (bpm)');c.set_ylabel('MAE (bpm)');c.set_title('(c) By true rate',loc='left');h,l=b.get_legend_handles_labels();f.legend(h[::-1],l[::-1],loc='lower center',bbox_to_anchor=(.5,.96),ncols=3);save(f,'fig15')
def fig16():
    """Removed components of the final method (one seed) and sensitivity of module M4."""
    N=pd.read_csv(H+'/scores/network_comparison.csv');v=lambda t,m:N[(N.test==t)&(N.method==m)].mae.mean();K=[('no maternal mixing','no maternal mixing'),('fixed band, no gate','no band selection'),('gate not used','no gate in use'),('no blocked bands','no blocked bands'),('no random filter','no random filter'),('one clock','one clock teacher'),('fetal track only','fetal track only'),('DTRA','DTRA, one seed')]
    f=plt.figure(figsize=(6.85,4.6));G=GridSpec(2,3,figure=f,hspace=.62,wspace=.2,height_ratios=(1.1,1));a=f.add_subplot(G[0,:]);x=np.arange(len(K))
    for i in range(1,len(K),2): a.axvspan(i-.5,i+.5,color='#EEF1F5',zorder=0)
    for j,(t,n,c,mk) in enumerate((('ablation_same','same recorder','#1F4E9E','s'),('ablation_unseen','unseen recorder',RED,'o'),('ablation_shiraz_levels','Shiraz',GRN,'^'),('ablation_microphones','microphones','#B8860B','D'))): h=[v(t,k) for _,k in K];a.plot(x+(j-1.5)*.2,h,ls='none',marker=mk,ms=7.5,color=c,mec='#111111',mew=.8,label=n,zorder=3);print(t,np.round(h,2))
    a.set_yscale('log');a.set_ylim(.35,25);a.set_yticks([.5,1,2,5,10,20],['0.5','1','2','5','10','20']);a.minorticks_off();a.set_xticks(x,[n for n,_ in K],rotation=20,ha='right',rotation_mode='anchor');[l.set_color(GRN) for l in a.get_xticklabels() if l.get_text()=='DTRA'];a.set_ylabel('MAE (bpm)');a.set_title('(a) Removed component',loc='left');a.grid(axis='y',color='#D5D9DF',lw=.7,zorder=0);a.legend(loc='lower center',bbox_to_anchor=(.5,1.14),ncols=4);a.set_xlim(-.5,len(K)-.5)
    for k,(key,t,x0,l) in enumerate((('sd','Prior deviation (bpm)',16,'b'),('tau','Evidence limit',.5,'c'),('lone','Lower rate limit (bpm)',110,'d'))):
        b=f.add_subplot(G[1,k]);v=np.array(FD['sens'][key])
        for j,(n,c,m,ls) in enumerate((('exercise, development',GRN,'o','-'),('Shiraz',BLU,'s','--'),('Bangalore and Naples',ORA,'^','-.'))): b.plot(v[:,0],v[:,j+1],color=c,marker=m,ls=ls,ms=5.5,lw=1.65,label=n);z=np.argmin(abs(v[:,0]-x0));b.plot(v[z,0],v[z,j+1],'o',ms=11,mfc='none',mec=RED,mew=1.5)
        b.set_ylim(-.3,5);b.set_yticks(range(6));b.set_xlabel(t);b.set_title(f'({l})',loc='left')
        if k: b.set_yticklabels([])
        else: b.set_ylabel('MAE (bpm)');h,la=b.get_legend_handles_labels()
    f.legend(h,la,loc='upper center',bbox_to_anchor=(.5,.01),ncols=3);save(f,'fig16')
def unseen():
    """Final test: maternal sound of pregnant women from an unseen recorder. Error per person and level, 43 women."""
    d=mt.get('unseen_recorder_bangalore_naples',LV[1:]);return {'DTRA':d['Ours'],**{NAME[k]:d[k] for k in NAME if k in d}}
def coverage(e,h,w,share):
    """Mean error of the windows with the largest evidence."""
    e,h=np.asarray(e,float),np.asarray(h,float);k=np.argsort(-h,kind='stable');return np.array([e[k[:int(round(q*len(e)))]].mean() for q in share])
def fig17():
    f,(a,b,c,d)=plt.subplots(1,4,figsize=(6.85,2.55),gridspec_kw=dict(wspace=.5));U=unseen();K=[('Autocorr.','v',':'),('Template s.','P','--'),('Known band','D',':'),('Selected band','s','--'),('DTRA','o','-')];X4=['+5','0','−5','−10']
    for k,mk,ls in K:
        m=U[k].mean(0)
        if k=='DTRA': lo,hi=boot(U[k]);a.errorbar(range(4),m,yerr=[m-lo,hi-m],color=RED,marker=mk,ms=5.5,lw=1.85,capsize=2.5,elinewidth=1.2,label='proposed (DTRA)',zorder=9)
        else: a.plot(range(4),m,color=COL[k],marker=mk,ls=ls,ms=5,lw=1.32,label={'Autocorr.':'autocorrelation','Template s.':'template subtraction','Known band':'folding, known band','Selected band':'folding, selected band'}[k])
    a.set_xticks(range(4),X4);a.set_yscale('log');a.set_ylim(.1,30);a.set_yticks([.1,1,10],['0.1','1','10']);a.set_xlabel('Level (dB)');a.set_ylabel('MAE (bpm)');a.set_title('(a) Fetal rate',loc='left')
    W=pd.read_csv(H+'/scores/unseen_recorder_windows.csv.gz',dtype={'level':str,'person':str,'donor':str});W['level']=W.level.replace({'5':'+5'});q=W[W.level.isin(['0','-5','-10'])&(W.group=='bangalore_naples')];im=b.hexbin(q.maternal_reference,q.maternal_track,gridsize=(18,16),extent=(60,130,60,130),cmap='turbo',mincnt=1,norm=matplotlib.colors.LogNorm(1,400),lw=.3,rasterized=True);b.plot([60,130],[60,130],color='white',lw=1.4,ls='--');b.set_xticks([70,100,130]);b.set_yticks([70,100,130]);b.set_xlim(60,130);b.set_ylim(60,130);b.set_xlabel('Annotation (bpm)');b.set_ylabel('Track (bpm)');b.set_title('(b) Maternal rate',loc='left');ok=((q.maternal_track-q.maternal_reference).abs()<=5).mean();print('maternal track within 5 bpm',ok)
    S=np.linspace(1,.4,13);z=W[W.group=='bangalore_naples'];z=z[z.reference.notna()];c.plot(100*S,coverage((z.Ours-z.reference).abs().to_numpy(),z.evidence.to_numpy(),z.person,S),color=RED,marker='o',ms=4,lw=1.7,label='unseen recorder')
    E=mt.D;x=pd.read_csv(H+'/scores/evidence_windows.csv.gz',dtype={'person':str})
    for t,n,co,mk,ls in (('larger','known recorder','#1F4E9E','s','--'),('shiraz','Shiraz','#1B7F3A','^','-.'),('exercise','exercise','#B8860B','D',':')):
        y=x[(x.test==t)&x.reference.notna()]
        if len(y): c.plot(100*S,coverage((y.rate-y.reference).abs().to_numpy(),y.evidence.to_numpy(),y.person,S),color=co,marker=mk,ms=4,lw=1.4,ls=ls,label=n)
    c.set_xlim(103,37);c.set_xticks([100,70,40]);c.set_ylim(0,None);c.tick_params(axis='x',pad=4);c.set_xlabel('Kept windows (%)');c.set_ylabel('MAE (bpm)');c.set_title('(c) Evidence',loc='left')
    N=pd.read_csv(H+'/scores/network_comparison.csv');N=N[N.method.str.startswith('persons_')]
    for t,n,co,mk,ls in (('persons_same','same recorder','#1F4E9E','s','--'),('persons_unseen','unseen recorder',RED,'o','-')): g=N[N.test==t];g=g.assign(n=g.method.str[8:].astype(int)).groupby('n').mae.mean();d.plot(range(len(g)),g.to_numpy(),color=co,marker=mk,ls=ls,ms=5.5,lw=1.7);print(t,g.round(2).to_dict())
    d.set_xticks(range(len(g)),[str(v) if v<90 else 'all' for v in g.index]);d.set_ylim(0,5.4);d.set_xlabel('Women');d.set_ylabel('MAE (bpm)');d.set_title('(d) Training',loc='left')
    h,l=a.get_legend_handles_labels();f.legend(h[::-1],l[::-1],loc='lower center',bbox_to_anchor=(.3,.97),ncols=2);h,l=c.get_legend_handles_labels();f.legend(h,l,loc='lower center',bbox_to_anchor=(.78,.97),ncols=2)
    save(f,'fig17')
if __name__=='__main__':
    for n in range(4,18):
        if not WHICH or n in WHICH: globals()[f'fig{n}']()
