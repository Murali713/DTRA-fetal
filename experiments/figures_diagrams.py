"""Figures 1-3: approaches, analysis and overview of DTRA. All curves are taken from the recordings and the network output."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
FD=pickle.load(open(H+'/scores/figure_data.pkl','rb'));MD=pickle.load(open(H+'/scores/map_data.pkl','rb'));ex=FD['ex'];E9,EM=ex[('B','b48',99)],ex[('B','b48',-10)];z=lambda v:(v-v.mean())/v.std();G=FD['G']['B'];K_='#111111'
LIGHT=matplotlib.colors.LinearSegmentedColormap.from_list('l',['#FFFFFF','#E3DBF3','#9C82CF','#5B2F9B'])
def card(ax,x,y,w,h,c,fc,lw=1.2,z_=3,r=1.1,ls='-'): ax.add_patch(FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r},rounding_size={r}',fc=fc,ec=c,lw=lw,zorder=z_,ls=ls,mutation_aspect=1))
def pulse(ax,x,y,w,h,c,n):
    """Monitor symbol: frame with a pulse train of n beats."""
    ax.add_patch(FancyBboxPatch((x-w/2+.5,y-h/2+.5),w-1,h-1,boxstyle='round,pad=.5,rounding_size=.5',fc='#FFFFFF',ec=c,lw=1.2,zorder=7));t=np.linspace(0,1,600);u=(t*n)%1
    v=np.exp(-.5*((u-.5)/.035)**2)-.38*np.exp(-.5*((u-.6)/.035)**2)-.16*np.exp(-.5*((u-.41)/.03)**2)+.16*np.exp(-.5*((u-.8)/.06)**2);ax.plot(x-w/2+.7+t*(w-1.4),y-h*.12+v*h*.5,color=c,lw=1.15,zorder=8,solid_joinstyle='round')
def curve(ax,x,y,w,h,v,c,lw=1.1,yl=None):
    i=inset(ax,x,y,w,h);i.plot(v,color=c,lw=lw);i.margins(x=0);yl and i.set_ylim(*yl);return i
def net(ax,x,y,w,h,c,N=(4,5,5,3),cols=(BLU,PUR,PUR,GRN),r=.62):
    X=np.linspace(x,x+w,len(N));P=[[(X[k],y+h/2+(j-(n-1)/2)*h/5) for j in range(n)] for k,n in enumerate(N)]
    for A,B in zip(P,P[1:]):
        for p in A:
            for q in B: ax.plot([p[0],q[0]],[p[1],q[1]],color='#8C8C8C',lw=.45,zorder=5)
    for A,k in zip(P,cols): [ax.add_patch(Circle(p,r,fc=k,ec=K_,lw=.5,zorder=6)) for p in A]
def bars(ax,x,y,w,h,on):
    i=inset(ax,x,y,w,h);i.bar(range(10),G,color=[on if v>=.5*G.max() else '#C4CBD5' for v in G],ec=K_,lw=.5,width=.8);i.axhline(.5*G.max(),color=RED,lw=1.1,ls='--')
def fig1():
    f,ax=canvas(W,100,63);X=((0,18),(24.5,20),(51,20),(77.5,22.5));h=14
    def row(y,t,c,fc,lab):
        txt(ax,0,y+h+2.4,t,c,ha='left')
        for k,((x,w),l) in enumerate(zip(X,lab)):
            card(ax,x,y,w,h,K_ if k==0 else c if k<3 else (RED if c!=GRN else GRN),F_['y'] if k==0 else fc if k<3 else (F_['r'] if c!=GRN else '#FFFFFF'));l and txt(ax,x+w/2,y+h-2.3,l,K_ if k==0 else c)
            if k: arrow(ax,[(X[k-1][0]+X[k-1][1],y+h/2),(x,y+h/2)],K_ if k==1 else c,hl=2,hw=.8)
    def sig(x,y,w,hh,k,c): curve(ax,x,y,w,hh,ex[k]['y'][2000:4200],c,.6,(-6,6))
    y=43.5;row(y,'(a) Fixed-band analysis',BLU,F_['b'],('Loud mother','Fixed band','Periodicity',''));sig(1,y+.8,16,9.5,('B','b48',-10),K_)
    i=inset(ax,25.5,y+1,18,9.6);t=np.linspace(0,10,300);a,b=np.exp(-.5*((t-3)/.75)**2),np.exp(-.5*((t-6.8)/1.)**2);i.fill_between(t,a,color=BLU,alpha=.35);i.plot(t,a,color=BLU,lw=1.4);i.plot(t,.85*b,color=RED,lw=1.4,ls='--');i.plot([0,10],[0,0],color=K_,lw=1);i.set_ylim(-.02,1.1)
    v=z(EM['f'][:,:2].mean(1));ac=np.correlate(v,v,'full')[len(v)-1:][8:75]/len(v);i=curve(ax,52,y+1,18,9.2,ac,BLU,1.4);q=[k for k in range(1,len(ac)-1) if ac[k]>ac[k-1] and ac[k]>=ac[k+1]];k=max(q,key=lambda k:ac[k]);i.plot([k],[ac[k]],'o',color=PUR,ms=5.5,mec=K_,mew=.6);i.set_ylim(ac.min()-.05,ac.max()*1.25)
    pulse(ax,83,y+h/2,8,7,PUR,2);txt(ax,93.3,y+h/2,'Maternal\nrate',PUR,linespacing=1.1)
    y=22;row(y,'(b) Label-trained network',ORA,F_['o'],('Sound and CTG','Network','New hospital',''));sig(1,y+6,16,5,('S','f40',99),K_);cg=pd.read_csv(H+'/scores/shiraz_windows.csv.gz');cg=cg[(cg.recording=='f40')&(cg.level.astype(str)==str(cg.level.iloc[0]))].sort_values('window').ctg.to_numpy();i=curve(ax,1.3,y+1,15.4,4.6,cg,RED,1.3);i.grid(True,color='#E3B7B2',lw=.4);i.set_xticks(range(len(cg)));i.set_yticks(np.linspace(cg.min(),cg.max(),4));i.tick_params(length=0,labelleft=False,labelbottom=False)
    net(ax,27.5,y+1,14,9.6,ORA,cols=(BLU,ORA,ORA,RED));sig(52,y+.8,18,9.5,('B','b48',99),TEA);pulse(ax,82.3,y+h/2,7,7,'#6E6E6E',2);txt(ax,93,y+h/2,'Network\nnot adapted',RED,linespacing=1.1)
    y=.5;row(y,'(c) Proposed method (DTRA)',GRN,F_['g'],('Loud mother','Band gate','Two tracks',''));sig(1,y+.8,16,9.5,('B','b48',-10),K_);bars(ax,25.7,y+1,17.6,9.6,GRN);curve(ax,52,y+5.7,18,5.,z(EM['Y'][100:250,0]),RED,1.2);curve(ax,52,y+.7,18,4.8,z(EM['Y'][100:250,3]),PUR,1.2)
    pulse(ax,82,y+10.2,7,5.2,RED,4);txt(ax,92.7,y+10.2,'Fetal rate',RED);pulse(ax,82,y+3.8,7,5.2,PUR,2);txt(ax,92.7,y+3.8,'Maternal rate',PUR);save(f,'fig01')
def fig2():
    f,(a,e,b)=plt.subplots(1,3,figsize=(6.85,2.15),gridspec_kw=dict(wspace=.36));t=FD['TH1'];r=np.logspace(-2.2,.72,200)
    a.plot(r,np.log((1+r)/1.025),color=BLU,lw=1.8,label='Eq. (5)');a.plot(t[1:,0],t[1:,1],'o',ms=5.5,color=RED,mec=K_,mew=.7,label='simulated');a.axhline(0,color=GRY,lw=.9);a.axvline(.025,color=K_,lw=1.1,ls=':');a.set_xscale('log');a.set_xticks([.01,.1,1],['0.01','0.1','1']);a.minorticks_off();a.set_xlabel('Rhythm-to-noise ratio $\\mathit{\\rho}$');a.set_ylabel('Gain $\\mathit{G}$');a.set_title('(a) Gain of a band',loc='left');a.legend(loc='upper left')
    d=pd.read_csv(H+'/scores/rate_density.csv');e.fill_between(d.rate,100*d.mother,color=PUR,alpha=.18);e.plot(d.rate,100*d.mother,color=PUR,lw=1.7,ls='--',label='mother');e.fill_between(d.rate,100*d.fetus,color=RED,alpha=.18);e.plot(d.rate,100*d.fetus,color=RED,lw=1.7,label='fetus');e.axvline(110,color=K_,lw=1.2,ls=':');e.text(108,4.45,'110',ha='right',va='center');e.set_xlim(50,195);e.set_ylim(0,4.9);e.set_yticks([0,2,4]);e.set_xticks([60,100,140,180]);e.set_xlabel('Rate (bpm)');e.set_ylabel('Density (%/bpm)');e.set_title('(b) Rates of both hearts',loc='left');e.text(84,3.55,'mother',color=PUR,ha='center');e.text(147,3.75,'fetus',color=RED,ha='center')
    d=np.linspace(0,40,400);b.plot(d,.7*d,color=K_,lw=1.3,ls='--',label='without limit');q=.7*d/(1+np.exp((d-10)/3));b.fill_between(d,q,color=GRN,alpha=.18);b.plot(d,q,color=GRN,lw=1.8,label='consensus');b.plot([8.295],[3.707],'o',color=RED,ms=6,mec=K_,mew=.7);b.text(13,3.6,'3.71 bpm',color=RED);b.set_ylim(0,7.6);b.set_yticks([0,2,4,6]);b.set_xlim(0,40);b.set_xlabel('Difference |$\\mathit{l}-\\mathit{b}$| (bpm)');b.set_ylabel('Shift (bpm)');b.set_title('(c) Consensus',loc='left');b.legend(loc='upper right');save(f,'fig02')
def fig3():
    f,ax=canvas(W,100,76);P=lambda x,y,w,h,c,fc,t:(card(ax,x,y,w,h,c,fc,1.2,1,1.4,(0,(5,2.5))),txt(ax,x+1.6,y+h-2.4,t,c,ha='left'));A=lambda p,c=K_,**k: arrow(ax,p,c,hl=1.9,hw=.85,**k)
    def plot(x,y,w,h,v,c,lab,lw=1.2): card(ax,x,y,w,h,c,'#FFFFFF');curve(ax,x+.7,y+.8,w-1.4,h-5,v,c,lw);txt(ax,x+w/2,y+h-2.2,lab,c)
    def clock(x,y,c,ang,lab):
        R=4.;ax.add_patch(Circle((x,y),R,fc='#FFFFFF',ec=c,lw=1.8,zorder=4))
        for q in np.arange(0,360,30): u=np.array([np.sin(np.radians(q)),np.cos(np.radians(q))]);k=.78 if q%90==0 else .86;ax.plot([x+R*k*u[0],x+R*.95*u[0]],[y+R*k*u[1],y+R*.95*u[1]],color=c,lw=1.1,zorder=5)
        u=np.array([np.sin(np.radians(ang)),np.cos(np.radians(ang))]);ax.plot([x,x+R*.68*u[0]],[y,y+R*.68*u[1]],color=c,lw=2.2,zorder=6,solid_capstyle='round');ax.add_patch(Circle((x,y),.55,fc=c,ec='none',zorder=7));txt(ax,x,y-R-2.2,lab,c)
    card(ax,0,.5,13,75,K_,F_['y']);txt(ax,6.5,71,'Unlabelled\nsound $\\mathit{x}(\\mathit{t})$',linespacing=1.1)
    for y,k,c,t in((50,('S','f40',99),BLU,'Shiraz'),(28,('B','b48',99),ORA,'Bangalore'),(6,('P','p26_0',99),TEA,'Naples')): card(ax,.8,y-.6,11.4,10.4,c,'#FFFFFF',.9);curve(ax,1.4,y,10.2,9.2,ex[k]['y'][2000:4200],c,.6,(-5.5,5.5));txt(ax,6.5,y+11.6,t,c)
    # M1
    P(18,43,23,32.5,BLU,'#EEF4FC','M1: Band gate');card(ax,20,60.6,19,9.2,BLU,'#FFFFFF');i=inset(ax,20.8,61.2,17.4,5.);u=np.linspace(0,11,500);C=plt.get_cmap('turbo')
    for b in range(10): v=np.exp(-.5*((u-1-b)/.42)**2);i.fill_between(u,v,color=C(.06+.09*b),alpha=.55);i.plot(u,v,color=K_,lw=.6)
    txt(ax,29.5,67.8,'Ten bands',BLU);card(ax,20,45,19,10.6,BLU,'#FFFFFF');bars(ax,21,45.8,17,5.9,BLU);txt(ax,29.5,53.6,'Gain $\\mathit{G}_{b}$',BLU);A([(29.5,60.6),(29.5,55.6)],BLU);A([(13,65.2),(20,65.2)])
    # M2
    P(48.5,43,51.5,32.5,ORA,'#FFF6EC','M2: Two-clock teacher');yu,yl=65,51.2;clock(56,yu,PUR,50,'$\\mathit{\\theta}^{m}$');clock(56,yl,RED,-55,'$\\mathit{\\theta}^{f}$')
    line(ax,[(39,yl),(45.5,yl)],BLU);A([(45.5,yl),(45.5,yu),(52,yu)],BLU);A([(45.5,yl),(52,yl)],BLU);dot(ax,45.5,yl,BLU,.55)
    m,g=z(EM['Y'][100:160,3]),z(E9['Y'][100:160,0]);plot(65,yu-5.9,10,11.6,m,PUR,'$\\mathit{g}^{m}$');plot(65,yl-5.9,10,11.6,g,RED,'$\\mathit{g}^{f}$');A([(60,yu),(65,yu)],PUR);A([(60,yl),(65,yl)],RED)
    node(ax,81.6,yu,'+',ORA,1.6);A([(75,yu),(80,yu)],PUR);A([(81.6,yl),(81.6,yu-1.6)],RED);line(ax,[(75,yl),(81.6,yl)],RED);A([(81.6,yl),(88.2,yl)],RED);dot(ax,81.6,yl,RED,.55);A([(83.2,yu),(88.2,yu)],ORA);plot(88.2,yu-5.9,10.6,11.6,m+g,ORA,'Fit $\\hat{\\mathit{x}}$');plot(88.2,yl-5.9,10.6,11.6,g,RED,'Target $\\mathit{y}^{f}$')
    # M3
    yc=18.;P(18,.5,54,35,PUR,'#F6F2FC','M3: Dual tracks');node(ax,24,yc,'+',PUR,1.7);A([(13,yc),(22.3,yc)]);card(ax,19.3,1.6,9.4,10.4,PUR,'#FFFFFF');curve(ax,20.1,2.,7.8,3.9,EM['y'][0:2200],PUR,.6);txt(ax,24,8.6,'Filtered\n$\\mathit{z}(\\mathit{t})$',PUR,linespacing=1.05);A([(24,12),(24,yc-1.7)],PUR)
    card(ax,30.8,10.8,10.4,14.4,PUR,'#FFFFFF');i=inset(ax,31.5,11.5,9,9.2);M=EM['f'][100:200].T.copy();M=(M-M.min(1,keepdims=True))/np.ptp(M,1,keepdims=True);i.imshow(M,aspect='auto',cmap=LIGHT,origin='lower',vmin=0,vmax=.9);i.add_patch(Rectangle((-.5,1.5),100,8,fc='#EEF1F5',ec='#9AA3AF',hatch='///',lw=.6,zorder=4));i.axhline(1.5,color=BLU,lw=1.6,zorder=5);txt(ax,36,23,'Gate',PUR);A([(36,45),(36,25.2)],BLU);txt(ax,43.4,39.4,'Kept bands',BLU);A([(25.7,yc),(30.8,yc)],PUR);A([(41.2,yc),(46.2,yc)],PUR)
    for k,(hh,c) in enumerate(((13,'#C9B8E8'),(11,'#B49DDE'),(9,'#9C82CF'),(11,'#B49DDE'),(13,'#C9B8E8'))):
        x=46.2+k*1.6;y0=yc-hh/2;b=1.;d=.9;ax.add_patch(Polygon([(x,y0),(x+b,y0),(x+b,y0+hh),(x,y0+hh)],closed=True,fc=c,ec=K_,lw=.7,zorder=5+k));ax.add_patch(Polygon([(x,y0+hh),(x+b,y0+hh),(x+b+d*.6,y0+hh+d),(x+d*.6,y0+hh+d)],closed=True,fc='#EFE9FA',ec=K_,lw=.7,zorder=5+k));ax.add_patch(Polygon([(x+b,y0),(x+b+d*.6,y0+d),(x+b+d*.6,y0+hh+d),(x+b,y0+hh)],closed=True,fc='#7D62B8',ec=K_,lw=.7,zorder=5+k))
    txt(ax,50,7.4,'Dilated\nblocks',PUR,linespacing=1.1);line(ax,[(54.1,yc),(55.6,yc)],PUR);A([(55.6,yc),(55.6,25.6),(60.6,25.6)],RED);A([(55.6,yc),(55.6,8.6),(60.6,8.6)],PUR);dot(ax,55.6,yc,PUR,.5)
    plot(60.6,19.8,10.2,11.6,z(EM['Y'][100:180,0]),RED,'$\\hat{\\mathit{y}}^{f}$');plot(60.6,2.8,10.2,11.6,z(EM['Y'][100:180,3]),PUR,'$\\hat{\\mathit{y}}^{m}$')
    card(ax,59.7,37.1,12,4.2,RED,F_['r'],1.2,6);txt(ax,65.7,39.2,'Loss',RED);A([(65.7,31.4),(65.7,37.1)],RED);A([(93.5,45.3),(93.5,39.2),(71.7,39.2)],RED);A([(59.7,39.2),(50.4,39.2),(50.4,26.2)],RED,ls=(0,(4,2)))
    # M4
    P(77,.5,23,35,GRN,'#EFFAF1','M4: Rate and owner');card(ax,80,21.4,18,10,GRN,'#FFFFFF');s=MD['M']['Ours'];s=(s-np.median(s,1,keepdims=True)).clip(0);s=s[(s.max(1)/(s.mean(1)+1e-9)).argmax()];s=s/s.max();i=curve(ax,80.8,22,16.4,5.8,s,GRN,1.4);i.plot([s.argmax()],[s.max()],'o',color=RED,ms=5,mec=K_,mew=.6);i.set_ylim(-.05,1.2);txt(ax,89,29.2,'Score $\\mathit{S}(\\mathit{r})$',GRN)
    A([(70.8,27.4),(80,27.4)],RED);A([(70.8,8.6),(74.3,8.6),(74.3,23.4),(80,23.4)],PUR)
    ax.add_patch(Polygon([(89,16.6),(98,13.2),(89,9.8),(80,13.2)],closed=True,fc=F_['g'],ec=GRN,lw=1.2,zorder=3));txt(ax,89,13.2,'Owner',GRN);A([(89,21.4),(89,16.6)],GRN);A([(89,9.8),(89,5.8)],GRN);card(ax,80,1.2,18,4.6,RED,'#FFFFFF',1.2,3);pulse(ax,84.3,3.5,5.4,3.3,RED,3);txt(ax,92.4,3.5,'Rate $\\mathit{b}(\\mathit{t})$',RED);save(f,'fig03')
if __name__=='__main__': fig1();fig2();fig3()
