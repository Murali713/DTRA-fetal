"""Figures 1-3: approaches, analysis and overview of DTRA. All curves are taken from the recordings and the network output."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
FD=pickle.load(open(H+'/scores/figure_data.pkl','rb'));MD=pickle.load(open(H+'/scores/map_data.pkl','rb'));ex=FD['ex'];E9,EM=ex[('B','b48',99)],ex[('B','b48',-10)];z=lambda v:(v-v.mean())/v.std();G=FD['G']['B'];K_='#111111'
LIGHT=matplotlib.colors.LinearSegmentedColormap.from_list('l',['#FFFFFF','#E3DBF3','#9C82CF','#5B2F9B'])
def card(ax,x,y,w,h,c,fc,lw=1.2,z_=3,r=1.1,ls='-'): ax.add_patch(FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r},rounding_size={r}',fc=fc,ec=c,lw=lw,zorder=z_,ls=ls,mutation_aspect=1))
def heart(ax,x,y,s,c):
    t=np.linspace(0,2*np.pi,80);ax.add_patch(Polygon(np.c_[x+s*16*np.sin(t)**3/17,y+s*(13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t)+2)/17],closed=True,fc=c,ec=K_,lw=.7,zorder=8))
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
    heart(ax,82.2,y+h/2,2.6,PUR);txt(ax,92,y+h/2,'Maternal\nrate',PUR,linespacing=1.1)
    y=22;row(y,'(b) Label-trained network',ORA,F_['o'],('Sound and CTG','Network','New hospital',''));sig(1,y+6,16,5,('S','f40',99),K_);cg=pd.read_csv(H+'/scores/shiraz_windows.csv.gz');cg=cg[(cg.recording=='f40')&(cg.level.astype(str)==str(cg.level.iloc[0]))].sort_values('window').ctg.to_numpy();i=curve(ax,1.3,y+1,15.4,4.6,cg,RED,1.3);i.grid(True,color='#E3B7B2',lw=.4);i.set_xticks(range(len(cg)));i.set_yticks(np.linspace(cg.min(),cg.max(),4));i.tick_params(length=0,labelleft=False,labelbottom=False)
    net(ax,27.5,y+1,14,9.6,ORA,cols=(BLU,ORA,ORA,RED));sig(52,y+.8,18,9.5,('B','b48',99),TEA);heart(ax,82.2,y+h/2,2.6,'#9A9A9A');txt(ax,92,y+h/2,'Network\nnot adapted',RED,linespacing=1.1)
    y=.5;row(y,'(c) Proposed method (DTRA)',GRN,F_['g'],('Loud mother','Band gain','Two tracks',''));sig(1,y+.8,16,9.5,('B','b48',-10),K_);bars(ax,25.7,y+1,17.6,9.6,GRN);curve(ax,52,y+5.7,18,5.,z(EM['Y'][100:250,0]),RED,1.2);curve(ax,52,y+.7,18,4.8,z(EM['Y'][100:250,3]),PUR,1.2)
    heart(ax,81,y+10,1.9,RED);txt(ax,91.3,y+10,'Fetal rate',RED);heart(ax,81,y+4,1.9,PUR);txt(ax,91.3,y+4,'Maternal rate',PUR);save(f,'fig01')
def fig2():
    f,(a,b)=plt.subplots(1,2,figsize=(6.85,2.05),gridspec_kw=dict(wspace=.24));t=FD['TH1'];r=np.logspace(-2.2,.72,200)
    a.plot(r,np.log((1+r)/1.025),color=BLU,lw=1.8,label='Eq. (5)');a.plot(t[1:,0],t[1:,1],'o',ms=5.5,color=RED,mec=K_,mew=.7,label='simulated');a.axhline(0,color=GRY,lw=.9);a.axvline(.025,color=K_,lw=1.1,ls=':');a.set_xscale('log');a.set_xticks([.01,.1,1],['0.01','0.1','1']);a.minorticks_off();a.set_xlabel('Rhythm-to-noise ratio $\\mathit{\\rho}$');a.set_ylabel('Gain $\\mathit{G}$');a.set_title('(a) Gain of a band',loc='left');a.legend(loc='upper left')
    d=np.linspace(0,40,400);b.plot(d,.7*d,color=K_,lw=1.3,ls='--',label='without gate');q=.7*d/(1+np.exp((d-10)/3));b.fill_between(d,q,color=GRN,alpha=.18);b.plot(d,q,color=GRN,lw=1.8,label='consensus');b.plot([8.295],[3.707],'o',color=RED,ms=6,mec=K_,mew=.7);b.text(11.5,3.75,'3.71 bpm',color=RED);b.set_ylim(0,6.4);b.set_yticks([0,2,4,6]);b.set_xlim(0,40);b.set_xlabel('Difference |$\\mathit{l}-\\mathit{b}$| (bpm)');b.set_ylabel('Shift (bpm)');b.set_title('(b) Consensus',loc='left');b.legend(loc='upper right');save(f,'fig02')
def fig3():
    f,ax=canvas(W,100,72);P=lambda x,y,w,h,c,fc,t:(card(ax,x,y,w,h,c,fc,1.2,1,1.4,(0,(5,2.5))),txt(ax,x+1.6,y+h-2.4,t,c,ha='left'))
    def plot(x,y,w,h,v,c,lab,lw=1.2): card(ax,x,y,w,h,c,'#FFFFFF');curve(ax,x+.7,y+.8,w-1.4,h-5,v,c,lw);txt(ax,x+w/2,y+h-2.2,lab,c)
    def clock(x,y,c,ang,lab):
        R=4.3;ax.add_patch(Circle((x,y),R,fc='#FFFFFF',ec=c,lw=1.8,zorder=4))
        for q in np.arange(0,360,30): u=np.array([np.sin(np.radians(q)),np.cos(np.radians(q))]);k=.78 if q%90==0 else .86;ax.plot([x+R*k*u[0],x+R*.95*u[0]],[y+R*k*u[1],y+R*.95*u[1]],color=c,lw=1.1,zorder=5)
        u=np.array([np.sin(np.radians(ang)),np.cos(np.radians(ang))]);ax.plot([x,x+R*.68*u[0]],[y,y+R*.68*u[1]],color=c,lw=2.2,zorder=6,solid_capstyle='round');ax.add_patch(Circle((x,y),.55,fc=c,ec='none',zorder=7));txt(ax,x,y-R-2.2,lab,c)
    card(ax,0,.5,14.5,71,K_,F_['y']);txt(ax,7.25,67,'Unlabelled\nsound $\\mathit{x}(\\mathit{t})$',linespacing=1.1)
    for y,k,c,t in((47,('S','f40',99),BLU,'Shiraz'),(26,('B','b48',99),ORA,'Bangalore'),(5,('P','p26_0',99),TEA,'Naples')): card(ax,1,y-.6,12.5,10.4,c,'#FFFFFF',.9);curve(ax,1.7,y,11.1,9.2,ex[k]['y'][2000:4200],c,.6,(-5.5,5.5));txt(ax,7.25,y+11.6,t,c)
    # M1
    P(19,39,27,32.5,BLU,'#EEF4FC','M1: Band selection');card(ax,21,55.8,23,9.4,BLU,'#FFFFFF');i=inset(ax,21.9,56.4,21.2,5.2);u=np.linspace(0,11,500);C=plt.get_cmap('turbo')
    for b in range(10): v=np.exp(-.5*((u-1-b)/.42)**2);i.fill_between(u,v,color=C(.06+.09*b),alpha=.55);i.plot(u,v,color=K_,lw=.6)
    txt(ax,32.5,63.2,'Ten bands',BLU);card(ax,21,41,23,11.6,BLU,'#FFFFFF');bars(ax,22,41.8,21,6.9,BLU);txt(ax,32.5,50.5,'Gain $\\mathit{G}_{b}$',BLU);arrow(ax,[(32.5,55.8),(32.5,52.6)],BLU,hl=1.8,hw=.75);arrow(ax,[(14.5,60.5),(21,60.5)],hl=2,hw=.8)
    # M2
    P(51,39,49,32.5,ORA,'#FFF6EC','M2: Two-clock teacher');clock(59.5,61.2,PUR,50,'$\\mathit{\\theta}^{m}$');clock(59.5,47.2,RED,-55,'$\\mathit{\\theta}^{f}$')
    line(ax,[(44,47.2),(48.5,47.2)],BLU);arrow(ax,[(48.5,47.2),(48.5,61.2),(55.2,61.2)],BLU,hl=2,hw=.8);arrow(ax,[(48.5,47.2),(55.2,47.2)],BLU,hl=2,hw=.8);dot(ax,48.5,47.2,BLU,.5)
    m,g=z(EM['Y'][100:160,3]),z(E9['Y'][100:160,0]);plot(68,55.2,12,11.8,m,PUR,'$\\mathit{g}^{m}$');plot(68,41.2,12,11.8,g,RED,'$\\mathit{g}^{f}$')
    arrow(ax,[(63.8,61.2),(68,61.2)],PUR,hl=1.8,hw=.75);arrow(ax,[(63.8,47.2),(68,47.2)],RED,hl=1.8,hw=.75);node(ax,83.6,61.2,'+',ORA,1.6);arrow(ax,[(80,61.2),(82,61.2)],PUR,hl=1.3,hw=.7);arrow(ax,[(83.6,47.2),(83.6,59.6)],RED,hl=1.8,hw=.75);dot(ax,83.6,47.2,RED,.5);line(ax,[(80,47.2),(83.6,47.2)],RED);arrow(ax,[(85.2,61.2),(87.4,61.2)],ORA,hl=1.4,hw=.7);arrow(ax,[(83.6,47.2),(87.4,47.2)],RED,hl=1.8,hw=.75)
    plot(87.4,55.2,11.4,11.8,m+g,ORA,'Fit $\\hat{\\mathit{x}}$');plot(87.4,41.2,11.4,11.8,g,RED,'Target $\\mathit{y}^{f}$')
    # M3
    P(19,.5,53,32,PUR,'#F6F2FC','M3: Dual-track network');node(ax,23.6,19,'+',PUR,1.7);arrow(ax,[(14.5,19),(21.9,19)],hl=2,hw=.8);card(ax,20.2,3,10,9.6,PUR,'#FFFFFF');curve(ax,20.9,3.5,8.6,5.2,EM['y'][0:2200],PUR,.6);txt(ax,25.2,10.4,'$\\mathit{z}(\\mathit{t})$',PUR);arrow(ax,[(23.6,12.6),(23.6,17.3)],PUR,hl=1.8,hw=.75)
    card(ax,32.5,12.5,12,14.8,PUR,'#FFFFFF');i=inset(ax,33.3,13.2,10.4,9.4);M=EM['f'][100:200].T.copy();M=(M-M.min(1,keepdims=True))/np.ptp(M,1,keepdims=True);M[2:4]=np.random.default_rng(1).uniform(.35,.6,M[2:4].shape);i.imshow(M,aspect='auto',cmap=LIGHT,origin='lower',vmin=0,vmax=.9);[i.axhline(q,color=RED,lw=1.2) for q in(1.5,3.5)];txt(ax,38.5,25,'Bands',PUR);arrow(ax,[(25.3,19),(32.5,19)],PUR,hl=2,hw=.8)
    for k,(hh,c) in enumerate(((13,'#C9B8E8'),(11,'#B49DDE'),(9,'#9C82CF'),(11,'#B49DDE'),(13,'#C9B8E8'))):
        x=47.8+k*1.75;y0=19-hh/2;d=.9;ax.add_patch(Polygon([(x,y0),(x+1.05,y0),(x+1.05,y0+hh),(x,y0+hh)],closed=True,fc=c,ec=K_,lw=.7,zorder=5+k));ax.add_patch(Polygon([(x,y0+hh),(x+1.05,y0+hh),(x+1.05+d*.6,y0+hh+d),(x+d*.6,y0+hh+d)],closed=True,fc='#EFE9FA',ec=K_,lw=.7,zorder=5+k));ax.add_patch(Polygon([(x+1.05,y0),(x+1.05+d*.6,y0+d),(x+1.05+d*.6,y0+hh+d),(x+1.05,y0+hh)],closed=True,fc='#7D62B8',ec=K_,lw=.7,zorder=5+k))
    txt(ax,52,8.8,'Dilated\nblocks',PUR,linespacing=1.1);arrow(ax,[(44.5,19),(47.8,19)],PUR,hl=1.8,hw=.75)
    line(ax,[(56.4,19),(57.8,19)],PUR);arrow(ax,[(57.8,19),(57.8,23.2),(60,23.2)],RED,hl=1.5,hw=.7);arrow(ax,[(57.8,19),(57.8,8),(60,8)],PUR,hl=1.5,hw=.7);dot(ax,57.8,19,PUR,.45)
    plot(60,17.6,11,11.8,z(EM['Y'][100:180,0]),RED,'$\\hat{\\mathit{y}}^{f}$');plot(60,2.6,11,11.8,z(EM['Y'][100:180,3]),PUR,'$\\hat{\\mathit{y}}^{m}$')
    card(ax,59.5,33.9,12,4.2,RED,F_['r'],1.2,6);txt(ax,65.5,36,'Loss',RED);arrow(ax,[(65.5,29.4),(65.5,33.9)],RED,hl=1.8,hw=.75);arrow(ax,[(93.1,41.2),(93.1,36),(71.5,36)],RED,hl=2,hw=.8);arrow(ax,[(59.5,36),(52,36),(52,27)],RED,ls=(0,(4,2)),hl=2,hw=.8,lw=1.2)
    # M4
    P(76,.5,24,32,GRN,'#EFFAF1','M4: Rate and owner');card(ax,79.5,17.2,18.5,11,GRN,'#FFFFFF');s=MD['M']['Ours'];s=(s-np.median(s,1,keepdims=True)).clip(0);s=s[(s.max(1)/(s.mean(1)+1e-9)).argmax()];s=s/s.max();i=curve(ax,80.3,17.8,16.9,6.8,s,GRN,1.4);i.plot([s.argmax()],[s.max()],'o',color=RED,ms=5,mec=K_,mew=.6);i.set_ylim(-.05,1.2);txt(ax,88.7,26,'Score $\\mathit{S}(\\mathit{r})$',GRN)
    arrow(ax,[(71,23.2),(79.5,23.2)],RED,hl=2,hw=.8);arrow(ax,[(71,8),(74,8),(74,19.2),(79.5,19.2)],PUR,hl=2,hw=.8)
    ax.add_patch(Polygon([(88.7,15.2),(98,11.6),(88.7,8),(79.4,11.6)],closed=True,fc=F_['g'],ec=GRN,lw=1.2,zorder=3));txt(ax,88.7,11.6,'Owner',GRN);arrow(ax,[(88.7,17.2),(88.7,15.2)],GRN,hl=1.3,hw=.7);arrow(ax,[(88.7,8),(88.7,6.2)],GRN,hl=1.3,hw=.7);card(ax,79.5,1.6,18.5,4.6,RED,'#FFFFFF',1.2,3);heart(ax,82.8,3.9,1.35,RED);txt(ax,91,3.9,'Rate $\\mathit{b}(\\mathit{t})$',RED);save(f,'fig03')
if __name__=='__main__': fig1();fig2();fig3()
