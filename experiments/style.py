"""Common look of all figures: bold serif type, saturated colours, thick lines, boxed legends."""
import os,sys,pickle,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Circle,Polygon,Rectangle,Wedge
from matplotlib.gridspec import GridSpec
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));sys.path.insert(0,os.path.join(H,'experiments'))
RED,BLU,ORA,GRN,PUR,TEA,GRY,BRO,MAG,GOL,SKY,OLI='#C8231C','#1F4E9E','#C85F00','#1B7F3A','#5B2F9B','#00756F','#4D4D4D','#7A4B12','#B0267A','#B8860B','#2C82C9','#6B7A12'
F_={'y':'#FFF5D9','b':'#D9E6F7','o':'#FDE5CC','g':'#DAF0DF','p':'#E6DEF4','r':'#FBD9D3','w':'#FFFFFF'}
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Nimbus Roman','DejaVu Serif'],'mathtext.fontset':'custom','mathtext.rm':'Liberation Serif:bold','mathtext.it':'Liberation Serif:bold:italic','mathtext.bf':'Liberation Serif:bold','font.weight':'bold','font.size':10,'axes.titlesize':10,'axes.titleweight':'bold','axes.labelsize':10,'axes.labelweight':'bold','xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.linewidth':1.1,'xtick.major.width':1.,'ytick.major.width':1.,'xtick.major.size':3,'ytick.major.size':3,'xtick.direction':'in','ytick.direction':'in','lines.linewidth':1.6,'legend.frameon':True,'legend.fancybox':False,'legend.edgecolor':'black','legend.framealpha':1.,'legend.borderpad':.3,'legend.handlelength':1.7,'legend.handletextpad':.5,'legend.columnspacing':1.,'pdf.fonttype':42,'savefig.dpi':300,'axes.titlepad':4,'axes.labelpad':2.5})
OUT=sys.argv[1] if len(sys.argv)>1 else H+'/results/figures'
def save(f,n): check(f,n);os.makedirs(OUT,exist_ok=True);[l.set_linewidth(1.) for q in f.legends for l in [q.get_frame()]];f.savefig(f'{OUT}/{n}.pdf',bbox_inches='tight',pad_inches=.03);f.savefig(f'{OUT}/{n}.png',bbox_inches='tight',pad_inches=.03,dpi=200);plt.close(f);print(n,flush=True)
W=6.85
def canvas(w,X,Y): f=plt.figure(figsize=(w,w*Y/X));a=f.add_axes([0,0,1,1]);a.set_xlim(-.3,X+.3);a.set_ylim(-.3,Y+.3);a.set_aspect('equal');a.axis('off');return f,a
def box(ax,x,y,w,h,fc,ec,lw=1.1,ls='-',z=2): ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,ls=ls,zorder=z,joinstyle='miter'))
def arrow(ax,p,c='#111111',lw=1.2,z=5,hl=1.7,hw=.62,ls='-'):
    """Straight segments and one solid triangle. The line ends inside the triangle and starts on the border of the source block."""
    p=np.asarray(p,float);d=p[-1]-p[-2];u=d/np.hypot(*d);b=p[-1]-u*hl;n=np.array([-u[1],u[0]]);q=np.vstack([p[:-1],b+u*.3]);ax.plot(q[:,0],q[:,1],color=c,lw=lw,zorder=z,solid_joinstyle='miter',solid_capstyle='butt',dash_capstyle='butt',ls=ls);ax.add_patch(Polygon([p[-1],b+n*hw,b-n*hw],closed=True,fc=c,ec=c,lw=.2,zorder=z+1))
def line(ax,p,c='#111111',lw=1.2,z=5): p=np.asarray(p,float);ax.plot(p[:,0],p[:,1],color=c,lw=lw,zorder=z,solid_joinstyle='miter',solid_capstyle='butt')
def dot(ax,x,y,c,r=.42): ax.add_patch(Circle((x,y),r,fc=c,ec='none',zorder=7))
def node(ax,x,y,t,c,r=1.75): ax.add_patch(Circle((x,y),r,fc='white',ec=c,lw=1.2,zorder=6));txt(ax,x,y,t,c)
def inset(ax,x,y,w,h): a=ax.inset_axes([x,y,w,h],transform=ax.transData,zorder=6);a.set_xticks([]);a.set_yticks([]);a.patch.set_alpha(0);[s.set_visible(False) for s in a.spines.values()];return a
def txt(ax,x,y,t,c='#111111',fs=10,**k): k={'ha':'center','va':'center','zorder':8,**k};return ax.text(x,y,t,color=c,fontsize=max(fs,10),fontweight='bold',**k)
def check(f,n):
    """Lists texts below 10 pt, texts that are not bold and pairs of texts whose boxes overlap."""
    f.canvas.draw();r=f.canvas.get_renderer();B=[];TK=set()
    for a in f.axes:
        for ax_ in (a.xaxis,a.yaxis):
            lo,hi=sorted(ax_.get_view_interval())
            for tk in ax_.get_major_ticks()+ax_.get_minor_ticks():
                if not (lo-1e-9<=tk.get_loc()<=hi+1e-9) or not a.axison: TK|={tk.label1,tk.label2}
                else: TK|={l for l,v in((tk.label1,tk.label1On if hasattr(tk,'label1On') else tk.label1.get_visible()),(tk.label2,tk.label2.get_visible())) if not v}
    for t in f.findobj(matplotlib.text.Text):
        if t in TK or not t.get_visible() or not t.get_text().strip(): continue
        B.append((t.get_text().replace('\n','|')[:28],t.get_window_extent(r),t.get_fontsize(),t.get_fontweight()))
    small=[(a,c) for a,b,c,d in B if c<9.99];thin=[a for a,b,c,d in B if d not in('bold',700)];ov=[]
    for i in range(len(B)):
        for j in range(i):
            p,q=B[i][1],B[j][1];dx=min(p.x1,q.x1)-max(p.x0,q.x0);dy=min(p.y1,q.y1)-max(p.y0,q.y0)
            if dx>1.5 and dy>2.5: ov.append((B[j][0],B[i][0]))
    print(n,'| small',small[:6],'| not bold',thin[:6],'| overlap',ov[:12],flush=True)
