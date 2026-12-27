"""Example signals of the figures with the networks of the final method. usage: figdata18.py CACHE PROJECT"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import score18 as s8;from score18 import *
PK=sys.argv[2];f=PK+'/scores/figure_data.pkl';F=pickle.load(open(PK+'/scores_v1/figure_data.pkl','rb'));G=pickle.load(open(PK+'/scores_v1/map_data.pkl','rb'))
def six(fe,i): j=fold(i);return own16.six([net('D18',s,j) for s in S5],cut(fe,gt.KEEP[gt.site(i)]))
for (h,i,l),e in F['ex'].items():
    Y=six(e['f'],i);st,A,M,n=own16.maps(Y);e.update(Y=Y,F=A,M=M,st=st,rate=own16.answer(Y));print(h,i,l,'error',np.nanmean(np.abs(e['rate'][:len(e['truth'])]-e['truth'])).round(2))
st=np.arange(0,len(G['fy'])-499,50);Y=six(G['fy'],G['i']);sf=lambda V:np.asarray(fetal_fast(((V-V.mean(0))/V.std()).astype(float),None,st)[0]);G['M']['Ours']=sf(Y[:,:3]);G['M']['maternal']=sf(Y[:,3:]);G['Y']=Y;G['Yc']=six(G['fx'],G['i'])
o={i:o for i,r,o in P('R1/s18_far.pkl')}[G['i']];k=next(q for q in o if str(q[0])==str(G['d']) and q[1]==-5);b=o[k][0]['rate'];G['err']['Ours']=float(np.nanmean(np.abs(np.asarray(b[:9],float)-G['ref'])));print('map example',G['i'],G['err'])
if os.path.exists(R1+'sens18.pkl'):
    R=pickle.load(open(R1+'sens18.pkl','rb'));sel=P('bmix_sel.pkl');pt=P('D13/p_test.pkl')[0]
    def ans(m,sd,tau,lone): s,A,M,n=m;y,_=own16.follow(A.astype('f4'),s,n,90,sd=sd,pr=.1);_,hf=own16.follow(A.astype('f4'),s,n,84);q,hm=own16.follow(M.astype('f4'),s,n,56);return q if np.median(hf)<tau and np.median(hm)>=1 and np.median(q)>=lone else y
    def score(sd=16.,tau=.5,lone=110.):
        E={'e':{},'f':{},'h':{}}
        for g,i,r,c in R:
            if g=='e':
                r=np.asarray(r,float);u=r>=110
                if u.any():
                    w=i[0]
                    for v in c.values(): y=sc.pad(ans(v,sd,tau,lone));E['e'].setdefault(W14[i],[]).append(np.nanmean(np.abs(y[:len(r)]-r)[u[:9]]))
            else:
                t=CT[i] if g=='f' else np.asarray((sel if g=='b' else pt)[i][1],float);d=E['f' if g=='f' else 'h'].setdefault(ev.wom(i) if g=='f' else i,[])
                for v in c.values(): y=np.asarray(ans(v,sd,tau,lone),float);n=min(len(y),len(t));d.append(np.nanmean(np.abs(y[:n]-t[:n])))
        return tuple(float(np.mean([np.nanmean(v) for v in E[k].values()])) for k in 'efh')
    EX=P('W14/ephno_x.pkl')[0];W14={k:v[0] for k,v in EX.items()}
    F['sens']={'sd':[(v,*score(sd=v)) for v in (8,11,14,16,18,22,30)],'tau':[(v,*score(tau=v)) for v in (0,.1,.2,.3,.5,.8,1.2)],'lone':[(v,*score(lone=v)) for v in (95,100,105,110,115,120,130)]};print({k:[tuple(np.round(q,2)) for q in v] for k,v in F['sens'].items()})
if os.path.exists(R1+'s18_exdev.pkl'):
    EX=P('W14/ephno_x.pkl')[0];r=[]
    for k,q,t,b in pickle.load(open(R1+'s18_exdev.pkl','rb')):
        t=np.asarray(t,float);n=min(len(t),len(b['fr']))
        for w in range(n): r.append((EX[q][0],t[w],abs(b['fr'][w]-t[w])<=5,abs(b['m'][w]-t[w])<=5))
    r=pd.DataFrame(r,columns=['p','t','f','m']).dropna();T=[]
    for lo,hi in ((95,110),(110,120),(120,140),(140,160),(160,180)):
        g=r[(r.t>=lo)&(r.t<hi)].groupby('p')[['f','m']].mean()*100;v=g.to_numpy();ix=np.random.default_rng(0).integers(len(v),size=(5000,len(v)));B=v[ix].mean(1);T.append((lo,hi,len(v),*v.mean(0),*np.quantile(B[:,0],[.025,.975]),*np.quantile(B[:,1],[.025,.975])))
    F['tracks']=pd.DataFrame(T,columns=F['tracks'].columns);print(F['tracks'].round(1).to_string())
pickle.dump(F,open(f,'wb'));pickle.dump(G,open(PK+'/scores/map_data.pkl','wb'))
