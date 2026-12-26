"""Shiraz, five levels, per woman: folding in 25-200 Hz, all bands and the band chosen per recording; plus rate-time maps of every method for one stretch."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import complete as cp;from complete import *
def one(a):
    q,f=a;m=len(f)//500;st,S=c1.perb(f);fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),st,m,*RM[k][1])
    return q,{'Folding 25-200 Hz':fx(slice(0,5),'fixed 25-200'),'Folding all bands':fx(slice(0,10),'all bands'),'Folding, band chosen per recording':sc.own_band(S,st,m),'Folding 140-350 Hz':fx(slice(4,8),'fixed 140-350')}
if __name__=='__main__':
    X={**P('dev_f10.pkl'),**P('test_f10.pkl')};J=[((i,s),X[(i,s)]) for i in allid for s in ev.SN if (i,s) in X];print(len(J),len(allid)*5,flush=True)
    with mp.get_context('fork').Pool(1) as p: R=dict(p.imap_unordered(one,J))
    o={}
    for k in ('Folding 25-200 Hz','Folding all bands','Folding, band chosen per recording','Folding 140-350 Hz'): o[k]=ev.women({q:v[k] for q,v in R.items()},CT,allid);print(k,o[k].mean(0).round(2),o[k].mean().round(2),flush=True)
    o['women']=np.unique([ev.wom(i) for i in allid]);pickle.dump(o,open(C+'/CF/shiraz_fill.pkl','wb'))
