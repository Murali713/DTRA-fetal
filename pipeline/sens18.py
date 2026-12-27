"""Maps of both tracks of the final networks on development data and the first tests, for the sensitivity of module M4. Exercise: 86 development segments, original and one donor at four levels."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import score18 as s8;from score18 import *
def ex(a):
    q,x,r,ds,j=a[:5];o={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds[:1] for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{q}|{d}|ecg',s)).astype('f4');st,F_,M,n=own16.maps(own16.six([net('E18',z,j) for z in S5],cut(bank.f10(y),gt.KEEP['E'])));o[(d,s)]=(st,F_.astype('f2'),M.astype('f2'),n)
    return 'e',q,r,o
def ho(a):
    i,F=a;j=fold(i);o={}
    for s,f in F.items(): st,F_,M,n=own16.maps(own16.six([net('D18',z,j) for z in S5],cut(f,gt.KEEP[gt.site(i)])));o[s]=(st,F_.astype('f2'),M.astype('f2'),n)
    return i[0],i,None,o
if __name__=='__main__':
    t=time.time();A=group(P('dev_f10.pkl'));B=group(P('bmix2_f10.pkl'));B.update(group(P('D13/p_test.pkl')[2]));J=jobs('exdev')[1]
    with mp.get_context('fork').Pool(2) as p: R=list(p.imap_unordered(ho,list(A.items())+list(B.items())))+list(p.imap_unordered(ex,J))
    pickle.dump(R,open(R1+'sens18.pkl','wb'));print('saved',len(R),round(time.time()-t),flush=True)
