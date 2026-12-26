import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import own16,pickle,multiprocessing as mp;C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def go(a): return a[0],own16.maps(a[1])
if __name__=='__main__':
    A=pickle.load(open(C+'/W14/two_ecg1.pkl','rb'));B=pickle.load(open(C+'/W14/two_hosp.pkl','rb'))
    with mp.Pool(2) as p:
        b=dict(p.imap_unordered(go,[(k,Y) for k,(j,Y) in B.items()],chunksize=4));pickle.dump(b,open(C+'/W14/maps_hosp.pkl','wb'));print('hosp',flush=True)
        a=dict(p.imap_unordered(go,[((q,c),Y) for q,(r,o) in A.items() for c,Y in o.items()],chunksize=4));pickle.dump(a,open(C+'/W14/maps_ecg1.pkl','wb'));print('ecg',flush=True)
