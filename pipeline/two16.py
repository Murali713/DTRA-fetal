"""Both beat tracks of the network (fetus: channels 0-2, mother: 3-5), averaged over five seeds, for the first ECG test's pieces and the 600 hospital test sounds."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import score15 as q15,design15 as d15,design13 as d13;from score15 import *;from scipy.io import wavfile
def six(nets,f):
    x=torch.tensor(np.asarray(f,'f4')).T[None]
    with torch.no_grad(): return np.mean([n(x)[0].T.numpy() for n in nets],0).astype('f4')
def a_ecg(a):
    q,x,r,ds,j=a;o={};N=[net(f'{C}/W14/fnet_{s}_{j}.pt') for s in range(5)]
    for d,n,s in [(None,None,99)]+[(d,n,s) for d,n in ds for s in LV]:
        y=x if d is None else mix(x,n,s,seed(f'{q}|{d}|ecg',s)).astype('f4');o[(d,s)]=six(N,bank.f10(y))
    return q,r,o
FO=d13.folds13()
def a_hosp(a):
    f,k=a;i=k[1];hit=[j for j in range(5) if d13.W(i) in FO[j]];j=hit[0] if hit else 9;fs,y=wavfile.read(os.environ.get('FHR_EXT','ext')+'/testwav/'+f+'.wav');y=y.astype('f4');return k,j,six([net(f'{C}/D13/net_{s}_{j}.pt') for s in range(5)],bank.f10((y-y.mean())/(y.std()+1e-9)))
if __name__=='__main__':
    EP=P('W14/ephno.pkl');EX,_=P('W14/ephno_x.pkl');per=sorted({v[0] for v in EX.values()});FE_=d15.foldsE();N=P('lib/test.pkl')['N'];ks=list({ev.wom(z):z for z in sorted(N)}.values());J=[]
    for k in P('W14/score_ecg.pkl'):
        j=next(j for j in range(5) if ('E',per.index(EX[k][0])) in FE_[j]);y=EP[k[0]][1][k[1]*10000:(k[1]+9)*10000];x=((y-y.mean())/(y.std()+1e-9)).astype('f4');g=np.random.default_rng(seed(str(k),'ecg')).choice(len(ks),3,replace=False);J.append((k,x,np.asarray(EX[k][1],float),[(ks[z],N[ks[z]]) for z in g],j))
    with mp.get_context('fork').Pool(2) as p:
        A={q:(r,o) for q,r,o in p.imap_unordered(a_ecg,J)};pickle.dump(A,open(C+'/W14/two_ecg1.pkl','wb'));print('ecg',len(A),flush=True)
        B={k:(j,o) for k,j,o in p.imap_unordered(a_hosp,list(pickle.load(open(os.environ.get('FHR_EXT','ext')+'/testwav_index.pkl','rb')).items()),chunksize=4)};pickle.dump(B,open(C+'/W14/two_hosp.pkl','wb'));print('hospital',len(B),flush=True)
