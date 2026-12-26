"""Adult exercise heart sound with exact ECG beat truth. Rules: frozen_protocol_final16.json. Scored once."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import own16,cyc23,torch,listen as ls,bank,score13 as sc,fhrlib as FH,comp as CP,cnn as K_,hac48,design15 as d15,multiprocessing as mp,time;from score5 import *;from fhrlib import mix,seed
torch.set_num_threads(1);LV=(5,0,-5,-10);NET={}
def net(p,rate=False):
    if p not in NET: n=ls.Listen(att=False,rate=rate);n.load_state_dict(torch.load(p));n.eval();NET[p]=n
    return NET[p]
def cn_(k):
    if ('c',k) not in NET: d=K_.Net();d.load_state_dict(torch.load(f'{C}/final/segcnn_{k}.pt'));d.eval();NET['c',k]=d
    return NET['c',k]
def one(a):
    q,x,r,ds,j=a;res={}
    for d,N,s in [(None,None,99)]+[(d,N,s) for d,N in ds for s in LV]:
        y=x if d is None else mix(x,N,s,seed(f'{q}|{d}|ecg3',s)).astype('f4');f=bank.f10(y);m=len(f)//500;st=sc.st5(len(f));S=np.asarray(fetal_fast(f.astype(float),None,st,perband=True)[0]);cu={**FH.curves(y),**CP.comps(y)};fx=lambda sl,k:mich.dec(S[:,:,sl].sum(-1),st,m,*RM[k][1])
        env=lambda t:np.mean([ls.runL(net(t.format(s_)),f).astype('f4') for s_ in range(5)],0);c=ev.smo(np.mean([K_.predict((cn_(k),139.),y) for k in range(5)],0),.25);h,cov=hac48.rate10(y)
        Y6=own16.six([net(f'{C}/W14/fnet_{s_}_{j}.pt') for s_ in range(5)],f);e={'Ours':own16.answer(Y6),'Ours, earlier answer step':beat(Y6[:,:3]),'Ours, not adapted':beat(env(f'{C}/D13/net_{{}}_9.pt')),'Folding 25-200 Hz':fx(slice(0,5),'fixed 25-200'),'Folding all bands':fx(slice(0,10),'all bands'),'Folding, told the band':np.interp((np.arange(m)+.5)*500,st+250,FRg[vit(S[:,:,:4].sum(-1)*2,FRg,3,ev.prior(.3))[0]]),'Folding, band chosen per recording':sc.own_band(S,st,m),'Label-trained network':np.mean([ls.runL(net(f'{C}/Lf/twin_{k}.pt',True),f) for k in range(5)],0),'CNN-BiLSTM':c,'Filter selection (2024)':h,'Cyclic with validation (2023)':cyc23.rate10(y,1000,(20,200),4)[0],**{k:ev.classic(k,cu) for k in ev.CLASSIC},'Always 139':np.full(9,139.)}
        res[(d,s)]=({k:sc.pad(v) for k,v in e.items()},cov)
    return q,r,res
def main():
    EP=P('W14/ephno.pkl');EX,_=P('W14/ephno_x.pkl');per=sorted({v[0] for v in EX.values()});FO=d15.foldsE();N=P('lib/test.pkl')['N'];ks=list({ev.wom(z):z for z in sorted(N)}.values());J=[]
    used=set(P('W14/score_ecg.pkl'))|set(P('W14/score_ecg2.pkl'))
    for w in per:
        q=[k for k,v in EX.items() if v[0]==w and k not in used];j=next(j for j in range(5) if ('E',per.index(w)) in FO[j])
        for i in range(len(q)):
            k=q[i];y=EP[k[0]][1][k[1]*10000:(k[1]+9)*10000];x=((y-y.mean())/(y.std()+1e-9)).astype('f4');g=np.random.default_rng(seed(str(k),'ecg3')).choice(len(ks),2,replace=False);J.append((k,x,np.asarray(EX[k][1],float),[(ks[z],N[ks[z]]) for z in g],j))
    print('pieces',len(J),flush=True);R={};t=time.time()
    with mp.get_context('fork').Pool(2) as p:
        for z,(k,r,o) in enumerate(p.imap_unordered(one,J)):
            R[k]=(EX[k][0],r,o)
            if z%10==9: print(z+1,round(time.time()-t),flush=True)
    pickle.dump(R,open(C+'/W14/score_ecg3.pkl','wb'));print('saved',flush=True)
if __name__=='__main__': main()
