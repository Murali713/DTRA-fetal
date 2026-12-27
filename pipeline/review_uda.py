"""Networks of the review (adaptation methods, ablations, number of persons) on the stored inputs of the larger test. Label-trained networks are scored with and without the band gate."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import score18 as s8;from score18 import *
RATE=('rate targets','self-training','coral','dann','supervised')
def one(a):
    k,i,F,names=a;r={}
    if k=='mic': sg=lambda c:MK[c[1]]
    else: sg=lambda c:gt.KEEP[gt.site(i)]
    for n,sds,g in names:
        rt=n.startswith(RATE);j=9 if (n=='supervised' and i[0] in 'bp') else fold(i);z={}
        if rt and k in('lev','mic') and n!='rate targets': continue
        if k=='mic' and n.startswith('few'): continue
        for c,f in F.items():
            f=cut(f,sg(c)) if g else np.asarray(f,'f4');z[c]=np.asarray(np.mean([ls.runL(net(n,s,j,True),f) for s in sds],0) if rt else own16.answer(own16.six([net(n,s,j) for s in sds],f)),'f4')
        r[(n,len(sds),g)]=z
    return k,i,r
if __name__=='__main__':
    o=sys.argv[1];N=[(a.split(':')[0],[int(c) for c in a.split(':')[1]],b=='1') for a in sys.argv[2:] for b in a.split(':')[2]];X=P('R1/pred_f10.pkl');J=[(k,i,F,N) for (k,i),F in X.items()];A=group(P('dev_f10.pkl'));B=group(P('mic_dev.pkl'));J+=[('lev',i,F,N) for i,F in A.items()]+[('mic',i,F,N) for i,F in B.items()]
    if os.environ.get('SUBSET'):      # ablations: first donor of each stretch, four levels; Shiraz: five levels, four microphones at 0 dB
        def few_(k,F): return {c:f for c,f in F.items() if (c[0]==sorted({str(q[0]) for q in F if q[0] is not None})[0])} if k in('confirm','review') else F if k=='lev' else {c:f for c,f in F.items() if c[0]==0}
        J=[(k,i,few_(k,F),N) for k,i,F,N in J]
    t=time.time();print(N,len(J),flush=True)
    with mp.get_context('fork').Pool(2) as p: R=list(p.imap_unordered(one,J))
    pickle.dump(R,open(R1+o+'.pkl','wb'));print('saved',o,round(time.time()-t),flush=True)
