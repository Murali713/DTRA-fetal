"""Brings every trained network to five seeds. One job = one network (method, seed, fold); finished jobs are skipped, so it can be stopped and resumed."""
import os,sys,pickle,time,numpy as np
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import torch
import listen as ls,student as st_,cnn as K_,superseg as sg
class Fast(ls.Listen):
    """Equal band weights: the mean over bands is taken before the linear projection. Same output (checked to 2e-6), less work."""
    def forward(s,x,full=False):
        if s.att or full: return super().forward(x,full)
        N,B,n=x.shape;x=ls.nn.functional.pad(x,(0,n%2));h=s.f(x.reshape(N*B,1,-1))+s.p.repeat(N,1)[...,None];h=h+ls.nn.functional.gelu(s.g(ls.nn.functional.gelu(h)));z=s.v(h.reshape(N,B,-1,h.shape[-1]).mean(1))
        for b in s.b:z=z+b(z)
        out=s.o(z)[...,:n]
        if s.r is not None: q=s.r(z.transpose(1,2))[...,0].repeat_interleave(2,1)[:,:n];return out,q
        return out
ls.Listen=Fast
torch.set_num_threads(1);torch.set_flush_denormal(True);C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));O=C+'/S5/';P=lambda f:pickle.load(open(C+'/'+f,'rb'))
F5=range(5);A=[('listen',s,j) for s in(3,4) for j in F5]+[('twin10',s,j) for s in(3,4) for j in F5]+[('segcnn',s,j) for s in(3,4) for j in F5]+[('shz',s,0) for s in(3,4)]+[('bfold',s,j) for s in(3,4) for j in F5]+[('bcnn',s,j) for s in(3,4) for j in F5]+[('blab',s,j) for s in(1,2,3,4) for j in F5]
A+=[('clean',0,j) for j in F5]+[(n,s,j) for s in(1,2,3,4) for n in('noaug','clean','noatt') for j in F5]
if __name__=='__main__':
    lim=int(sys.argv[1]) if len(sys.argv)>1 else 1000;DD,nz=ls.load10();MG,BD=P('mic_dev.pkl'),P('dev_f10.pkl');ctg=P('lib/ctg.pkl');dv=P('lib/dev.pkl');fo=st_.folds(list(dv['X']));QF,XX=P('bmix2_f10.pkl'),P('bmix2_x.pkl')
    wb=sorted({st_.W(q[0]) for q in QF});np.random.default_rng(0).shuffle(wb);W_=np.array(sorted({K_.wom(i) for i in P('lib/devall.pkl')['X']}));np.random.default_rng(0).shuffle(W_);M={}
    def bang():
        if 'b' not in M:
            B=P('B.pkl');rb={int(w):float(v) for w,v,t in zip(B.woman,B.ref,B.test) if v==v and not t};pool=P('lib/pool.pkl')['Xf'];bp=[i for i in pool if i[0]=='b' and st_.W(i)[1] in rb];c2=dict(ctg);c2.update({i:np.full(40,rb[st_.W(i)[1]]) for i in bp});da=P('lib/devall.pkl');M['b']=(c2,dict(X={**da['X'],**{i:pool[i] for i in bp}},N=da['N'],ref=da['ref']))
        return M['b']
    n_=0
    for n,s,j in A:
        f=f'{O}{n}_{s}_{j}'
        if os.path.exists(f+'.pkl') or n_>=lim: continue
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time();R={};n_+=1
        if n in('listen','twin10','noaug','noatt','clean'):
            net=ls.trainL([q for q in DD if q[1] is None] if n=='clean' else DD,nz,fo[j],s,**dict(listen={},clean={},twin10=dict(ctg=ctg),noaug=dict(aug=False),noatt=dict(att=False))[n])
            for q,x in list(MG.items())+list(BD.items()):
                if st_.W(q[0]) in fo[j]: R[q]=ls.runL(net,x)
        elif n=='segcnn':
            if 'F' not in M: M['F']=K_.build(P('lib/devall.pkl'))
            te=set(W_[j::5]);net=sg.trainc([i for i in P('lib/devall.pkl')['X'] if K_.wom(i) not in te and i in ctg],M['F'],ctg,150,s)
            for i in dv['X']:
                if K_.wom(i) in te:
                    for z in K_.SN: R[(i,z)]=K_.predict(net,dv['X'][i] if z==99 else K_.mix(dv['X'][i],dv['N'][i],z,K_.seed(i,z)))
        else:
            out=set() if n=='shz' else {tuple(w) for w in wb[j::5]};to=[q for q in QF if n=='shz' or tuple(st_.W(q[0])) in out]
            if n=='shz': net=ls.trainL([q for q in DD if q[0][0]=='S'],nz,out,s,att=False)
            elif n=='bfold': net=ls.trainL(DD,nz,out,s,att=False)
            elif n=='blab': net=ls.trainL(DD,nz,out,s,att=False,ctg=bang()[0])
            else:
                c2,d2=bang()
                if 'G' not in M: M['G']=K_.build(d2)
                net=sg.trainc([i for i in d2['X'] if i in c2 and tuple(st_.W(i)) not in out],M['G'],c2,150,s)
            for q in to: R[q]=K_.predict(net,XX[q]) if n=='bcnn' else ls.runL(net,QF[q])
        torch.save((net[0] if isinstance(net,tuple) else net).state_dict(),f+'.pt');pickle.dump(R,open(f+'.tmp','wb'));os.replace(f+'.tmp',f+'.pkl');print(n,s,j,len(R),round(time.time()-t),flush=True)
