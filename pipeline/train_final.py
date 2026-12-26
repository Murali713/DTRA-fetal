"""Final training on all development women, 5 seeds per method (as run on 25 Dec 2026). Needs mixes.pkl, teacher.pkl, devall.pkl and ctg.pkl beside this file."""
import os,pickle,torch,superseg as sg,superv,student as st,joint as jn,cnn as K
H=os.path.dirname(os.path.abspath(__file__));os.makedirs(H+'/../weights',exist_ok=True);p=lambda n:pickle.load(open(f'{H}/{n}.pkl','rb'))
ctg=p('ctg');da=p('devall');F=K.build(da);ids=[i for i in da['X'] if i in ctg];DS=st.load();DL=superv.loadr();DJ=jn.loadj()
for sd in range(5):
    for n,net in (('student',st.train(DS,set(),sd,steps=1000,bs=12)),('segtcn',sg.trains(DL,ctg,set(),sd)),('joint',jn.train_joint(DJ,ctg,set(),sd)),('segcnn',sg.trainc(ids,F,ctg,150,sd)[0])): torch.save(net.state_dict(),f'{H}/../weights/{n}_{sd}.pt')
