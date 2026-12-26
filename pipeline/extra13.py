"""Five networks (seeds 0 to 4) that leave out the five extra Bangalore women, everything else as design 13. Starts when the confirmation test has finished."""
import os,sys,time;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from design13 import *
import json
if __name__=='__main__':
    while not os.path.exists(C+'/CF/shz.pkl'): time.sleep(10)
    sel=P('CF/bang_extra_sel.pkl')[0];out={W(i) for i in sel};DD,nz=data13();print(out,flush=True)
    for s in range(5):
        f=f'{C}/CF/net_{s}_x'
        if os.path.exists(f+'.pt'): continue
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        t=time.time();n=ls.trainL(DD,nz,out,s,att=False);s5.torch.save(n.state_dict(),f+'.tmp');os.replace(f+'.tmp',f+'.pt');print(s,round(time.time()-t),flush=True)
