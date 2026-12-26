import os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import sys
from devmic import *
import pickle,multiprocessing as mp
def job(a): i,s,d=a;D=data(SP);return (i,s,d),f10(heard(noisy(D,i,s),d,f"{i}|{s}"))
SP=sys.argv[1];SNR=eval(sys.argv[2])
if __name__=='__main__':
    js=[(i,s,d) for i in data(SP)['X'] for s in SNR for d in DEV]
    with mp.Pool(2) as p: R=dict(p.imap_unordered(job,js,chunksize=4))
    pickle.dump(R,open(sys.argv[3],'wb'));print('done',len(R))
