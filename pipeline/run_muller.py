"""Müller et al. pretrained model, same steps as muller_pretrained.py, one file at a time. Where the authors' timing step stops with an empty search range, the model's own trained timing is used instead (recalc=False)."""
import sys,os,glob,numpy as np,pyPCG,pyPCG.segment,pyPCG.io,pyPCG.preprocessing as pp
sys.path.insert(0,os.environ.get('FHR_EXT','ext')+'/bench/methods/muller');from muller_pretrained import align_timing,SIG_FS
from multiprocessing import Pool
T,O=sys.argv[1:3];os.makedirs(O,exist_ok=True);J=os.environ.get('FHR_EXT','ext')+'/bench/methods/muller/muller_trained_complete.json'
def one(f):
    data,fs=pyPCG.io.read_signal_file(f,'wav');s=pp.resample(pp.wt_denoise_sth(pyPCG.normalize(pyPCG.pcg_signal(data,fs))),SIG_FS);fb=''
    m=pyPCG.segment.load_hsmm(J)
    try: st=pyPCG.segment.segment_hsmm(m,s,recalc=True)
    except ValueError: m=pyPCG.segment.load_hsmm(J);st=pyPCG.segment.segment_hsmm(m,s,recalc=False);fb='fallback'
    a,b=align_timing(*pyPCG.segment.convert_hsmm_states(st,pyPCG.segment.heart_state.S1));t=(a+b)/2/m.signal_fs
    open(f'{O}/{os.path.basename(f)[:-4]}.csv','w').write('Location;Value\n'+''.join(f'{x};S1\n' for x in t));return fb
if __name__=='__main__':
    F=sorted(glob.glob(T+'/*.wav'))
    with Pool(2) as p: r=list(p.imap(one,F))
    print(len(F),'files, fallback in',sum(x=='fallback' for x in r))
