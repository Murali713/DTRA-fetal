"""Heart sound of pregnant women from the CirCor DigiScope dataset (digital stethoscope Littmann 3200, 4 kHz) as maternal sound of the final test. For each woman the recording with the longest gap-free annotation is taken, cut from the first to the last annotated first heart sound and repeated, so that whole heart cycles follow each other. The annotation gives the exact maternal rate."""
import os,sys,glob,wave,numpy as np,pickle
from scipy.signal import resample_poly
D=os.environ.get('FHR_EXT','ext')+'/circor/rec/';C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));LMIN=8.
def runs(b):
    o=[];c=[]
    for l in open(D+b+'.tsv'):
        a,z,s=l.split();a,z,s=float(a),float(z),int(float(s))
        if s==0 or (c and a-c[-1][1]>.02): o.append(c);c=[]
        if s: c.append((a,z,s))
    o.append(c);r=[]
    for c in o:
        t=[a for a,z,s in c if s==1]
        if len(t)>2: r.append((t[-1]-t[0],t))
    return max(r,default=(0,None),key=lambda q:q[0])
def women():
    W={}
    for f in sorted(glob.glob(D+'*.wav')):
        b=os.path.basename(f)[:-4];L,t=runs(b);w=b.split('_')[0]
        if L>=LMIN and (w not in W or L>W[w][0]): W[w]=(L,t,b)
    return W
def build():
    O={}
    for w,(L,t,b) in women().items():
        h=wave.open(D+b+'.wav');fs=h.getframerate();x=np.frombuffer(h.readframes(h.getnframes()),'<i2').astype('f8');x=resample_poly(x-x.mean(),1000,fs);a,z=int(round(t[0]*1000)),int(round(t[-1]*1000));y=x[a:z];n=int(np.ceil(91000/len(y)))+1;on=np.concatenate([np.array(t[:-1])-t[0]+k*L for k in range(n)]);y=np.tile(y,n)[:91000];y=(y-y.mean())/y.std()
        rate=np.array([60*(np.sum((on>=10*k)&(on<10*k+10))-1)/(on[(on>=10*k)&(on<10*k+10)][-1]-on[(on>=10*k)&(on<10*k+10)][0]) for k in range(9)]);O[w]=(y[:90000].astype('f4'),rate,b,L)
    return O
if __name__=='__main__':
    O=build();pickle.dump(O,open(C+'/R1/circor.pkl','wb'));r=np.array([v[1].mean() for v in O.values()]);print(len(O),'women; rate',r.min().round(1),np.median(r).round(1),r.max().round(1),'at 110 or more',(r>=110).sum(),'length',np.median([v[3] for v in O.values()]).round(1))
