"""Unknown-microphone benchmark: the same recordings and mixtures heard through devices that pass only part of the spectrum and add their own noise."""
from bank import *
DEV={'orig':None,'low':(25,120),'mid':(90,250),'high':(220,450)}
def heard(x,d,key):
    if DEV[d] is None: return x
    a,b=DEV[d];y=sosfiltfilt(butter(2,[a,b],'bandpass',fs=FS,output='sos'),x);return y+np.random.default_rng(seed(key,d)).normal(0,1,len(y))*y.std()*10**(-25/20)
