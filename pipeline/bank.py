"""Ten-band listening bank, 25 to 450 Hz, so that no microphone's useful range is assumed."""
from teach import *
from jobs import data,noisy
B10=((25,40),(40,60),(60,90),(90,140),(140,200),(200,250),(250,300),(300,350),(350,400),(400,450))
def f10(x): return features(x,bands=B10).astype('f4')
