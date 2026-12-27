import os,sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtra import DTRA,consensus,owner_decision
from dtra import adaptation as ad,method as m,rhythm as rh
from example import beats

def mixture(n=60000): return beats(142,.16,52,68,n,seed=1)+2*beats(81,.32,38,50,n,seed=2)+np.random.default_rng(0).normal(0,.12,n)

def test_fetal_rate_under_louder_maternal_sound():
    assert np.abs(DTRA().estimate(mixture(),1000)-142).max()<4
def test_result_is_independent_of_the_amplitude():
    x=mixture();d=DTRA();assert np.allclose(d.estimate(x,1000),d.estimate(37*x+5,1000),atol=1e-3)
def test_gain_increases_with_the_rhythm_to_noise_ratio():
    """Proposition 1."""
    t=np.arange(3000)/rh.FE;r=np.random.default_rng(0);g=[]
    for rho in (.02,.2,1.):
        y=np.sqrt(2*rho)*np.cos(2*np.pi*140/60*t)+r.normal(size=len(t));S=np.asarray(rh.rhythm_score(y[:,None],None,np.arange(0,2501,250))[0]);g.append(S[:,50].mean())
    assert g[0]<g[1]<g[2] and abs(g[2]-np.log(2))<.12
def test_shift_of_the_consensus_is_bounded():
    """Proposition 2."""
    l=np.linspace(0,300,30001);assert np.abs(consensus(np.full_like(l,140.),l)-140).max()<3.7075
def test_owner_decision():
    f,q=np.full(6,150.),np.full(6,125.);one=np.ones(6)
    assert (owner_decision(f,q,.1*one,2*one)==q).all()            # empty fetal track, clear single rhythm in the normal fetal range
    assert (owner_decision(f,q,1*one,2*one)==f).all()             # fetal track holds a rhythm
    assert (owner_decision(f,.7*q,.1*one,2*one)==f).all()        # single rhythm below 110 bpm stays maternal
def test_band_groups(): assert ad.band_groups([0,1])==((25,40),(40,60)) and ad.band_groups([4,5,6,7])==((140,250),(250,300),(300,350))
def test_held_out_person_is_absent_from_the_training():
    f=np.random.default_rng(0).normal(size=(1500,10)).astype('f4');y=np.zeros((1500,6),'f4');D=[('a',None,f,y,0.,[0,1]),('b','a',f*np.nan,y,1.,[0,1]),('a',None,f*np.nan,y,0.,[0,1]),('c','b',f,y,1.,[0,1])]
    n=ad.train(D[1:],held_out=('a',),steps=2,batch=2);assert all(np.isfinite(p.detach().numpy()).all() for p in n.parameters())
def test_gate_closes_the_other_bands():
    Y=np.ones((50,10));Z=m.gate(Y,[1,2]);assert (Z[:,[1,2]]==1).all() and Z.sum()==100 and (Y==1).all()
def test_sound_outside_the_kept_bands_has_no_effect():
    x=mixture();k=[0,1];d=DTRA(bands=k);loud=2*beats(170,.12,300,320,len(x),seed=3)
    assert np.abs(d.estimate(x+loud,1000)-142).max()<4
def test_random_filter_keeps_the_length_and_changes_the_spectrum():
    z=np.random.default_rng(1).normal(size=8000);u=ad.random_filter(z,np.random.default_rng(2));assert len(u)==len(z) and not np.allclose(u,z)
def test_maternal_stretch_has_the_requested_length():
    z=np.random.default_rng(1).normal(size=20000);e=np.random.default_rng(2).normal(size=(1000,3));u,t=ad.maternal_stretch(z,e,30000,np.random.default_rng(3));assert len(u)==30000 and t.shape==(1500,3)
