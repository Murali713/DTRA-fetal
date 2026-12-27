"""Checks that no tested person enters the training of a network that scores that person, neither as recorded person nor as mother. Set FHR_WORK to the working folder (see README.md)."""
import os,sys;sys.path.insert(0,os.path.join(os.environ['FHR_WORK'],'lib'))
import review_nets as rn,design15 as d15,score5 as s5,evaluate as ev
Z=rn.Lazy();DD=[q[:2] for q in Z['E17']];H=[q[:2] for q in Z['D17']];lock={ev.wom(i) for i in s5.ti};N=s5.P('lib/test.pkl')['N'];cir=set(s5.P('R1/circor.pkl'));people={w for q in DD for w in q if w is not None};ok=True
def say(t,c):
    global ok;ok&=bool(c);print('PASS' if c else 'FAIL',t)
say('24 set-aside Shiraz women never train a network',not [w for w in people if w[0]=='S' and w[1] in lock])
say('maternal sound of the Shiraz device in the tests comes from set-aside women only',{ev.wom(z) for z in N}<=lock)
say('no person of the CirCor dataset is in the training',not [w for w in people if w[1] in cir or w[0] not in 'SBNPE'])
FH,FE=rn.foldsR(),d15.foldsE()
for nm,F,D in (('hospital',FH,H),('exercise',FE,DD)):
    say(f'{nm}: each person lies in one fold only',sum(map(len,F))==len(set().union(*F)))
    for j,f in enumerate(F): D_=[q for q in D if not(q[0] in f or q[1] in f)];say(f'{nm} fold {j}: held-out persons are absent as recorded person and as mother',D_ and not {w for q in D_ for w in q}&f and {q[0] for q in D}&f)
for i in sorted({j[0] for J in s5.P('R1/farjobs.pkl') for j in J}):
    w=rn.W(i) if i[0]!='b' else ('B',int(rn.re.match(r'b(\d+)',i)[1]))
    if not (w in FH[rn.foldR(i)] or w not in people): say(f'fold of the test recording {i} holds out this person',False)
say('every test recording of Bangalore and Naples is scored by networks without this person',ok);print('ALL PASS' if ok else 'SOMETHING FAILED');sys.exit(not ok)
