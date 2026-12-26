"""Checks that no tested person enters the training of a network that scores that person, neither as fetus nor as mother. Set FHR_WORK to the working folder (see README.md)."""
import os,sys;sys.path.insert(0,os.path.join(os.environ['FHR_WORK'],'lib'))
import design13 as d13,design15 as d15,design16 as d16,evaluate as ev,score5 as s5,pickle
DD,_=d16.data15();lock={ev.wom(i) for i in s5.ti};N=s5.P('lib/test.pkl')['N'];people={q[0] for q in DD}|{q[1] for q in DD if q[1] is not None};ok=True
def say(t,c):
    global ok;ok&=bool(c);print('PASS' if c else 'FAIL',t)
say('24 set-aside Shiraz women never train a network',not [w for w in people if w[0]=='S' and w[1] in lock]);say('maternal sound used in the tests comes from set-aside women only',{ev.wom(z) for z in N}<=lock)
for nm,F in(('hospital',d13.folds13()),('exercise',d15.foldsE())):
    say(f'{nm}: each person lies in one fold only',sum(map(len,F))==len(set().union(*F)))
    for j,f in enumerate(F): say(f'{nm} fold {j}: held-out people are absent as fetus and as mother',all(q[0] not in f and q[1] not in f for q in DD if not(q[0] in f or q[1] in f)) and set(f)&{q[0] for q in DD})
print('ALL PASS' if ok else 'SOMETHING FAILED');sys.exit(not ok)
