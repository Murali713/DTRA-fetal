"""Recalculates every result table and figure of the paper from the scores of every person. No training and no download; about one minute."""
import os,subprocess,sys
H=os.path.dirname(os.path.abspath(__file__))
for s in ('tables.py','figures_diagrams.py','figures_results.py'):
    print('==',s,flush=True);a=[os.path.join(H,'results','tables' if s=='tables.py' else 'figures')];os.makedirs(a[0],exist_ok=True)
    if s=='figures_results.py': a+=[str(k) for k in range(4,18)]
    subprocess.run([sys.executable,os.path.join(H,'experiments',s),*a],check=True)
