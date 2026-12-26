"""Compares results/tables with the tables of the paper in reference_results/."""
import glob,os,sys
import numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));bad=0
for f in sorted(glob.glob(H+'/reference_results/*.csv')):
    n=os.path.basename(f);g=os.path.join(H,'results','tables',n)
    if not os.path.exists(g): print('missing',n);bad+=1;continue
    a,b=pd.read_csv(f),pd.read_csv(g);ok=list(a.columns)==list(b.columns) and len(a)==len(b)
    if ok:
        k=[c for c in a if pd.api.types.is_numeric_dtype(a[c])];d=float(np.nanmax(np.abs(a[k].to_numpy(float)-b[k].to_numpy(float)))) if k else 0.;ok=d<=.02 and all((a[c]==b[c]).all() for c in a if c not in k)
    print('same     ' if ok else 'DIFFERENT',n);bad+=not ok
print('all tables agree' if not bad else f'{bad} tables differ');sys.exit(bool(bad))
