"""Downloads the heart sound recordings of the pregnant women of the CirCor DigiScope dataset (PhysioNet, ODC-BY) and checks the checksums. The recordings are not opened here."""
import csv,subprocess,os,hashlib
O=os.environ.get('FHR_EXT','ext')+'/circor/';B='https://physionet.org/files/circor-heart-sound/1.0.3/'
H={l.split()[1]:l.split()[0] for l in open(O+'SHA256SUMS.txt') if l.strip()}
p=[x['Patient ID'] for x in csv.DictReader(open(O+'training_data.csv')) if x['Pregnancy status']=='True'];F=[f for f in H if f.startswith('training_data/') and f.split('/')[1].split('_')[0] in set(p) and f.endswith(('.wav','.tsv'))]
print(len(p),len(F),flush=True);os.makedirs(O+'rec',exist_ok=True);bad=0
for f in sorted(F):
    o=O+'rec/'+f.split('/')[1]
    if not os.path.exists(o): subprocess.run(['curl','-sSL','--fail','--retry','3','--retry-delay','5','--max-time','120',B+f,'-o',o])
    if not os.path.exists(o) or hashlib.sha256(open(o,'rb').read()).hexdigest()!=H[f]: bad+=1;print('bad',f,flush=True)
print('done, bad',bad,flush=True)
