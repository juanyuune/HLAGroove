"""Scores an external cohort file (for example the NCI CEDAR mutated-neoantigen set of Table 6) with the shipped checkpoint.

The CEDAR file is NOT in this repository and was not available when this release was audited, so the CEDAR rows of Table 6 have not been recomputed.
Input: --cohort-file, a CSV with columns mhc (e.g. HLA-A*02:01), pep, label (1 = ligand/positive, 0 = negative); optional left and right (5-residue flanks).
Without flanks the flank gate receives empty flanks, which is NOT the setting used for Table 6 if the original cohort had flanks: say which you used.
Prints n, positives, AUROC, AUPRC, sensitivity, specificity, accuracy and MCC at the training-derived threshold, for the whole file and for alleles absent from the training pool.
Expected for the CEDAR set of Table 6 (1,649 pairs, 1,264 positives, 56 alleles): HLAGroove AUROC 0.8116, AUPRC 0.9329, sensitivity 0.731, specificity 0.7429, MCC 0.4131.
"""
import argparse,sys,os,numpy as np,pandas as pd,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import reproduce_hlagroove_mcnn_v5_2 as R
from sklearn.metrics import roc_auc_score,average_precision_score
ap=argparse.ArgumentParser();ap.add_argument('--data-dir',required=True);ap.add_argument('--cohort-file',required=True);ap_=ap.parse_args();D=ap_.data_dir
code=R.__file__.rsplit('/',1)[0]
imgt=pd.read_csv(code+'/imgt_10286_groove34.csv')
gmap={str(r.HLA).replace('*','').strip():str(r.HLA_sequence).strip() for r in imgt.itertuples()}
for r in pd.read_csv(D+'/common_hla_sequence.csv').itertuples(): gmap[str(r.HLA).replace('*','').strip()]=str(r.HLA_sequence).strip()
g={k:R.EMBED_49[np.array([R.AA_TO_IDX.get(c,20) for c in s[:34].ljust(34,'X')],dtype=np.int32)] for k,s in gmap.items()}
base=pd.read_csv(D+'/baselines_el.csv');base['mhc_clean']=base['mhc'].map(R.normalize_hla_name);base['pep']=base['pep'].astype(str).str.strip().str.upper()
par=base['prot'].apply(lambda s:sum(ord(c) for c in str(s))%2)
tr=base[par==0].sample(frac=1.0,random_state=R.SEED).reset_index(drop=True)
up=sorted(tr['prot'].astype(str).unique());folds=tr['prot'].astype(str).map({p:i%5 for i,p in enumerate(up)}).values
fl=[R.fit_flank_logodds_table(tr[folds!=f]) for f in range(5)]
x_tr,pf_tr=R.encode_joint_tensors(tr,g,False)
ck=torch.load(code+'/../weights/weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt',map_location='cpu',weights_only=False)
st=ck['fold_states'] if isinstance(ck,dict) else ck
dev=torch.device('cpu')
oof=np.zeros(len(tr),dtype=np.float32);ms=[]
for f in range(5):
    m=R.HLAGrooveMCNNv5(kernels=(2,6,12,24,32),use_se=True,use_contact=True,use_flank_gate=True,groove_drop_p=0.10);m.load_state_dict(st[f]);ms.append(m)
    v=np.where(folds==f)[0];oof[v]=R.predict_logits_batched(m,x_tr[v],pf_tr[v],R.encode_flank_bundle_v5(tr.iloc[v],fl[f]),dev)
th=R.opt_mcc_threshold(tr['label'].values.astype(int),1/(1+np.exp(-oof)));print('thr',th)
def score(df):
    df=df.copy();df['mhc_clean']=df['mhc'].map(R.normalize_hla_name);df['pep']=df['pep'].astype(str).str.strip().str.upper()
    x,pf=R.encode_joint_tensors(df,g,False);lg=[R.predict_logits_batched(ms[f],x,pf,R.encode_flank_bundle_v5(df,fl[f]),dev) for f in range(5)]
    return 1/(1+np.exp(-np.mean(lg,axis=0)))
from sklearn.metrics import matthews_corrcoef
c=pd.read_csv(ap_.cohort_file)
for col in ('left','right'):
    if col not in c.columns: c[col]=''
c['mhc']=c['mhc'].astype(str)
seen=set(tr['mhc_clean'])
c['mhc_clean']=c['mhc'].map(R.normalize_hla_name)
def rep(d,name):
    y=d['label'].astype(int).values;s_=score(d);p=s_>=th
    print(name,'n',len(d),'pos',int(y.sum()),'AUROC',round(roc_auc_score(y,s_),4),'AUPRC',round(average_precision_score(y,s_),4),'sens',round(p[y==1].mean(),4),'spec',round((~p)[y==0].mean(),4),'acc',round((p==y).mean(),4),'mcc',round(matthews_corrcoef(y,p),4))
rep(c,'all')
u=c[~c['mhc_clean'].isin(seen)]
if len(u) and u['label'].nunique()==2: rep(u,'alleles absent from training')
