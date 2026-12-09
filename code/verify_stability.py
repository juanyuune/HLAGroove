"""Scores the thermal-stability set (Table 6, HLAGroove row) with the shipped checkpoint.

Cohort rule (recovered for this release): keep 8-11-mers of stability_test.csv (370 complexes, 17 alleles) and call a complex stable when label > 0.5 (188 positives).
Expected: AUROC 0.6968, AUPRC 0.7009, sensitivity 0.6596, specificity 0.6099, accuracy 0.6351, MCC 0.2698. About 4 min on CPU.
"""
import argparse,sys,os,numpy as np,pandas as pd,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import reproduce_hlagroove_mcnn_v5_2 as R
from sklearn.metrics import roc_auc_score,average_precision_score
ap=argparse.ArgumentParser();ap.add_argument('--data-dir',required=True);D=ap.parse_args().data_dir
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
st_=pd.read_csv(D+'/stability_test.csv');st_=st_[st_.pep.str.len().between(8,11)].reset_index(drop=True)
y=(st_['label']>0.5).astype(int).values;ss=score(st_)
from sklearn.metrics import matthews_corrcoef
p=ss>=th
print('n',len(st_),'pos',y.sum(),'AUROC',round(roc_auc_score(y,ss),4),'AUPRC',round(average_precision_score(y,ss),4),'sens',round(p[y==1].mean(),4),'spec',round((~p)[y==0].mean(),4),'acc',round((p==y).mean(),4),'mcc',round(matthews_corrcoef(y,p),4))
