"""Hybrid of HLAGroove-MCNN+Gate and MUNIS (Table S4 row 'Hybrid'): logit blend alpha*MUNIS + (1-alpha)*HLAGroove, alpha chosen on the
out-of-fold anchor-matched tier of the training pool (grid 0.1-0.9 in steps of 0.05), then applied to the test set.
Out-of-fold scores come from the five shipped fold checkpoints (fold f scored on the proteins of fold f; folds as in retrain_low_memory.py).
Usage: python code/hybrid_check.py --data-dir DIR   (DIR holds baselines_el.csv, common_hla_sequence.csv, munis_el.csv)"""
import sys,os,argparse,numpy as np,pandas as pd,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import reproduce_hlagroove_mcnn_v5_2 as R
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser();ap.add_argument('--data-dir',required=True)
ap.add_argument('--checkpoint',default=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','weights','weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt'))
a=ap.parse_args();D=a.data_dir;code=os.path.dirname(os.path.abspath(__file__));dev=torch.device('cpu')
imgt=pd.read_csv(code+'/imgt_10286_groove34.csv');gmap={str(r.HLA).replace('*','').strip():str(r.HLA_sequence).strip() for r in imgt.itertuples()}
for r in pd.read_csv(D+'/common_hla_sequence.csv').itertuples(): gmap[str(r.HLA).replace('*','').strip()]=str(r.HLA_sequence).strip()
g={k:R.EMBED_49[np.array([R.AA_TO_IDX.get(c,20) for c in s[:34].ljust(34,'X')],dtype=np.int32)] for k,s in gmap.items()}
b=pd.read_csv(D+'/baselines_el.csv');b['mhc_clean']=b['mhc'].map(R.normalize_hla_name);b['pep']=b['pep'].astype(str).str.strip().str.upper()
mu=pd.read_csv(D+'/munis_el.csv');mu['mhc_clean']=mu['mhc'].map(R.normalize_hla_name);mu['pep']=mu['pep'].astype(str).str.strip().str.upper()
mu=mu.drop_duplicates(['mhc_clean','pep'])[['mhc_clean','pep','score']].rename(columns={'score':'munis'})
b=b.merge(mu,on=['mhc_clean','pep'],how='left')
par=b['prot'].apply(lambda s:sum(ord(c) for c in str(s))%2)
te=b[(par==1)&(b['no_overlap']==1)].reset_index(drop=True);tr=b[par==0].sample(frac=1.0,random_state=R.SEED).reset_index(drop=True)
print('MUNIS score missing: train',int(tr['munis'].isna().sum()),'test',int(te['munis'].isna().sum()),flush=True)
up=sorted(tr['prot'].astype(str).unique());folds=tr['prot'].astype(str).map({p:i%5 for i,p in enumerate(up)}).values
x_tr,pf_tr=R.encode_joint_tensors(tr,g,False);x_te,pf_te=R.encode_joint_tensors(te,g,False)
states=torch.load(a.checkpoint,map_location='cpu');print('folds in checkpoint',len(states),flush=True)
oof=np.zeros(len(tr),dtype=np.float64);tel=[]
for f in range(5):
    tab=R.fit_flank_logodds_table(tr[folds!=f]);vi=np.where(folds==f)[0]
    m=R.HLAGrooveMCNNv5(kernels=(2,6,12,24,32),use_se=True,use_contact=True,use_flank_gate=True,groove_drop_p=0.10);m.load_state_dict(states[f]);m.eval()
    oof[vi]=R.predict_logits_batched(m,x_tr[vi],pf_tr[vi],R.encode_flank_bundle_v5(tr.iloc[vi],tab),dev)
    tel.append(R.predict_logits_batched(m,x_te,pf_te,R.encode_flank_bundle_v5(te,tab),dev));print('fold',f,flush=True)
ytr=tr['label'].values.astype(int);yte=te['label'].values.astype(int)
print('OOF AUROC of HLAGroove on the training pool:',round(roc_auc_score(ytr,oof),4))
def lg(p): p=np.clip(np.asarray(p,dtype=np.float64),1e-5,1-1e-5);return np.log(p/(1-p))
mtr=lg(tr['munis'].fillna(0.5).values);mte=lg(te['munis'].fillna(0.5).values);hte=np.mean(tel,axis=0)
n3=R.tier_subsets(tr)['Anchor-matched'];best=(0.5,0.0)
for al in np.linspace(0.1,0.9,17):
    s=roc_auc_score(ytr[n3],al*mtr[n3]+(1-al)*oof[n3])
    if s>best[1]: best=(float(al),float(s))
al=best[0];print('alpha',round(al,2),'OOF anchor-matched AUROC',round(best[1],4))
hyb=al*mte+(1-al)*hte
for name,sc in (('HLAGroove+Gate',hte),('MUNIS',mte),('Hybrid',hyb)):
    for panel,mask in (('Six-allele panel',te['mhc'].isin(R.PANEL_ALLELES).values),('All 24 alleles',np.ones(len(te),dtype=bool))):
        sub=te[mask].reset_index(drop=True);t=R.tier_subsets(sub)
        print(f"{name:15s} {panel:16s} Standard {roc_auc_score(yte[mask],sc[mask]):.4f}  Anchor-matched {roc_auc_score(yte[mask][t['Anchor-matched']],sc[mask][t['Anchor-matched']]):.4f}")
