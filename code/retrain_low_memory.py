"""Low-memory retraining (same recipe as --mode train in reproduce_hlagroove_mcnn_v5_2.py, flank tensors built per fold).

The original train mode held all five flank tensors at once and ran out of memory on an 8 GB machine; this version peaks near 4 GB.
A CPU run (2 cores) took about 70 min. With the default seed 42 it gave AUROCs within 0.002 of the shipped checkpoint (results/retrain_seed42_check_output.txt).
Ablation switches (--kernels, --no-se, --no-contact, --no-flank-gate) rebuild the module-ablation rows of Table 4 that differ only in the network:
  [1,3,5] SE: --kernels 1,3,5 --no-contact --no-flank-gate (421,043 parameters)
  [2,6,12,24,32] SE: --no-contact --no-flank-gate (742,707); no SE: add --no-se (734,355)
  [4,8,16,24] +contact: --kernels 4,8,16,24 --no-flank-gate (707,283); [2,6,12,24,32] +contact: --no-flank-gate (836,499); full model: no switch (846,845)
The parameter counts were checked against Table 4. Input variants of Table 4 (same network, no SE, no contact module, no gate; 734,355 parameters): --input none (peptide only; groove channels and their flag set to zero), --input full365 (365-residue chain: groove positions written into a 365-residue scaffold and averaged into 34 bins), --input groove34 (default). The scaffold string and the binning follow the original notebook (OuLab_Paper1_HLAGroove_v5_Contact_PanAllele_Executed.ipynb); the scaffold is the notebook's, and we did not check it against UniProt.
Loss variants of Table S4: --loss uniform (default), --loss allele (allele-balanced weights, sqrt(mean allele count / allele count) clipped to 0.5-2.2, computed on the training part of each fold), --loss hard (those weights times 1.8 for decoys that share allele, length, P2 and PΩ with a training ligand). The formulas are those of the original notebook; the notebook trained all of its models with the 'hard' weights, whereas the tables of the manuscript are described as uniform-BCE, so the notebook is an earlier version than the shipped tables.
--seed changes the base seed (fold f uses seed + f), which is what the five-seed runs (42, 100, 200, 300, 400) use; those runs were done on a GPU and their logs are in results/ (see docs/REPRODUCIBILITY.md).
"""
import sys,os,gc,numpy as np,pandas as pd,torch,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import reproduce_hlagroove_mcnn_v5_2 as R
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--data-dir',required=True);ap.add_argument('--seed',type=int,default=R.SEED);ap.add_argument('--output',default='weights_retrained_5fold.pt')
ap.add_argument('--kernels',default='2,6,12,24,32');ap.add_argument('--no-se',action='store_true');ap.add_argument('--no-contact',action='store_true');ap.add_argument('--no-flank-gate',action='store_true')
ap.add_argument('--input',default='groove34',choices=['groove34','none','full365']);ap.add_argument('--loss',default='uniform',choices=['uniform','allele','hard'])
a=ap.parse_args()
KW=dict(kernels=tuple(int(k) for k in a.kernels.split(',')),use_se=not a.no_se,use_contact=not a.no_contact,use_flank_gate=not a.no_flank_gate,groove_drop_p=0.10)
print('variant',KW,'input',a.input,'loss',a.loss,flush=True)
D=a.data_dir;code=os.path.dirname(os.path.abspath(__file__));seed=a.seed;out=a.output
R.set_all_seeds(seed);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');print('device',dev,flush=True)
imgt=pd.read_csv(code+'/imgt_10286_groove34.csv');gmap={str(r.HLA).replace('*','').strip():str(r.HLA_sequence).strip() for r in imgt.itertuples()}
for r in pd.read_csv(D+'/common_hla_sequence.csv').itertuples(): gmap[str(r.HLA).replace('*','').strip()]=str(r.HLA_sequence).strip()
g={k:R.EMBED_49[np.array([R.AA_TO_IDX.get(c,20) for c in s[:34].ljust(34,'X')],dtype=np.int32)] for k,s in gmap.items()}
b=pd.read_csv(D+'/baselines_el.csv');b['mhc_clean']=b['mhc'].map(R.normalize_hla_name);b['pep']=b['pep'].astype(str).str.strip().str.upper()
par=b['prot'].apply(lambda s:sum(ord(c) for c in str(s))%2)
te=b[(par==1)&(b['no_overlap']==1)].reset_index(drop=True);tr=b[par==0].sample(frac=1.0,random_state=R.SEED).reset_index(drop=True)
up=sorted(tr['prot'].astype(str).unique());folds=tr['prot'].astype(str).map({p:i%5 for i,p in enumerate(up)}).values
if a.input=='full365':
    from hlagroove_mcnn_v5_model import GROOVE_34_POS
    SC=("GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRMYG"
        "CDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEAT"
        "LRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWEPSSQPTIPIVGIIAGLVLFGAVITG"
        "AVVAAVMWRRKSSDRKGGSYSQAASSDSAQGSDVSLTACKVMAVMAPRTLLLLLSGALALTQTWAG")[:365]
    edges=np.linspace(0,365,35,dtype=int);g={}
    for k,s in gmap.items():
        ch=list(SC)
        for i,pos in enumerate(GROOVE_34_POS):
            if i<len(s) and (pos-1)<len(ch): ch[pos-1]=s[i]
        e=R.EMBED_49[np.array([R.AA_TO_IDX.get(c,20) for c in ch],dtype=np.int32)]
        g[k]=np.stack([e[edges[j]:edges[j+1]].mean(axis=0) for j in range(34)]).astype(np.float32)
x_tr,pf_tr=R.encode_joint_tensors(tr,g,False);x_te,pf_te=R.encode_joint_tensors(te,g,False)
if a.input=='none': x_tr[:,:,14:48]=0;x_te[:,:,14:48]=0
def infold_weights(sub,mode):
    if mode=='uniform': return np.ones(len(sub),dtype=np.float32)
    mc=sub['mhc_clean'].value_counts().to_dict();mean_c=float(np.mean(list(mc.values())))
    w=np.clip(np.array([np.sqrt(mean_c/max(mc[m],1)) for m in sub['mhc_clean']],dtype=np.float32),0.5,2.2)
    if mode=='allele': return w
    pos=sub[sub['label']==1];keys=set(zip(pos['mhc_clean'],pos['pep'].str.len(),pos['pep'].str[1],pos['pep'].str[-1]))
    n3=np.array([(y==0) and ((m,len(p),p[1],p[-1]) in keys) for m,p,y in zip(sub['mhc_clean'],sub['pep'],sub['label'])],dtype=bool)
    return w*np.where(n3,1.8,1.0).astype(np.float32)
y_tr=tr['label'].values.astype(int);y_te=te['label'].values.astype(int);yf=y_tr.astype(np.float32)
oof=np.zeros(len(tr),dtype=np.float32);tel=[];states=[]
for f in range(5):
    R.set_all_seeds(seed+f)
    tab=R.fit_flank_logodds_table(tr[folds!=f]);fl_tr=R.encode_flank_bundle_v5(tr,tab);fl_te=R.encode_flank_bundle_v5(te,tab)
    vi=np.where(folds==f)[0];ti=np.where(folds!=f)[0]
    m=R.HLAGrooveMCNNv5(**KW).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=2.2e-3,weight_decay=2e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6)
    wf=infold_weights(tr.iloc[ti].reset_index(drop=True),a.loss);rng=np.random.default_rng(seed*100+f);m.train()
    for ep in range(6):
        perm=rng.permutation(len(ti))
        for s in range(0,len(ti),1024):
            loc=ti[perm[s:s+1024]];opt.zero_grad(set_to_none=True)
            lg=m(torch.from_numpy(x_tr[loc]).to(dev),torch.from_numpy(pf_tr[loc]).to(dev),torch.from_numpy(fl_tr[loc]).to(dev))
            (F.binary_cross_entropy_with_logits(lg.float(),torch.from_numpy(yf[loc]).to(dev),reduction='none')*torch.from_numpy(wf[perm[s:s+1024]]).to(dev)).mean().backward();opt.step()
        sch.step();print('fold',f,'epoch',ep,flush=True)
    oof[vi]=R.predict_logits_batched(m,x_tr[vi],pf_tr[vi],fl_tr[vi],dev);tel.append(R.predict_logits_batched(m,x_te,pf_te,fl_te,dev))
    states.append({k:v.cpu() for k,v in m.state_dict().items()});del fl_tr,fl_te;gc.collect()
    torch.save(states,out+'.partial')
th=R.opt_mcc_threshold(y_tr,1/(1+np.exp(-oof)));tp=1/(1+np.exp(-np.mean(tel,axis=0)))
torch.save(states,out);np.save(out+'.te.npy',tp);print('thr',th)
R.print_tiers(te,tp,th)
