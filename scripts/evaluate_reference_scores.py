#!/usr/bin/env python3
"""Three-tier evaluation of a reference predictor's scores, with the protocol of the manuscript.

Threshold: MCC-maximising cut-off on the training pool (source-protein parity even); test pairs: parity odd and no_overlap = 1.
Usage: python scripts/evaluate_reference_scores.py --data-dir DIR [--scores mixmhcpred3_scores.csv --column mixmhc3_score]
Without --scores, the columns netmhc, mixmhc and flurry of baselines_el.csv are evaluated.
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import importlib.util
spec = importlib.util.spec_from_file_location('rep', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code', 'reproduce_hlagroove_mcnn_v5_2.py'))
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True); ap.add_argument('--scores'); ap.add_argument('--column')
ap.add_argument('--out')
a = ap.parse_args()
df = pd.read_csv(os.path.join(a.data_dir, 'baselines_el.csv'))
if a.scores:
    s = pd.read_csv(a.scores)[['mhc', 'pep', a.column]].drop_duplicates(['mhc', 'pep'])
    df = df.merge(s, on=['mhc', 'pep'], how='left'); cols = [a.column]
else:
    cols = ['netmhc', 'mixmhc', 'flurry']
par = df['prot'].apply(lambda x: sum(ord(c) for c in str(x)) % 2)
train = df[par == 0].reset_index(drop=True)
test = df[(par == 1) & (df['no_overlap'] == 1)].reset_index(drop=True)
rows = []
for c in cols:
    tr = train[c].fillna(train[c].min()).values.astype(float)
    th = rep.opt_mcc_threshold(train['label'].values.astype(int), tr)
    sc = test[c].fillna(train[c].min()).values.astype(float)
    y = test['label'].values.astype(int)
    for panel, mask in (('Six-allele panel', test['mhc'].isin(rep.PANEL_ALLELES).values), ('All 24 alleles', np.ones(len(test), bool))):
        sub = test[mask].reset_index(drop=True)
        for tier, sel in rep.tier_subsets(sub).items():
            m = rep.six_metrics(y[mask][sel], sc[mask][sel], th)
            rows.append(dict(Panel=panel, Tier=tier, Model=c, N_Pos=int(y[mask][sel].sum()), N_Neg=int((1 - y[mask][sel]).sum()), **m))
            print(panel, tier, c, rows[-1]['N_Pos'], rows[-1]['N_Neg'], m, flush=True)
if a.out: pd.DataFrame(rows).to_csv(a.out, index=False)
