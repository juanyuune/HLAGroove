#!/usr/bin/env python3
"""Audit and prepare the single-allele influenza A and B scan files as external presentation cohorts.

Input files (columns mhc, pep, left, right, label, ...) are the public MUNIS influenza files; the rule applied is the one
used for Table 7: peptide length 8-14. For every file the script prints and saves: rows, ligands (label 1), duplicate
(mhc, pep) rows, (mhc, pep) pairs that carry both labels, and the number of test peptides that also occur as a training-pool
peptide for the same allele (training pool = even source-protein parity of baselines_el.csv, the split used everywhere else).
It writes <out>/<name>.csv (mhc, pep, left, right, label) and <out>/cohort_audit.csv. Rows are kept as they are (no
deduplication): duplicates differ in flanks, and the scoring scripts handle repeated (mhc, pep) rows by exact merging.

Usage: python scripts/prepare_external_cohorts.py --data-dir <MUNIS dir with baselines_el.csv> --out external_cohorts \
          flu_a02_test.csv flu_a24_a_test.csv flu_a24_b_test.csv flu_a11_b_test.csv
"""
import argparse, os, re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--min-len', type=int, default=8); ap.add_argument('--max-len', type=int, default=14)
ap.add_argument('files', nargs='+')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
std = lambda s: re.sub(r'^HLA-?([ABC])\*?(\d+):(\d+)$', r'HLA-\1\2:\3', str(s).strip())
b = pd.read_csv(os.path.join(a.data_dir, 'baselines_el.csv'))
b['mhc_std'] = b['mhc'].map(std); b['pep'] = b['pep'].astype(str).str.strip().str.upper()
par = b['prot'].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
train = b[par == 0]
rows = []
for p in a.files:
    name = os.path.splitext(os.path.basename(p))[0]
    d = pd.read_csv(p); d['pep'] = d['pep'].astype(str).str.strip().str.upper(); d['mhc_std'] = d['mhc'].map(std)
    n0 = len(d); d = d[d.pep.str.len().between(a.min_len, a.max_len)].reset_index(drop=True)
    for c in ('left', 'right'):
        if c not in d: d[c] = ''
    lab = d.groupby(['mhc_std', 'pep'])['label'].nunique()
    tp = train.groupby('mhc_std')['pep'].apply(set).to_dict()
    ov = int(sum(r.pep in tp.get(r.mhc_std, ()) for r in d.drop_duplicates(['mhc_std', 'pep']).itertuples()))
    rows.append(dict(file=name, alleles=';'.join(sorted(d.mhc_std.unique())), rows_in_file=n0, rows_kept=len(d), ligands=int(d.label.sum()),
                     duplicate_mhc_pep_rows=int(d.duplicated(['mhc_std', 'pep']).sum()), pairs_with_both_labels=int((lab > 1).sum()),
                     unique_pairs=int(len(lab)), unique_pairs_also_in_training_pool=ov,
                     allele_in_training_pool=bool(all(m in tp for m in d.mhc_std.unique()))))
    d[['mhc', 'pep', 'left', 'right', 'label']].to_csv(os.path.join(a.out, name + '.csv'), index=False)
r = pd.DataFrame(rows); r.to_csv(os.path.join(a.out, 'cohort_audit.csv'), index=False)
print(r.T.to_string())
