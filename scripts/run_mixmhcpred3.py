#!/usr/bin/env python3
"""Score every benchmark pair with MixMHCpred 3.0 (one run per allele).

Usage:
  git clone https://github.com/GfellerLab/MixMHCpred mixmhc   # note the commit: git -C mixmhc rev-parse HEAD
  python scripts/run_mixmhcpred3.py --data-dir DIR --mixmhc-dir mixmhc --out mixmhcpred3_scores.csv

DIR contains baselines_el.csv (columns mhc, pep, label). MixMHCpred 3.0 is free for academic use; a for-profit
user needs a separate licence from the Ludwig Institute for Cancer Research (see its README).
The output has one row per (mhc, pep) with the allele-specific score and %Rank.
"""
import argparse, os, re, subprocess, sys, tempfile
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True); ap.add_argument('--mixmhc-dir', required=True)
ap.add_argument('--out', default='mixmhcpred3_scores.csv')
a = ap.parse_args()
d = pd.read_csv(os.path.join(a.data_dir, 'baselines_el.csv'), usecols=['mhc', 'pep', 'label'])
exe = os.path.join(os.path.abspath(a.mixmhc_dir), 'MixMHCpred')
parts = []
for mhc, g in d.groupby('mhc'):
    allele = re.sub(r'HLA-([ABC])(\d\d):(\d\d)', r'\1\2\3', mhc)
    peps = sorted(g.pep.unique())
    with tempfile.TemporaryDirectory() as t:
        inp, outp = os.path.join(t, 'in.txt'), os.path.join(t, 'out.txt')
        open(inp, 'w').write('\n'.join(peps) + '\n')
        r = subprocess.run([exe, '-i', inp, '-o', outp, '-a', allele], capture_output=True, text=True)
        if r.returncode or not os.path.exists(outp):
            sys.exit(f'MixMHCpred failed for {allele}: {r.stdout[-300:]} {r.stderr[-300:]}')
        s = pd.read_csv(outp, sep='\t', comment='#')
    s = s.rename(columns={'Peptide': 'pep', f'Score_{allele}': 'mixmhc3_score', f'%Rank_{allele}': 'mixmhc3_rank'})
    s = s[['pep', 'mixmhc3_score', 'mixmhc3_rank']]
    m = g.merge(s, on='pep', how='left'); m['mhc'] = mhc
    print(mhc, allele, len(peps), 'peptides', m.mixmhc3_score.isna().sum(), 'missing', flush=True)
    parts.append(m)
pd.concat(parts).to_csv(a.out, index=False)
print('wrote', a.out)
