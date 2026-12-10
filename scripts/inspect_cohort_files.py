#!/usr/bin/env python3
"""Print the layout of candidate external-cohort CSV files so a cohort definition can be written from facts.

Usage: python scripts/inspect_cohort_files.py hiv_test.csv elispot_test.csv flu_a02_test.csv ...
For each file: shape, columns, first 3 rows, number of alleles (column mhc if present), peptide-length counts,
and the distinct values of any column whose name contains label, frequency, response, spot, immunogen or class (up to 12 shown).
Nothing is modified or written.
"""
import sys, os
import pandas as pd

for p in sys.argv[1:]:
    print('=' * 70); print(os.path.basename(p))
    d = pd.read_csv(p)
    print('shape', d.shape); print('columns', list(d.columns)); print(d.head(3).to_string())
    if 'mhc' in d: print('alleles', d['mhc'].nunique(), d['mhc'].value_counts().head(8).to_dict())
    if 'pep' in d: print('lengths', d['pep'].astype(str).str.len().value_counts().sort_index().to_dict(), 'duplicate (mhc,pep):', int(d.duplicated(['mhc', 'pep']).sum()) if 'mhc' in d else 'n/a')
    for c in d.columns:
        if any(k in c.lower() for k in ('label', 'frequency', 'response', 'spot', 'immunogen', 'class')):
            v = d[c].dropna()
            print(f'[{c}] dtype {d[c].dtype} n_unique {v.nunique()} min {v.min()} max {v.max()} values', sorted(v.unique())[:12])
