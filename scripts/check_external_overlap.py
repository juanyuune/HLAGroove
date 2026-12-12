"""Overlap of the stability-assay set and the first influenza A scan (Tables 7 and 8) with the training pool.

Training pool = baselines_el.csv rows whose source-protein parity (sum of character codes mod 2) is 0, as in the
reproduction scripts. Reports peptide-allele pairs, peptides and source proteins shared with the training pool.
Usage: python scripts/check_external_overlap.py --data-dir DIR   (DIR holds baselines_el.csv, stability_test.csv,
baselines_flu_a11_a.csv). Reads files only; trains and scores nothing.
"""
import argparse, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--data-dir', required=True); D = ap.parse_args().data_dir
b = pd.read_csv(D + '/baselines_el.csv')
tr = b[b['prot'].astype(str).apply(lambda s: sum(ord(c) for c in s) % 2) == 0]
pairs = set(zip(tr.mhc, tr.pep)); peps = set(tr.pep); prots = set(tr.prot.astype(str))
print(f'training pool: {len(tr)} rows, {int((tr.label == 1).sum())} ligands')
s = pd.read_csv(D + '/stability_test.csv'); s = s[(s.pep.str.len() >= 8) & (s.pep.str.len() <= 11)]
f = pd.read_csv(D + '/baselines_flu_a11_a.csv')
for name, d, pos in (('stability (8-11-mers)', s, (s.label > 0.5)), ('influenza A scan a', f, (f.label == 1))):
    inpair = [p in pairs for p in zip(d.mhc, d.pep)]
    pl = int((pd.Series(inpair, index=d.index) & pos).sum())
    print(f'{name}: {len(d)} rows, {int(pos.sum())} positives | pairs in training: {sum(inpair)} (positives among them: {pl}) '
          f'| peptides in training (any allele): {int(d.pep.isin(peps).sum())} | rows with a source protein in training: {int(d.prot.astype(str).isin(prots).sum())}')
