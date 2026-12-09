"""Homology audit of the source-protein-disjoint test set (Table S1 in the manuscript).

For every test peptide, three checks against the training pool are made:
  1. identity: best ungapped alignment over all offsets to any training ligand whose length
     differs by at most 3; matches divided by the LONGER of the two lengths (>= 0.75 is flagged);
  2. any 7-mer shared with a training ligand;
  3. identical 5-residue N- and C-terminal flank pair seen in training.
Test pairs flagged by (1), (2) or (3) form the purged subset. Counts are printed for ligands and pairs.
Expected on the shipped data: 152 ligands with identity >= 0.75, 75 sharing a 7-mer,
201 pairs (25 ligands) with an identical flank pair; purged subset 98,439 pairs, 3,126 ligands (94.41%).

Usage:  python homology_audit.py --data-dir /path/to/dir_with_baselines_el.csv   (takes several minutes)
"""
import argparse, collections, os, time
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.data_dir, "baselines_el.csv"))
    par = d.prot.astype(str).apply(lambda s: sum(map(ord, s)) % 2)
    te = d[(par == 1) & (d.no_overlap == 1)].reset_index(drop=True)
    tr = d[par == 0]
    trl = sorted(tr[tr.label == 1].pep.astype(str).str.upper().unique())
    k7 = {p[i:i + 7] for p in trl for i in range(len(p) - 6)}
    peps = te.pep.astype(str).str.upper()
    s7 = peps.apply(lambda p: any(p[i:i + 7] in k7 for i in range(len(p) - 6))).values
    fl = set(zip(tr.left.fillna("").astype(str), tr.right.fillna("").astype(str)))
    fm = np.array([(l, r) in fl for l, r in zip(te.left.fillna("").astype(str), te.right.fillna("").astype(str))])
    bylen = collections.defaultdict(list)
    for p in trl:
        bylen[len(p)].append(np.frombuffer(p.encode(), dtype=np.uint8))
    bylen = {k: np.array(v) for k, v in bylen.items()}
    cache = {}

    def ident(p):
        if p in cache:
            return cache[p]
        x = np.frombuffer(p.encode(), dtype=np.uint8)
        best = 0.0
        for L, M in bylen.items():
            if abs(L - len(x)) > 3:
                continue
            if len(x) <= L:
                for o in range(L - len(x) + 1):
                    best = max(best, (M[:, o:o + len(x)] == x).sum(1).max() / L)
            else:
                for o in range(len(x) - L + 1):
                    best = max(best, (M == x[o:o + L]).sum(1).max() / len(x))
        cache[p] = best
        return best

    t = time.time()
    ids = np.array([ident(p) for p in peps])
    lig = te.label.values == 1
    print(f"time {time.time() - t:.0f} s")
    print("ligands with identity >= 0.75:", int((ids[lig] >= .75).sum()))
    print("ligands sharing a 7-mer:", int(s7[lig].sum()))
    print("pairs / ligands with identical flank pair:", int(fm.sum()), int(fm[lig].sum()))
    rem = s7 | (ids >= .75) | fm
    print("purged subset pairs:", int(len(te) - rem.sum()), " ligands:", int((lig & ~rem).sum()),
          f"({(lig & ~rem).sum() / lig.sum():.2%})")


if __name__ == "__main__":
    main()
