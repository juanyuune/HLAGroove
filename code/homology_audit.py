"""Homology audit of the source-protein-disjoint test set (Table S1).

Flags test peptides that resemble the training pool: identity >= 0.75, a shared 7-mer, or an identical flank pair.
Usage: python homology_audit.py --data-dir /path/to/dir_with_baselines_el.csv   (takes several minutes)
Expected: 152 ligands at identity >= 0.75, 75 sharing a 7-mer, 201 pairs (25 ligands) with an identical flank pair;
purged subset 98,439 pairs, 3,126 ligands (94.41%).
"""
import argparse
import collections
import os
import time

import numpy as np
import pandas as pd

MIN_IDENTITY = 0.75   # identity at or above this is flagged
KMER = 7              # length of the shared stretch that is flagged
MAX_LENGTH_GAP = 3    # only training ligands within this many residues of the test length are compared


def load_split(data_dir):
    """Training pool = even source-protein parity; test = odd parity with no_overlap == 1."""
    data = pd.read_csv(os.path.join(data_dir, "baselines_el.csv"))
    parity = data.prot.astype(str).apply(lambda name: sum(map(ord, name)) % 2)
    train = data[parity == 0]
    test = data[(parity == 1) & (data.no_overlap == 1)].reset_index(drop=True)
    return train, test


def kmers(peptide):
    return (peptide[i:i + KMER] for i in range(len(peptide) - KMER + 1))


def flank_pairs(table):
    return list(zip(table.left.fillna("").astype(str), table.right.fillna("").astype(str)))


def ligands_by_length(ligands):
    """Group training ligands by length; each group is a (n, length) array of character codes."""
    groups = collections.defaultdict(list)
    for peptide in ligands:
        groups[len(peptide)].append(np.frombuffer(peptide.encode(), dtype=np.uint8))
    return {length: np.array(rows) for length, rows in groups.items()}


def best_identity(peptide, ligands_of_length):
    """Best ungapped identity to any training ligand, over all offsets.

    Matches are divided by the longer of the two lengths.
    """
    x = np.frombuffer(peptide.encode(), dtype=np.uint8)
    best = 0.0
    for length, ligands in ligands_of_length.items():
        if abs(length - len(x)) > MAX_LENGTH_GAP:
            continue
        if len(x) <= length:
            for offset in range(length - len(x) + 1):
                best = max(best, (ligands[:, offset:offset + len(x)] == x).sum(1).max() / length)
        else:
            for offset in range(len(x) - length + 1):
                best = max(best, (ligands == x[offset:offset + length]).sum(1).max() / len(x))
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    train, test = load_split(args.data_dir)
    train_ligands = sorted(train[train.label == 1].pep.astype(str).str.upper().unique())
    test_peptides = test.pep.astype(str).str.upper()

    # Check 2: any 7-mer shared with a training ligand
    train_kmers = {k for peptide in train_ligands for k in kmers(peptide)}
    shares_kmer = test_peptides.apply(lambda p: any(k in train_kmers for k in kmers(p))).values

    # Check 3: the same pair of 5-residue flanks occurs in the training pool
    train_flanks = set(flank_pairs(train))
    same_flanks = np.array([pair in train_flanks for pair in flank_pairs(test)])

    # Check 1: identity to the training ligands (repeated peptides are computed once)
    ligands_of_length = ligands_by_length(train_ligands)
    identity_cache = {}
    start = time.time()
    identity = []
    for peptide in test_peptides:
        if peptide not in identity_cache:
            identity_cache[peptide] = best_identity(peptide, ligands_of_length)
        identity.append(identity_cache[peptide])
    identity = np.array(identity)

    is_ligand = test.label.values == 1
    print(f"time {time.time() - start:.0f} s")
    print(f"ligands with identity >= {MIN_IDENTITY}:", int((identity[is_ligand] >= MIN_IDENTITY).sum()))
    print("ligands sharing a 7-mer:", int(shares_kmer[is_ligand].sum()))
    print("pairs / ligands with identical flank pair:", int(same_flanks.sum()), int(same_flanks[is_ligand].sum()))
    flagged = shares_kmer | (identity >= MIN_IDENTITY) | same_flanks
    kept_ligands = is_ligand & ~flagged
    print("purged subset pairs:", int(len(test) - flagged.sum()), " ligands:", int(kept_ligands.sum()),
          f"({kept_ligands.sum() / is_ligand.sum():.2%})")


if __name__ == "__main__":
    main()
