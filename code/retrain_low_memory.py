#!/usr/bin/env python3
"""Low-memory retraining of HLAGroove-MCNN+Gate: the recipe of --mode train in reproduce_hlagroove_mcnn_v5_2.py, flank tensors built per fold.
Peaks near 4 GB (train mode held all five flank tensors at once and ran out of memory on an 8 GB machine); a 2-core CPU run took about 70 min.
With seed 42 the AUROCs were within 0.002 of the shipped checkpoint (results/retrain_seed42_check_output.txt).
Switches rebuild the network, input and loss variants of Tables 4 and S4; see the comments above the argument list.
Usage: python retrain_low_memory.py --data-dir DIR [--seed N] [--output FILE] [variant switches]
"""
import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
import reproduce_hlagroove_mcnn_v5_2 as R  # noqa: E402

N_FOLDS = 5
EPOCHS = 6
BATCH_SIZE = 1024
LEARNING_RATE = 2.2e-3
WEIGHT_DECAY = 2e-4
GROOVE_DROP_P = 0.10
GROOVE_POSITIONS = slice(14, 48)   # the 34 groove positions of the input tensor

# Scaffold of --input full365, taken from the notebook OuLab_Paper1_HLAGroove_v5_Contact_PanAllele_Executed.ipynb
# (not checked against UniProt).
SCAFFOLD = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRMYG"
    "CDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEAT"
    "LRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWEPSSQPTIPIVGIIAGLVLFGAVITG"
    "AVVAAVMWRRKSSDRKGGSYSQAASSDSAQGSDVSLTACKVMAVMAPRTLLLLLSGALALTQTWAG"
)[:365]


# Network variants (module-ablation rows of Table 4; parameter counts were checked against Table 4):
#   [1,3,5] SE:                    --kernels 1,3,5 --no-contact --no-flank-gate   (421,043 parameters)
#   [2,6,12,24,32] SE:             --no-contact --no-flank-gate                   (742,707)
#   [2,6,12,24,32], no SE:         --no-contact --no-flank-gate --no-se           (734,355)
#   [4,8,16,24] + contact:         --kernels 4,8,16,24 --no-flank-gate            (707,283)
#   [2,6,12,24,32] + contact:      --no-flank-gate                                (836,499)
#   full model:                    no switch                                      (846,845)
# Input variants (Table 4; same network without SE, contact module and gate, 734,355 parameters):
#   --input groove34 (default); --input none (peptide only: groove channels and their flag set to zero);
#   --input full365 (groove positions written into a 365-residue scaffold, averaged into 34 bins).
#   The binning follows the notebook above.
# Loss variants (Table S4; formulas of the notebook):
#   --loss uniform (default); --loss allele (allele-balanced weights: sqrt(mean allele count / allele count),
#   clipped to 0.5-2.2, computed on the training part of each fold);
#   --loss hard (those weights times 1.8 for decoys sharing allele, length, P2 and P-omega with a training ligand).
#   The notebook trained all its models with the 'hard' weights, whereas the manuscript tables are described as
#   uniform-BCE, so the notebook is an earlier version than the shipped tables.
# --seed sets the base seed (fold f uses seed + f). The five-seed runs (42, 100, 200, 300, 400) were done on a GPU;
# their logs are in results/ (see docs/REPRODUCIBILITY.md).


def parse_args():
    parser = argparse.ArgumentParser(description="Low-memory five-fold retraining of HLAGroove-MCNN+Gate.")
    parser.add_argument("--data-dir", required=True, help="Directory with baselines_el.csv and common_hla_sequence.csv.")
    parser.add_argument("--seed", type=int, default=R.SEED)
    parser.add_argument("--output", default="weights_retrained_5fold.pt")
    parser.add_argument("--kernels", default="2,6,12,24,32")
    parser.add_argument("--no-se", action="store_true")
    parser.add_argument("--no-contact", action="store_true")
    parser.add_argument("--no-flank-gate", action="store_true")
    parser.add_argument("--input", default="groove34", choices=["groove34", "none", "full365"])
    parser.add_argument("--loss", default="uniform", choices=["uniform", "allele", "hard"])
    return parser.parse_args()


def load_groove_sequences(data_dir):
    """Allele name -> 34 groove residues (IMGT table, then common_hla_sequence.csv)."""
    sequences = {}
    imgt = pd.read_csv(CODE_DIR + "/imgt_10286_groove34.csv")
    for row in imgt.itertuples():
        sequences[str(row.HLA).replace("*", "").strip()] = str(row.HLA_sequence).strip()
    for row in pd.read_csv(data_dir + "/common_hla_sequence.csv").itertuples():
        sequences[str(row.HLA).replace("*", "").strip()] = str(row.HLA_sequence).strip()
    return sequences


def groove_embeddings(sequences):
    return {
        allele: R.EMBED_49[np.array([R.AA_TO_IDX.get(c, 20) for c in seq[:34].ljust(34, "X")], dtype=np.int32)]
        for allele, seq in sequences.items()
    }


def groove_embeddings_full365(sequences):
    """Write the groove residues into the 365-residue scaffold and average the chain into 34 bins."""
    from hlagroove_mcnn_v5_model import GROOVE_34_POS
    edges = np.linspace(0, 365, 35, dtype=int)
    embeddings = {}
    for allele, seq in sequences.items():
        chain = list(SCAFFOLD)
        for i, pos in enumerate(GROOVE_34_POS):
            if i < len(seq) and (pos - 1) < len(chain):
                chain[pos - 1] = seq[i]
        emb = R.EMBED_49[np.array([R.AA_TO_IDX.get(c, 20) for c in chain], dtype=np.int32)]
        embeddings[allele] = np.stack([emb[edges[j]:edges[j + 1]].mean(axis=0) for j in range(34)]).astype(np.float32)
    return embeddings


def load_benchmark(data_dir):
    """Training pool (shuffled), test set and protein-disjoint fold of each training row."""
    base = pd.read_csv(data_dir + "/baselines_el.csv")
    base["mhc_clean"] = base["mhc"].map(R.normalize_hla_name)
    base["pep"] = base["pep"].astype(str).str.strip().str.upper()
    parity = base["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    test = base[(parity == 1) & (base["no_overlap"] == 1)].reset_index(drop=True)
    train = base[parity == 0].sample(frac=1.0, random_state=R.SEED).reset_index(drop=True)
    proteins = sorted(train["prot"].astype(str).unique())
    folds = train["prot"].astype(str).map({p: i % N_FOLDS for i, p in enumerate(proteins)}).values
    return train, test, folds


def loss_weights(sub, mode):
    """Per-row loss weights for the training part of one fold."""
    if mode == "uniform":
        return np.ones(len(sub), dtype=np.float32)
    counts = sub["mhc_clean"].value_counts().to_dict()
    mean_count = float(np.mean(list(counts.values())))
    weights = np.clip(np.array([np.sqrt(mean_count / max(counts[m], 1)) for m in sub["mhc_clean"]], dtype=np.float32), 0.5, 2.2)
    if mode == "allele":
        return weights
    ligands = sub[sub["label"] == 1]
    ligand_keys = set(zip(ligands["mhc_clean"], ligands["pep"].str.len(), ligands["pep"].str[1], ligands["pep"].str[-1]))
    shares_anchors = np.array(
        [(y == 0) and ((m, len(p), p[1], p[-1]) in ligand_keys) for m, p, y in zip(sub["mhc_clean"], sub["pep"], sub["label"])],
        dtype=bool,
    )
    return weights * np.where(shares_anchors, 1.8, 1.0).astype(np.float32)


def train_folds(train, test, folds, x_tr, pf_tr, x_te, pf_te, model_kwargs, loss_mode, seed, device, output):
    """Train the five fold models, building the flank tensors of one fold at a time.

    Returns (out-of-fold logits, list of test logits per fold, list of state dicts).
    """
    y_float = train["label"].values.astype(np.float32)
    oof = np.zeros(len(train), dtype=np.float32)
    test_logits, states = [], []
    for f in range(N_FOLDS):
        R.set_all_seeds(seed + f)
        flank_table = R.fit_flank_logodds_table(train[folds != f])
        fl_tr = R.encode_flank_bundle_v5(train, flank_table)
        fl_te = R.encode_flank_bundle_v5(test, flank_table)
        val_idx = np.where(folds == f)[0]
        train_idx = np.where(folds != f)[0]

        model = R.HLAGrooveMCNNv5(**model_kwargs).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        weights = loss_weights(train.iloc[train_idx].reset_index(drop=True), loss_mode)
        rng = np.random.default_rng(seed * 100 + f)
        model.train()
        for epoch in range(EPOCHS):
            order = rng.permutation(len(train_idx))
            for start in range(0, len(train_idx), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                rows = train_idx[batch]
                optimizer.zero_grad(set_to_none=True)
                logits = model(torch.from_numpy(x_tr[rows]).to(device), torch.from_numpy(pf_tr[rows]).to(device),
                               torch.from_numpy(fl_tr[rows]).to(device))
                loss = F.binary_cross_entropy_with_logits(
                    logits.float(), torch.from_numpy(y_float[rows]).to(device), reduction="none")
                (loss * torch.from_numpy(weights[batch]).to(device)).mean().backward()
                optimizer.step()
            scheduler.step()
            print("fold", f, "epoch", epoch, flush=True)
        oof[val_idx] = R.predict_logits_batched(model, x_tr[val_idx], pf_tr[val_idx], fl_tr[val_idx], device)
        test_logits.append(R.predict_logits_batched(model, x_te, pf_te, fl_te, device))
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
        del fl_tr, fl_te
        gc.collect()
        torch.save(states, output + ".partial")
    return oof, test_logits, states


def main():
    args = parse_args()
    model_kwargs = dict(
        kernels=tuple(int(k) for k in args.kernels.split(",")),
        use_se=not args.no_se,
        use_contact=not args.no_contact,
        use_flank_gate=not args.no_flank_gate,
        groove_drop_p=GROOVE_DROP_P,
    )
    print("variant", model_kwargs, "input", args.input, "loss", args.loss, flush=True)
    R.set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)

    sequences = load_groove_sequences(args.data_dir)
    if args.input == "full365":
        grooves = groove_embeddings_full365(sequences)
    else:
        grooves = groove_embeddings(sequences)
    train, test, folds = load_benchmark(args.data_dir)
    x_tr, pf_tr = R.encode_joint_tensors(train, grooves, False)
    x_te, pf_te = R.encode_joint_tensors(test, grooves, False)
    if args.input == "none":
        x_tr[:, :, GROOVE_POSITIONS] = 0
        x_te[:, :, GROOVE_POSITIONS] = 0

    oof, test_logits, states = train_folds(
        train, test, folds, x_tr, pf_tr, x_te, pf_te, model_kwargs, args.loss, args.seed, device, args.output)

    y_train = train["label"].values.astype(int)
    threshold = R.opt_mcc_threshold(y_train, 1 / (1 + np.exp(-oof)))
    test_scores = 1 / (1 + np.exp(-np.mean(test_logits, axis=0)))
    torch.save(states, args.output)
    np.save(args.output + ".te.npy", test_scores)
    print("thr", threshold)
    R.print_tiers(test, test_scores, threshold)


if __name__ == "__main__":
    main()
