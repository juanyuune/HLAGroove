# HLAGroove-MCNN

Code, checkpoints and result tables for **Anchor-matched decoys reveal a two-position shortcut in HLA class I presentation benchmarks**. The model is called HLAGroove-MCNN.

Authors: Juan Peter Timothy Yuune, Van The Le, Dinh-Quy Nguyen, Duc-Loc Nguyen, Yu-Yen Ou (corresponding author: yien@saturn.yzu.edu.tw), Yuan Ze University, Taiwan.

The model reads a peptide and the 34 contact residues of the HLA groove as one 52 × 48 tensor, applies multi-window convolutions, and adds a gate for the five flanking residues on each side of the peptide (HLAGroove-MCNN+Gate, 846,845 parameters, no protein language model).

## Repository layout

| Path | Content |
|---|---|
| `code/` | Model (`hlagroove_mcnn_v5_model.py`), evaluation and training (`reproduce_hlagroove_mcnn_v5_2.py`), homology audit, external-set scoring |
| `scripts/` | Ablation runs, reference-tool scoring (MixMHCpred 3.0, NetMHCpan-4.2), table builders |
| `weights/` | Five fold models of HLAGroove-MCNN+Gate (list of state dictionaries) |
| `results/` | Every manuscript table as CSV (`Table1`-`Table8`, `TableS1`-`TableS14`), `All_Tables.xlsx` and run logs |
| `data/` | Notes on the external sets (the data are not included) |
| `notebooks/` | Notebook that builds the model and shows result tables; it does not retrain |

A file-by-file list is in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Requirements

Python 3 with PyTorch, NumPy, pandas and scikit-learn (`requirements.txt`, unpinned; the versions below are listed in `requirements-tested.txt`). Versions of the original training runs were not recorded. The evaluation was checked with Python 3.13.18, PyTorch 2.15.0 (CPU), NumPy 2.5.3, pandas 3.0.5 and scikit-learn 1.9.1.

## Data

The benchmark is the public MUNIS 24-allele MS-EL set (Mendeley Data, doi: 10.17632/5w2zg5jn27.1). It is not included here. The script expects a directory with `baselines_el.csv` (peptide, allele, label, source protein, flanks, `no_overlap` and the reference-tool scores) and `common_hla_sequence.csv` (optional for `reproduce_hlagroove_mcnn_v5_2.py`, required by the other scripts); check the file names against the Mendeley record before use. The dataset is published under CC BY 4.0 (checked on the Mendeley record); credit the original authors if you redistribute any part of it.

## Usage

```
python code/reproduce_hlagroove_mcnn_v5_2.py --data-dir /path/to/data --mode eval
python code/reproduce_hlagroove_mcnn_v5_2.py --data-dir /path/to/data --mode train
```

`eval` loads the checkpoints, sets the threshold on out-of-fold training scores and prints sensitivity, specificity, accuracy, MCC, AUROC and AUPRC for the standard, anchor-matched and rare-anchor tiers, on the six-allele panel and on all 24 alleles. Its output for the shipped checkpoint agrees with the HLAGroove-MCNN+Gate rows of `results/Table2_Three_Tiers_Panel.csv` and `results/TableS8_All24_Tiers.csv` (see `results/reproduction_check_eval_output.txt`; a CPU run takes about five minutes).

`train` trains five protein-disjoint folds with seed 42 and unweighted binary cross-entropy and saves to `--output` (default `weights_retrained_5fold.pt`; the shipped checkpoint is never overwritten). `--mode train` needs more than 8 GB of RAM; `code/retrain_low_memory.py` peaks near 4 GB and has the same recipe. A retraining with seed 42 gave all six tier AUROCs within 0.002 of the shipped checkpoint (`results/retrain_seed42_check_output.txt`).

`python code/smoke_test.py` runs without any data and takes about 10 seconds. The scripts that reproduce the other tables, and what was and was not rerun for this release, are listed in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Licence and citation

Code is released under the MIT licence (`LICENSE`). The result tables, logs and trained weights are released under CC BY 4.0. Third-party data and tools, and the status of the IPD-IMGT/HLA extract, are described in `NOTICE.md`. A machine-readable citation is in `CITATION.cff`; the full reference will be added when the manuscript is published.
