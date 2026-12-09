# Licences and third-party material

## What is under which licence

| Part of this repository | Licence |
|---|---|
| Source code (`code/`, `scripts/`, `notebooks/`, `.github/`) | MIT (see `LICENSE`) |
| Result tables and logs (`results/`) and the trained weights (`weights/`) | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |

Please cite the HLAGroove-MCNN manuscript (see `CITATION.cff`) when you use any of it.

## Third-party data and tools

- **MUNIS benchmark data.** The 24-allele MS-EL benchmark of Wohlwend et al. (Mendeley Data, doi: 10.17632/5w2zg5jn27.1) is published under CC BY 4.0 (checked on the Mendeley Data record). It is **not** redistributed here. The shipped weights were trained on it, and the result tables are derived from it; credit the original authors when you reuse them. The per-pair score files in `results/reference_tool_scores/` list benchmark peptides with predictor scores and are shared under the same terms.
- **IPD-IMGT/HLA.** `code/imgt_10286_groove34.csv` lists, for each allele, the residues at the 34 groove contact positions. It was extracted from IPD-IMGT/HLA protein sequences (Robinson et al.; https://www.ebi.ac.uk/ipd/imgt/hla/). The database is published under CC BY-ND (attribution, no derivatives) by the HLA Informatics Group. The release used is **not recorded**; the file holds 10,284 alleles, 459 of which are not in release 3.63 (January 2026). With a signal-peptide offset of 24 residues, 9,584 of the 9,649 alleles that are in that release and long enough give the same 34 residues; the other 65 differ and were not investigated. The authors should confirm with IPD support (https://www.ebi.ac.uk/ipd/) that sharing this extract is acceptable, or replace it with a script that rebuilds it from the official files.
- **NetMHCpan and MixMHCpred.** Their code and models are not included. Tables in `results/` contain only evaluation scores. They were rerun for Table S14 and only the resulting scores are shipped (`results/reference_tool_scores/`). Their own licences apply if you run them (MixMHCpred 3.0 needs a separate licence for for-profit use; check the current terms).
- **Python packages** (PyTorch, NumPy, pandas, scikit-learn) are installed from their own distributions under their own licences.
