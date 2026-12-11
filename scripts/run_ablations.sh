#!/usr/bin/env bash
# Runs the six network variants of Tables 4 and S12 that differ only in the network (the last is the full model), with five seeds each (30 trainings).
# Each training takes about 70 min on 2 CPU cores; on a GPU it is much faster (check that torch sees the GPU).
# Usage: bash scripts/run_ablations.sh /path/to/data_dir   (data_dir holds baselines_el.csv and common_hla_sequence.csv)
set -e
DATA=${1:?data dir}
mkdir -p runs
declare -A V
V[k135_se]="--kernels 1,3,5 --no-contact --no-flank-gate"
V[k2-32_se]="--no-contact --no-flank-gate"
V[k2-32_nose]="--no-se --no-contact --no-flank-gate"
V[k4-24_contact]="--kernels 4,8,16,24 --no-flank-gate"
V[k2-32_contact]="--no-flank-gate"
V[full]=""
for name in k135_se k2-32_se k2-32_nose k4-24_contact k2-32_contact full; do
  for seed in 42 100 200 300 400; do
    out=runs/${name}_seed${seed}
    [ -f $out.log ] && grep -q "Six-allele panel | Rare-anchor" $out.log && continue   # finished
    python code/retrain_low_memory.py --data-dir "$DATA" --seed $seed --output $out.pt ${V[$name]} > $out.log 2>&1
    rm -f $out.pt.partial $out.pt.te.npy
  done
done
python scripts/summarize_runs.py runs
