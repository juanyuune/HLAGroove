#!/usr/bin/env bash
# Kernel-width scan of Tables 5 and 6 (22 network configurations without the contact module and the gate), one training each (seed 42).
# Usage: bash scripts/run_kernel_scan.sh /path/to/data_dir   (data_dir holds baselines_el.csv and common_hla_sequence.csv)
# Uses a GPU if torch sees one. Logs go to scan/<name>_seed42.log; finished logs are skipped. Existing logs of the
# ablation script (runs/k135_se_seed42.log, runs/k2-32_se_seed42.log) are copied instead of retrained.
set -e
DATA=${1:?data dir}
mkdir -p scan
for n in k135_se k2-32_se; do [ -f runs/${n}_seed42.log ] && cp -n runs/${n}_seed42.log scan/; done
declare -A V
for k in 1 2 3 4 5 6 8 12 16 24 32 36 48; do V[single_k$k]="$k"; done
V[multi_1-3]="1,3"; V[multi_3-5]="3,5"; V[k135_se]="1,3,5"; V[multi_2-4-6]="2,4,6"; V[multi_2-4-8-16]="2,4,8,16"
V[multi_4-8-16-24]="4,8,16,24"; V[multi_2-4-8-16-24]="2,4,8,16,24"; V[k2-32_se]="2,6,12,24,32"; V[multi_1-2-4-8-12-16-24-32]="1,2,4,8,12,16,24,32"
for name in "${!V[@]}"; do
  out=scan/${name}_seed42
  [ -f $out.log ] && grep -q "Six-allele panel | Rare-anchor" $out.log && continue
  python code/retrain_low_memory.py --data-dir "$DATA" --seed 42 --output $out.pt --kernels ${V[$name]} --no-contact --no-flank-gate > $out.log 2>&1
  rm -f $out.pt $out.pt.partial $out.pt.te.npy
done
python scripts/summarize_scan.py scan
