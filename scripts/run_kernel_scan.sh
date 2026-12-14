#!/usr/bin/env bash
# Kernel-width scan of Tables 5 and 6 (22 network configurations without the contact module and the gate),
# one training each (seed 42).
# Usage: bash scripts/run_kernel_scan.sh /path/to/data_dir   (data_dir holds baselines_el.csv and common_hla_sequence.csv)
# Uses a GPU if torch sees one. Logs go to scan/<name>_seed42.log; finished logs are skipped. Existing logs of the
# ablation script (runs/k135_se_seed42.log, runs/k2-32_se_seed42.log) are copied instead of retrained.
set -e
DATA=${1:?data dir}
FINISHED_MARKER="Six-allele panel | Rare-anchor"   # last tier line a finished run prints

# Kernel widths of each configuration: 13 single widths, then 9 multi-width sets
declare -A KERNELS
NAMES=()
for k in 1 2 3 4 5 6 8 12 16 24 32 36 48; do
  KERNELS[single_k$k]="$k"
  NAMES+=(single_k$k)
done
add() { NAMES+=("$1"); KERNELS[$1]="$2"; }
add multi_1-3 "1,3"
add multi_3-5 "3,5"
add k135_se "1,3,5"
add multi_2-4-6 "2,4,6"
add multi_2-4-8-16 "2,4,8,16"
add multi_4-8-16-24 "4,8,16,24"
add multi_2-4-8-16-24 "2,4,8,16,24"
add k2-32_se "2,6,12,24,32"
add multi_1-2-4-8-12-16-24-32 "1,2,4,8,12,16,24,32"

mkdir -p scan
for n in k135_se k2-32_se; do [ -f "runs/${n}_seed42.log" ] && cp -n "runs/${n}_seed42.log" scan/; done
for name in "${NAMES[@]}"; do
  out=scan/${name}_seed42
  # skip runs that finished earlier, so the script can be restarted
  [ -f "$out.log" ] && grep -q "$FINISHED_MARKER" "$out.log" && continue
  python code/retrain_low_memory.py --data-dir "$DATA" --seed 42 --output "$out.pt" --kernels ${KERNELS[$name]} --no-contact --no-flank-gate > "$out.log" 2>&1
  rm -f "$out.pt" "$out.pt.partial" "$out.pt.te.npy"
done
python scripts/summarize_scan.py scan
