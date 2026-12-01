#!/bin/bash
# Section 4 matrix: the 45 five-seed grid sources at T = 2, 4, 8 under both codes, on CPU (inference only).
cd "$(dirname "$0")/../.."
# CK: folder holding the five-seed grid sources as mnist/ fmnist/ kmnist/qcfs_T{L}_s{seed}.pt
CK=${CK:?set CK to the checkpoint folder}
for L in 2 4 8; do
  python3 tier2/jobs.py windows --ckpt-root "$CK" --datasets fmnist kmnist mnist --L $L --Ts 2 4 8 \
    --encodings direct rate --out-dir results_v1_1/lxt_cpu --data-root ./data --allow-cpu
done
echo "LXT ALL DONE $(date -u)"
