# MR604 tier 3 (28 Nov 2026). Waits for the CIFAR-10 L x T run to finish, then runs
#   A  Fashion-MNIST L x T, ten more seeds          (about 3 h)
#   B  CIFAR-100, the five lost sources retrained   (about 6 h)
#   C  pooling-stage dose test on VGG-11 / CIFAR-10 (about 10 h)
# Predictions: C:\MR604_v1\PREDICTIONS_tier3.md, written before any of these runs.
# Resumable: finished runs and evaluations are skipped if this script is started again.
Set-Location C:\MR604_v1
. .\.venv\Scripts\Activate.ps1
$log = "C:\MR604_v1\tier3_log.txt"
$prev = "C:\MR604_v1\tier2_rtx_lxt_cifar_log.txt"
function Note($m) { "== $m $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log }
Note "tier3 queued"
while (-not (Test-Path $prev) -or -not (Select-String -Path $prev -Pattern "== LXT CIFAR DONE" -Quiet)) { Start-Sleep -Seconds 60 }
Note "tier3 start"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))" 2>&1 | Out-File -Append -Encoding utf8 $log

# A. Fashion-MNIST, ten more seeds at L = 2, 4, 8, then the L x T windows
$S10 = @(7, 21, 99, 202, 314, 555, 1001, 2024, 2718, 3141)
Note "A start"
python tier2\jobs.py qcfs-train --datasets fmnist --Ls 2 4 8 --seeds $S10 --out-dir results_tier3\fmnist_sources --ckpt-dir checkpoints_tier3\sources --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
foreach ($L in 2, 4, 8) {
  python tier2\jobs.py windows --ckpt-root checkpoints_tier3\sources --datasets fmnist --L $L --Ts 2 4 8 --seeds $S10 --encodings direct rate --out-dir results_tier3\fmnist_lxt --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
}
Note "A done"

# B. CIFAR-100: retrain the five lost sources, then both pooling rules on them
Note "B start"
python tier2\jobs.py cifar-train --dataset cifar100 --runs qcfs:8:789 qcfs:4:42 qcfs:4:123 qcfs:4:789 qcfs:2:789 --out-dir results_tier3\cifar100_rtx5070_retrained --ckpt-dir checkpoints_tier3\cifar100 --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
python tier2\jobs.py gated-eval --dataset cifar100 --nets 8:789 4:42 4:123 4:789 2:789 --src-ckpt-dir checkpoints_tier3\cifar100 --out-dir results_tier3\cifar100_rtx5070_gated --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
Note "B done"

# C. Pooling-stage dose test: k = 5 from the L = 8 sources of the L x T run, then k = 0, 1, 3 trained seed by seed
Note "C start"
python tier2\jobs.py poolmix --ks 5 --seeds 42 123 789 --T 8 --src-ckpt-dir checkpoints_v1_1\lxt\cifar10 --out-dir results_tier3\poolmix --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
foreach ($s in 42, 123, 789) {
  python tier2\jobs.py poolmix --ks 0 1 3 --seeds $s --T 8 --out-dir results_tier3\poolmix --ckpt-dir checkpoints_tier3\poolmix --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
}
Note "C done"
Note "TIER3 ALL DONE"
