# MR604 tier 2b: CIFAR-10 L x T grid on the RTX 5070 (27 Nov 2026).
# QCFS sources trained at L = 2, 4, 8 (seeds 42, 123, 789; one seed of every L first), then each
# source evaluated at T = 2, 4, 8, 16 under direct and rate input (spike max pooling, published code).
# Resumable: finished runs and evaluations are skipped if this script is started again.
Set-Location C:\MR604_v1
. .\.venv\Scripts\Activate.ps1
$log = "C:\MR604_v1\tier2_rtx_lxt_cifar_log.txt"
"== start $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))" 2>&1 | Out-File -Append -Encoding utf8 $log
python tier2\jobs.py cifar-train --dataset cifar10 --runs qcfs:2:42 qcfs:4:42 qcfs:8:42 qcfs:2:123 qcfs:4:123 qcfs:8:123 qcfs:2:789 qcfs:4:789 qcfs:8:789 --out-dir results_v1_1\cifar10_rtx5070_lxt_sources --ckpt-dir checkpoints_v1_1\lxt\cifar10 --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
foreach ($L in 2, 4, 8) {
  python tier2\jobs.py windows --ckpt-root checkpoints_v1_1\lxt --datasets cifar10 --L $L --Ts 2 4 8 16 --seeds 42 123 789 --encodings direct rate --out-dir results_v1_1\cifar10_rtx5070_lxt --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
}
"== LXT CIFAR DONE $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log
