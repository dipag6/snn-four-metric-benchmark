# MR604 tier 3 part D (28 Nov 2026). Waits for tier 3 (parts A to C) to finish, then evaluates the
# nine CIFAR-10 L x T sources under the gated pooling rule at T = 2, 4, 8, 16 (no training, about 1 h).
# Predictions: C:\MR604_v1\PREDICTIONS_tier3D.md, written before this run.
# Resumable: finished evaluations are skipped if this script is started again.
Set-Location C:\MR604_v1
. .\.venv\Scripts\Activate.ps1
$log = "C:\MR604_v1\tier3d_log.txt"
$prev = "C:\MR604_v1\tier3_log.txt"
function Note($m) { "== $m $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log }
function TierDone { (Test-Path $prev) -and ((Get-Content -Path $prev -Tail 5 -Encoding utf8) -match "== TIER3 ALL DONE") }
Note "D queued"
while (-not (TierDone)) { Start-Sleep -Seconds 120 }
Note "D start"
python tier2\lxt_gated.py --ckpt-root checkpoints_v1_1\lxt --Ls 2 4 8 --Ts 2 4 8 16 --seeds 42 123 789 --out-dir results_tier3\cifar10_lxt_gated --data-root .\data 2>&1 | Out-File -Append -Encoding utf8 $log
Note "D done"
