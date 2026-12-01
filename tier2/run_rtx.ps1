<#
  MR604 tier 2 -- the MNIST-family jobs on the RTX 5070 laptop.

  Run from the repository root (the v1.0 clone of snn-four-metric-benchmark) with
  this tier2 folder copied in, in the PowerShell window where the CUDA venv is active:

      powershell -ExecutionPolicy Bypass -File .\tier2\run_rtx.ps1 -DataRoot D:\path\to\data

  -DataRoot is the folder that holds MNIST\, FashionMNIST\ and KMNIST\ (raw files).
  Leave it out and torchvision downloads the three datasets into .\data the first time.

  Resumable: if the laptop sleeps or the window closes, run the same line again.
  Finished runs are skipped; an interrupted run continues from its last epoch.
#>
param(
  [string]$DataRoot = ".\data",
  [string]$Python = "python",
  [switch]$SkipAvgPool,
  [switch]$SkipStbpDirect
)
$ErrorActionPreference = "Continue"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = "tier2_rtx_log_$stamp.txt"

Write-Host "== 1. environment"
& $Python -c "import torch,sys; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'no GPU'); sys.exit(0 if ok else 1)"
if ($LASTEXITCODE -ne 0) {
  Write-Host "No CUDA GPU visible. Activate the venv with the cu128 build of torch (see RUN_ON_5070.md) and retry."
  exit 1
}
git describe --tags --always --dirty
& $Python run.py verify --dataset mnist
if ($LASTEXITCODE -ne 0) { Write-Host "Operation-count check FAILED -- stop and send me the output."; exit 1 }

if (-not $SkipAvgPool) {
  Write-Host "== 2. job D: average-pooling ablation, 45 sources (about 5-7 hours)"
  & $Python tier2\jobs.py avgpool --data-root $DataRoot 2>&1 | Tee-Object -FilePath $log -Append
}
if (-not $SkipStbpDirect) {
  Write-Host "== 3. job E: direct-input direct training at T = 8, 15 runs (about 7 hours)"
  & $Python tier2\jobs.py stbp-direct --Ts 8 --data-root $DataRoot 2>&1 | Tee-Object -FilePath $log -Append
}

Write-Host "== done. New records are in .\results_v1_1\  -- log: $log"
Write-Host "Nothing to send: tell Claude it has finished and it will read the folder."
