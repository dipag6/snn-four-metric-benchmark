@echo off
cd /d C:\MR604_v1
echo MR604 tier 2b: CIFAR-10 L x T grid. Leave this window open. Log: C:\MR604_v1\tier2_rtx_lxt_cifar_log.txt
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\MR604_v1\run_lxt_cifar.ps1"
echo.
echo Finished. Results: C:\MR604_v1\results_v1_1\cifar10_rtx5070_lxt
pause
