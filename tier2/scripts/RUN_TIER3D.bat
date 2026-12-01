@echo off
cd /d C:\MR604_v1
echo MR604 tier 3 part D: waits for tier 3 to finish, then evaluates the CIFAR-10 L x T sources under the gated rule (about 1 h).
echo Leave this window open. Log: C:\MR604_v1\tier3d_log.txt
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\MR604_v1\run_tier3d.ps1"
echo.
echo Part D finished. Results: C:\MR604_v1\results_tier3\cifar10_lxt_gated
pause
