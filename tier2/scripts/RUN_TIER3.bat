@echo off
cd /d C:\MR604_v1
echo MR604 tier 3: waits for the CIFAR-10 run to finish, then runs three experiments (about 19 h).
echo Leave this window open and the laptop plugged in. Log: C:\MR604_v1\tier3_log.txt
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\MR604_v1\run_tier3.ps1"
echo.
echo Tier 3 finished. Results: C:\MR604_v1\results_tier3
pause
