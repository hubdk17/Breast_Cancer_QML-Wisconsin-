@echo off
cd /d "%~dp0"
set OMP_NUM_THREADS=1
if not exist results\r2 mkdir results\r2
echo [1/3] Computing feature rankings (a few minutes)...
venv\Scripts\python.exe experiments\r2_pipeline.py rankings > results\r2\log_rankings.txt 2>&1
if errorlevel 1 (echo RANKINGS FAILED - see results\r2\log_rankings.txt & pause & exit /b 1)
echo [2/3] Classical baselines...
venv\Scripts\python.exe experiments\r2_pipeline.py classical > results\r2\log_classical.txt 2>&1
echo [3/3] Running all model fits (30-60 min, resumable; progress in results\r2\log_runs.txt)...
venv\Scripts\python.exe experiments\r2_pipeline.py runs > results\r2\log_runs.txt 2>&1
if errorlevel 1 (echo RUNS FAILED - see results\r2\log_runs.txt & pause & exit /b 1)
echo DONE > results\r2\DONE.txt
echo Finished. You can close this window.
pause
