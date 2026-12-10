@echo off
:loop
python scripts/run_eval.py
if %errorlevel%==0 goto done
echo not finished, waiting 3 minutes then resuming from cache...
ping -n 181 127.0.0.1 >nul
goto loop
:done
echo ALL DONE - see RESULTS.md