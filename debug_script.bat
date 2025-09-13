@echo off
set PYTHONUNBUFFERED=1
python -m trace --trace generate_pde_data.py > debug_output.txt 2>&1
type debug_output.txt
pause
