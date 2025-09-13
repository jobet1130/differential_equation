@echo off
python generate_pde_data.py > output.txt 2>&1
type output.txt
pause
