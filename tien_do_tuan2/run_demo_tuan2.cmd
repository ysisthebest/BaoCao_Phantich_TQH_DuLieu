@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ==========================================================
echo   PT05 - DEMO TIEN DO TUAN 2 (NHOM 02 - D18CNPM5)
echo ==========================================================
python -m streamlit run tien_do_tuan2/demo_tuan2.py
pause
