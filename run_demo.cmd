@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================================
echo   PT05 - DASHBOARD PHAN TICH ^& DU BAO XE DAP CONG CONG
echo ==========================================================
echo.
set NEED_PIPELINE=0
if not exist "data\processed\hour_clean.csv" set NEED_PIPELINE=1
if not exist "outputs\models\rf_casual.pkl" set NEED_PIPELINE=1
if not exist "outputs\models\rf_registered.pkl" set NEED_PIPELINE=1
if "%NEED_PIPELINE%"=="1" (
    echo [!] Thieu du lieu da xu ly hoac mo hinh (.pkl). Dang chay pipeline...
    python -B run_all.py
)
echo [+] Dang khoi dong Streamlit Dashboard tai http://localhost:8501 ...
echo     (Nhan Ctrl + C trong cua so nay de tat server)
echo.
python -m streamlit run app.py
pause
