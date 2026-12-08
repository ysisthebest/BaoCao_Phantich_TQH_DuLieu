@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================================
echo   PT05 - DASHBOARD PHAN TICH ^& DU BAO XE DAP CONG CONG
echo ==========================================================
echo.
if not exist "data\processed\hour_clean.csv" (
    echo [!] Chua thay du lieu da xu ly. Dang chay pipeline lan dau...
    python run_all.py
)
echo [+] Dang khoi dong Streamlit Dashboard tai http://localhost:8501 ...
echo     (Nhan Ctrl + C trong cua so nay de tat server)
echo.
python -m streamlit run app.py
pause
