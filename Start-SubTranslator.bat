@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   SubTranslator RS - Local Hybrid Subtitle Server (CUDA/CPU)
echo   Web UI: http://127.0.0.1:8765/
echo   (Giu cua so nay mo khi xem phim; dong cua so de tat server)
echo ============================================================
echo.
"%~dp0target\release\sub-server.exe" --host 127.0.0.1 --port 8765 --device auto
pause
