@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
echo ============================================================
echo   #04 打架斗殴（激烈肢体冲突）识别与人工复核提示系统
echo   100%% 本地离线运行 · 零人脸识别 · 仅作人工复核提示
echo ============================================================
echo 正在启动本地服务 http://127.0.0.1:8004 ...
start "" http://127.0.0.1:8004
python app.py
pause
