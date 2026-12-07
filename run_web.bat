@echo off
chcp 65001 >nul
cd /d %~dp0

REM 一键启动网页控制台（本地 Windows）
REM 先按 README 建好 .venv 并安装 requirements.txt，再双击本文件。
REM 可选：把下一行的 your_token 换成自己的口令再启动，即可开启 API 鉴权。

REM 兼容两种常见目录名：.venv（README 推荐）/ venv
set "VENV_DIR=.venv"
if not exist ".venv\Scripts\activate.bat" if exist "venv\Scripts\activate.bat" set "VENV_DIR=venv"
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [错误] 没找到虚拟环境，请先按 README 创建 .venv 并安装依赖。
    pause
    exit /b 1
)
call "%VENV_DIR%\Scripts\activate.bat"

REM set FALLDET_TOKEN=your_token

echo ============================================================
echo  正在启动网页端，请保持本窗口不要关闭
echo  启动后浏览器打开: http://localhost:8000
echo  摄像头模式在 localhost 下可正常使用
echo ============================================================
python serve.py --host 127.0.0.1 --port 8000
pause
