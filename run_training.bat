@echo off
chcp 65001 >nul
cd /d %~dp0

REM 一键训练脚本：抽取关键点 -> 构造样本 -> 训练 LSTM
REM 用法：双击本文件即可（需先 pip install -r requirements.txt 建好 venv）

REM 兼容两种常见目录名：.venv（README 推荐）/ venv
set "VENV_DIR=.venv"
if not exist ".venv\Scripts\activate.bat" if exist "venv\Scripts\activate.bat" set "VENV_DIR=venv"
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [错误] 没找到虚拟环境，请先按 README 创建 .venv 并安装依赖。
    pause
    exit /b 1
)
call "%VENV_DIR%\Scripts\activate.bat"

if not exist results mkdir results
set LOG=results\train_run.log
echo ======================================== > %LOG%
echo  开始训练: %date% %time% >> %LOG%
echo  数据集: ..\datasets\UR_Fall >> %LOG%
echo ======================================== >> %LOG%

echo [1/3] 抽取关键点（YOLOv8-pose，CPU）...
python data\extract_keypoints.py --src ..\datasets\UR_Fall\videos --dst ..\datasets\UR_Fall\keypoints --device cpu >> %LOG% 2>&1
if errorlevel 1 goto FAIL
echo STEP1_EXTRACT_OK >> %LOG%

echo [2/3] 构造训练样本（滑窗30/步长15，默认开启坐标中心化去相机偏差）...
python data\prepare_dataset.py --kp-dir ..\datasets\UR_Fall\keypoints --out model\weights\dataset.npz >> %LOG% 2>&1
if errorlevel 1 goto FAIL
echo STEP2_PREPARE_OK >> %LOG%

echo [3/3] 训练 LSTM（固定随机种子 + 早停；类别加权/增广默认关闭以压低误报）...
python model\train_lstm.py --data model\weights\dataset.npz --out model\weights\lstm_fall.pt --epochs 80 --hidden 64 --seed 42 >> %LOG% 2>&1
if errorlevel 1 goto FAIL
echo STEP3_TRAIN_OK >> %LOG%

echo 说明：GMDCSA24 可加 --kp-dir ..\datasets\GMDCSA24\keypoints 合并，
echo       但本项目实测小 LSTM 合并两个相机视角后 F1 反而下降，
echo       所以默认只用 UR_Fall；合并数据集另存为 dataset_merged.npz 备用。
echo       网页端「一键训练」会走同一条链路，并自动备份/替换权重。

echo ======================================== >> %LOG%
echo  训练完成！权重: model\weights\lstm_fall.pt >> %LOG%
echo ======================================== >> %LOG%
echo 训练完成，详见 %LOG%
goto END

:FAIL
echo [失败] 某步骤出错，请打开 %LOG% 查看详情。
echo ======================================== >> %LOG%
echo  [失败] 训练中断 >> %LOG%

:END
pause
