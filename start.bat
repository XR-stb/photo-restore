@echo off
chcp 65001 >nul 2>&1
title 老照片修复工具

echo ============================================
echo   📸 老照片修复工具 - 一键部署
echo   Real-ESRGAN + GFPGAN · 本地 GPU 加速
echo ============================================
echo.

:: ── 检查 Python ──
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [OK] Python 已安装

:: ── 检查 GPU ──
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [警告] 未检测到 NVIDIA GPU，将使用 CPU 模式（会比较慢）
) else (
    echo [OK] NVIDIA GPU 已检测到
)

:: ── 创建虚拟环境（可选，推荐）──
if not exist "venv" (
    echo.
    echo [安装] 创建虚拟环境...
    python -m venv venv
    if errorlevel 1 (
        echo [警告] 虚拟环境创建失败，将使用全局 Python
        goto :install_deps
    )
)

:: 激活虚拟环境
call venv\Scripts\activate.bat

:install_deps
:: ── 安装依赖 ──
echo.
echo [安装] 检查并安装依赖...

:: 先装 PyTorch (CUDA 12.4)
python -c "import torch; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    echo [安装] 安装 PyTorch + CUDA...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --quiet
) else (
    echo [OK] PyTorch + CUDA 已就绪
)

:: 安装其他依赖
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络连接
    pause
    exit /b 1
)
echo [OK] 所有依赖已安装

:: ── 修复已知兼容性问题 ──
python -c "from torchvision.transforms.functional_tensor import rgb_to_grayscale" >nul 2>&1
if errorlevel 1 (
    echo [修复] 修补 basicsr 兼容性问题...
    python fix_compat.py
)

:: ── 创建目录 ──
if not exist "input" mkdir input
if not exist "output" mkdir output
if not exist "weights" mkdir weights

:: ── 启动 ──
echo.
echo ============================================
echo   ✅ 部署完成！正在启动 Web GUI...
echo   浏览器将自动打开 http://127.0.0.1:7860
echo   按 Ctrl+C 停止服务
echo ============================================
echo.

python app.py

pause
