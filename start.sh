#!/usr/bin/env bash
set -e

echo "============================================"
echo "  📸 老照片修复工具 - 一键部署"
echo "  Real-ESRGAN + GFPGAN · 本地 GPU 加速"
echo "============================================"
echo

# ── 检查 Python ──
if ! command -v python3 &>/dev/null; then
    echo "[错误] 未检测到 Python3，请先安装"
    echo "  Ubuntu/Debian: sudo apt install python3 python3-pip python3-venv"
    echo "  macOS: brew install python"
    exit 1
fi
echo "[OK] Python3 已安装: $(python3 --version)"

# ── 检查 GPU ──
if command -v nvidia-smi &>/dev/null; then
    echo "[OK] NVIDIA GPU 已检测到"
    GPU_AVAILABLE=1
else
    echo "[警告] 未检测到 NVIDIA GPU，将使用 CPU 模式（较慢）"
    GPU_AVAILABLE=0
fi

# ── 创建虚拟环境 ──
if [ ! -d "venv" ]; then
    echo
    echo "[安装] 创建虚拟环境..."
    python3 -m venv venv
fi
source venv/bin/activate
echo "[OK] 虚拟环境已激活"

# ── 安装依赖 ──
echo
echo "[安装] 检查并安装依赖..."

# PyTorch
if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    if [ "$GPU_AVAILABLE" = "1" ]; then
        echo "[安装] 安装 PyTorch + CUDA..."
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --quiet
    else
        echo "[安装] 安装 PyTorch (CPU)..."
        pip install torch torchvision --quiet
    fi
else
    echo "[OK] PyTorch + CUDA 已就绪"
fi

pip install -r requirements.txt --quiet
echo "[OK] 所有依赖已安装"

# ── 修复兼容性问题 ──
if ! python3 -c "from torchvision.transforms.functional_tensor import rgb_to_grayscale" 2>/dev/null; then
    echo "[修复] 修补 basicsr 兼容性问题..."
    python3 fix_compat.py
fi

# ── 创建目录 ──
mkdir -p input output weights

# ── 启动 ──
echo
echo "============================================"
echo "  ✅ 部署完成！正在启动 Web GUI..."
echo "  浏览器将自动打开 http://127.0.0.1:7860"
echo "  按 Ctrl+C 停止服务"
echo "============================================"
echo

python3 app.py
