# 📸 Photo Restore

**AI 老照片修复工具** — 本地运行，数据不上传

Real-ESRGAN 整体超分辨率 + GFPGAN 人脸增强，专治老照片模糊、多人合照人脸不清晰。

## ✨ 功能

- 🖼️ **4x / 2x 超分辨率** — 老照片放大不失真
- 👤 **AI 人脸增强** — 自动检测并修复所有人脸，10+ 人合照也能处理
- 🔄 **两步修复法** — 先超分再修脸，彻底解决合照中小脸变形/AI 标准脸的问题
- 🧠 **双引擎可选** — CodeFormer（推荐合照）/ GFPGAN（速度快）
- 🎛️ **保真度调节** — 在"还原原貌"和"AI 增强"之间自由平衡
- 🌐 **Web GUI** — 拖拽上传，一键修复，前后对比
- 📁 **批量处理** — 多张照片一次搞定
- 💻 **纯本地运行** — 照片不上传，隐私安全

## 🚀 一键部署

### 前置要求

- Python 3.10+
- NVIDIA GPU + CUDA（推荐，CPU 也能跑但很慢）

### Windows

```bash
git clone https://github.com/XR-stb/photo-restore.git
cd photo-restore
start.bat
```

### Linux / macOS

```bash
git clone https://github.com/XR-stb/photo-restore.git
cd photo-restore
chmod +x start.sh
./start.sh
```

脚本会自动：
1. 创建虚拟环境
2. 安装 PyTorch + CUDA
3. 安装所有依赖
4. 修复已知兼容性问题
5. 启动 Web GUI（自动打开浏览器）

### 手动安装

```bash
# 1. 安装 PyTorch (根据你的 CUDA 版本选择)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. 安装依赖
pip install -r requirements.txt

# 3. 修复兼容性问题（如果需要）
python fix_compat.py

# 4. 启动
python app.py
```

## 📖 使用方式

### Web GUI（推荐）

启动后访问 **http://127.0.0.1:7860**

1. 上传或粘贴老照片
2. 调整参数（放大倍数、人脸增强、保真度）
3. 点击「开始修复」
4. 结果自动保存到 `output/` 目录

### 命令行

```bash
# 默认两步修复 + CodeFormer（推荐合照）
python restore.py

# 处理单张
python restore.py --input photo.jpg

# 切换 GFPGAN 引擎
python restore.py --engine gfpgan

# 2倍放大（更快）
python restore.py --scale 2

# 调高保真度（更像原人）
python restore.py --fidelity 0.7

# 仅超分，不修复人脸
python restore.py --no-face-enhance

# 旧版一步修复模式（小脸可能变形）
python restore.py --one-pass
```

## 🔄 两步修复法

合照中人脸往往只有 20~50 像素，直接修复信息量不足，容易出现"AI 标准脸"。

**两步修复**的策略：
1. **先超分**：Real-ESRGAN 把整张图放大 4 倍（30px 的脸变成 120px）
2. **再修脸**：在大图上做人脸修复，此时信息量充足，结果更真实

| 模式 | 适用场景 |
|------|----------|
| 两步修复 ✅ | 多人合照、人脸 < 100px |
| 一步修复 | 单人照、人脸较大 |

## 🎛️ 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| 放大倍数 | 4x 效果更好，2x 速度更快 | 4x |
| 人脸增强 | 使用 GFPGAN 修复人脸，合照必开 | 开启 |
| 保真度 | 0 = AI 重建（更清晰），1 = 保留原貌（更真实） | 0.5 |
| 修复引擎 | CodeFormer（推荐合照），GFPGAN（速度快） | CodeFormer |
| 两步修复 | 先超分再修脸，解决小脸变形 | 开启 |

### 多人合照建议

- ✅ 两步修复**开启**
- 引擎选 **CodeFormer**
- 放大倍数选 **4x**
- 保真度先试 **0.5**，觉得脸不像再调到 **0.7~0.8**

## 📁 项目结构

```
photo-restore/
├── app.py              # Web GUI (Gradio)
├── restore.py          # 命令行修复脚本
├── fix_compat.py       # basicsr 兼容性修复
├── start.bat           # Windows 一键启动
├── start.sh            # Linux/macOS 一键启动
├── requirements.txt    # Python 依赖
├── input/              # 放入待修复照片
├── output/             # 修复结果输出
└── weights/            # 模型权重（首次运行自动下载）
```

## 🔧 技术栈

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) — 整体超分辨率
- [CodeFormer](https://github.com/sczhou/CodeFormer) — 人脸修复（推荐合照，更稳定）
- [GFPGAN](https://github.com/TencentARC/GFPGAN) — 人脸增强（腾讯 ARC 开源，速度快）
- [Gradio](https://gradio.app/) — Web GUI 框架
- PyTorch + CUDA — GPU 加速

## 📄 License

MIT
