"""
老照片修复 - Web GUI
=====================
基于 Gradio，支持拖拽上传、参数调节、修复前后对比。

启动: python app.py
访问: http://localhost:7860
"""

import os
import time
import warnings
import tempfile
import numpy as np
import cv2
import torch
import gradio as gr
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

# ── 全局变量（延迟加载模型）───────────────────────────────────────
_upsampler_x4 = None
_upsampler_x2 = None
_face_enhancer_x4 = None
_face_enhancer_x2 = None

WEIGHT_DIR = Path(__file__).parent / "weights"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_URLS = {
    "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "GFPGANv1.4":        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
}


def ensure_weight(name: str) -> Path:
    filename = name + ".pth"
    path = WEIGHT_DIR / filename
    if path.exists():
        return path
    url = MODEL_URLS.get(name)
    if not url:
        raise FileNotFoundError(f"未知模型: {name}")
    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  [下载] {filename} from {url}")
    torch.hub.download_url_to_file(url, str(path), progress=True)
    return path


def get_models(scale: int, face_enhance: bool):
    """获取或创建模型实例（懒加载 + 缓存）"""
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    from gfpgan import GFPGANer

    global _upsampler_x4, _upsampler_x2, _face_enhancer_x4, _face_enhancer_x2

    if scale == 4:
        if _upsampler_x4 is None:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                            num_block=23, num_grow_ch=32, scale=4)
            model_path = ensure_weight("RealESRGAN_x4plus")
            _upsampler_x4 = RealESRGANer(
                scale=4, model_path=str(model_path), model=model,
                tile=400, tile_pad=10, pre_pad=0, half=True, gpu_id=0,
            )
        upsampler = _upsampler_x4

        if face_enhance:
            if _face_enhancer_x4 is None:
                gfpgan_path = ensure_weight("GFPGANv1.4")
                _face_enhancer_x4 = GFPGANer(
                    model_path=str(gfpgan_path), upscale=4, arch="clean",
                    channel_multiplier=2, bg_upsampler=_upsampler_x4,
                )
            return upsampler, _face_enhancer_x4
        return upsampler, None

    else:  # scale == 2
        if _upsampler_x2 is None:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                            num_block=23, num_grow_ch=32, scale=2)
            model_path = ensure_weight("RealESRGAN_x2plus")
            _upsampler_x2 = RealESRGANer(
                scale=2, model_path=str(model_path), model=model,
                tile=400, tile_pad=10, pre_pad=0, half=True, gpu_id=0,
            )
        upsampler = _upsampler_x2

        if face_enhance:
            if _face_enhancer_x2 is None:
                gfpgan_path = ensure_weight("GFPGANv1.4")
                _face_enhancer_x2 = GFPGANer(
                    model_path=str(gfpgan_path), upscale=2, arch="clean",
                    channel_multiplier=2, bg_upsampler=_upsampler_x2,
                )
            return upsampler, _face_enhancer_x2
        return upsampler, None


# ── 核心修复函数 ─────────────────────────────────────────────────
def restore(input_image, scale, face_enhance, fidelity, progress=gr.Progress()):
    """修复单张图片，返回 (修复后图片, 状态信息)"""
    if input_image is None:
        raise gr.Error("请先上传一张图片！")

    progress(0.1, desc="加载模型...")

    # Gradio 传入的是 numpy array (RGB)
    img_rgb = input_image
    h, w = img_rgb.shape[:2]

    # 转 BGR 给 OpenCV 系的模型
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    progress(0.3, desc="模型加载完成，开始修复...")
    upsampler, face_enhancer_model = get_models(scale, face_enhance)

    t0 = time.time()

    if face_enhancer_model is not None:
        _, _, output_bgr = face_enhancer_model.enhance(
            img_bgr, has_aligned=False, only_center_face=False,
            paste_back=True, weight=fidelity,
        )
    else:
        output_bgr, _ = upsampler.enhance(img_bgr, outscale=scale)

    elapsed = time.time() - t0
    oh, ow = output_bgr.shape[:2]

    progress(0.9, desc="保存结果...")

    # 转回 RGB 给 Gradio 显示
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

    # 同时保存到 output 目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = OUTPUT_DIR / f"restored_{timestamp}.png"
    cv2.imwrite(str(save_path), output_bgr)

    info = (
        f"✅ 修复完成！\n"
        f"原始尺寸: {w} × {h}\n"
        f"输出尺寸: {ow} × {oh} ({scale}x 放大)\n"
        f"人脸增强: {'开启' if face_enhance else '关闭'}"
        + (f" (保真度 {fidelity})" if face_enhance else "") + "\n"
        f"耗时: {elapsed:.1f} 秒\n"
        f"已保存: {save_path.name}"
    )

    progress(1.0, desc="完成！")
    return output_rgb, info


def restore_batch(input_files, scale, face_enhance, fidelity, progress=gr.Progress()):
    """批量修复多张图片"""
    if not input_files:
        raise gr.Error("请先上传图片！")

    results = []
    total = len(input_files)

    upsampler, face_enhancer_model = get_models(scale, face_enhance)

    for i, file_path in enumerate(input_files):
        progress((i + 0.5) / total, desc=f"修复中 [{i+1}/{total}]...")

        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            continue

        t0 = time.time()
        if face_enhancer_model is not None:
            _, _, output_bgr = face_enhancer_model.enhance(
                img_bgr, has_aligned=False, only_center_face=False,
                paste_back=True, weight=fidelity,
            )
        else:
            output_bgr, _ = upsampler.enhance(img_bgr, outscale=scale)

        elapsed = time.time() - t0

        basename = Path(file_path).stem
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_path = OUTPUT_DIR / f"{basename}_restored_{timestamp}.png"
        cv2.imwrite(str(save_path), output_bgr)
        results.append(str(save_path))

    progress(1.0, desc="全部完成！")
    info = f"✅ 批量修复完成！共 {len(results)} 张，结果保存在 output/ 目录"
    return results, info


# ── 构建 Gradio UI ───────────────────────────────────────────────
CUSTOM_CSS = """
.main-title {
    text-align: center;
    margin-bottom: 0.5em;
}
.main-title h1 {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2em;
    font-weight: 800;
}
.info-box {
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 0.9em;
    line-height: 1.6;
}
footer { display: none !important; }
"""

with gr.Blocks(
    title="老照片修复",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
    ),
) as app:

    gr.HTML("""
    <div class="main-title">
        <h1>📸 老照片修复工具</h1>
        <p style="color: #666; margin-top: -0.5em;">Real-ESRGAN 超分辨率 + GFPGAN 人脸增强 · RTX 4060 本地加速</p>
    </div>
    """)

    with gr.Tabs():
        # ── Tab 1: 单张修复（对比预览）──
        with gr.Tab("🖼️ 单张修复", id="single"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_img = gr.Image(
                        label="上传老照片",
                        type="numpy",
                        height=400,
                        sources=["upload", "clipboard"],
                    )
                    with gr.Group():
                        scale_radio = gr.Radio(
                            choices=[2, 4],
                            value=4,
                            label="放大倍数",
                            info="4x 效果更好，2x 速度更快",
                        )
                        face_check = gr.Checkbox(
                            value=True,
                            label="人脸增强",
                            info="开启后自动检测并修复所有人脸",
                        )
                        fidelity_slider = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.5, step=0.1,
                            label="人脸保真度",
                            info="越高越接近原图面貌，越低 AI 修复力度越大",
                            visible=True,
                        )
                    restore_btn = gr.Button(
                        "🚀 开始修复",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    output_img = gr.Image(
                        label="修复结果",
                        type="numpy",
                        height=400,
                        interactive=False,
                    )
                    status_text = gr.Textbox(
                        label="修复信息",
                        interactive=False,
                        lines=5,
                        elem_classes=["info-box"],
                    )

            # 人脸增强开关联动保真度滑块
            face_check.change(
                fn=lambda x: gr.update(visible=x),
                inputs=face_check,
                outputs=fidelity_slider,
            )

            restore_btn.click(
                fn=restore,
                inputs=[input_img, scale_radio, face_check, fidelity_slider],
                outputs=[output_img, status_text],
            )

        # ── Tab 2: 批量修复 ──
        with gr.Tab("📁 批量修复", id="batch"):
            with gr.Row():
                with gr.Column():
                    batch_input = gr.File(
                        label="上传多张老照片",
                        file_count="multiple",
                        file_types=["image"],
                        height=200,
                    )
                    with gr.Group():
                        batch_scale = gr.Radio(
                            choices=[2, 4], value=4,
                            label="放大倍数",
                        )
                        batch_face = gr.Checkbox(
                            value=True, label="人脸增强",
                        )
                        batch_fidelity = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.5, step=0.1,
                            label="人脸保真度",
                        )
                    batch_btn = gr.Button(
                        "🚀 批量修复",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column():
                    batch_gallery = gr.Gallery(
                        label="修复结果",
                        columns=3,
                        height=400,
                        object_fit="contain",
                    )
                    batch_status = gr.Textbox(
                        label="状态",
                        interactive=False,
                        lines=2,
                        elem_classes=["info-box"],
                    )

            batch_btn.click(
                fn=restore_batch,
                inputs=[batch_input, batch_scale, batch_face, batch_fidelity],
                outputs=[batch_gallery, batch_status],
            )

        # ── Tab 3: 使用说明 ──
        with gr.Tab("📖 使用说明", id="help"):
            gr.Markdown("""
## 使用说明

### 单张修复
1. 上传或粘贴一张老照片
2. 调整参数（放大倍数、人脸增强、保真度）
3. 点击「开始修复」
4. 修复结果会同时保存到 `output/` 目录

### 批量修复
1. 一次上传多张照片
2. 点击「批量修复」
3. 所有结果保存在 `output/` 目录

### 参数说明
| 参数 | 说明 |
|------|------|
| **放大倍数** | 4x 效果更好但更慢，2x 适合快速预览 |
| **人脸增强** | 开启后使用 GFPGAN 专门修复人脸，合照必开 |
| **人脸保真度** | 0 = AI 完全重建（更清晰但可能走样），1 = 完全保留原貌（更真实但增强较弱），**推荐 0.5~0.7** |

### 10+ 人合照建议
- 放大倍数选 **4x**
- 人脸增强 **开启**
- 保真度先试 **0.5**，如果觉得脸不像再调到 **0.7~0.8**
- 如果原图很大（>2000px），先试 **2x** 看效果

### 技术栈
- **Real-ESRGAN x4plus** — 整体超分辨率（腾讯 ARC 开源）
- **GFPGAN v1.4** — 人脸增强（腾讯 ARC 开源）
- **RTX 4060 + CUDA** — 本地 GPU 加速
            """)

    gr.HTML("""
    <div style="text-align: center; color: #999; font-size: 0.8em; padding: 1em;">
        Real-ESRGAN + GFPGAN · 本地运行 · 数据不上传
    </div>
    """)


# ── 启动 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,      # 自动打开浏览器
        show_error=True,
    )
