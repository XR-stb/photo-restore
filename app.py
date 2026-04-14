"""
老照片修复 - Web GUI
=====================
基于 Gradio，支持拖拽上传、参数调节、修复前后对比。
支持两步修复法 + CodeFormer/GFPGAN 双引擎。

启动: python app.py
访问: http://localhost:7860
"""

import os
import time
import warnings
import numpy as np
import cv2
import torch
import gradio as gr
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

from restore import (
    create_upsampler,
    restore_two_pass,
    restore_one_pass,
    ensure_weight,
)

# ── 全局缓存 ─────────────────────────────────────────────────────
_upsamplers = {}
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def get_upsampler(scale: int):
    if scale not in _upsamplers:
        _upsamplers[scale] = create_upsampler(scale)
    return _upsamplers[scale]


# ── 核心修复函数 ─────────────────────────────────────────────────
def restore(input_image, scale, engine, face_enhance, fidelity, two_pass, progress=gr.Progress()):
    """修复单张图片"""
    if input_image is None:
        raise gr.Error("请先上传一张图片！")

    img_rgb = input_image
    h, w = img_rgb.shape[:2]
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    progress(0.1, desc="加载超分模型...")
    upsampler = get_upsampler(scale)

    t0 = time.time()

    if face_enhance:
        if two_pass:
            progress(0.2, desc="[1/2] Real-ESRGAN 整体超分...")
            # 两步修复
            output_bgr = restore_two_pass(img_bgr, upsampler, engine, fidelity)
        else:
            progress(0.2, desc="一步修复中...")
            output_bgr = restore_one_pass(img_bgr, upsampler, engine, fidelity)
    else:
        progress(0.2, desc="Real-ESRGAN 超分中...")
        output_bgr, _ = upsampler.enhance(img_bgr, outscale=scale)

    elapsed = time.time() - t0
    oh, ow = output_bgr.shape[:2]

    progress(0.9, desc="保存结果...")
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = OUTPUT_DIR / f"restored_{timestamp}.png"
    cv2.imwrite(str(save_path), output_bgr)

    mode_str = "两步修复" if (face_enhance and two_pass) else ("一步修复" if face_enhance else "仅超分")
    info = (
        f"✅ 修复完成！\n"
        f"原始尺寸: {w} × {h}\n"
        f"输出尺寸: {ow} × {oh} ({scale}x)\n"
        f"修复模式: {mode_str}\n"
        f"人脸引擎: {engine if face_enhance else '无'}"
        + (f" (保真度 {fidelity})" if face_enhance else "") + "\n"
        f"耗时: {elapsed:.1f} 秒\n"
        f"已保存: {save_path.name}"
    )

    progress(1.0, desc="完成！")
    return output_rgb, info


def restore_batch(input_files, scale, engine, face_enhance, fidelity, two_pass, progress=gr.Progress()):
    """批量修复"""
    if not input_files:
        raise gr.Error("请先上传图片！")

    results = []
    total = len(input_files)
    upsampler = get_upsampler(scale)

    for i, file_path in enumerate(input_files):
        progress((i + 0.5) / total, desc=f"修复中 [{i+1}/{total}]...")

        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            continue

        if face_enhance:
            if two_pass:
                output_bgr = restore_two_pass(img_bgr, upsampler, engine, fidelity)
            else:
                output_bgr = restore_one_pass(img_bgr, upsampler, engine, fidelity)
        else:
            output_bgr, _ = upsampler.enhance(img_bgr, outscale=scale)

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
.tip-box {
    background: linear-gradient(135deg, #f5f3ff, #ede9fe);
    border: 1px solid #c4b5fd;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.9em;
}
footer { display: none !important; }
"""

with gr.Blocks(
    title="老照片修复",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(primary_hue="violet", secondary_hue="blue"),
) as app:

    gr.HTML("""
    <div class="main-title">
        <h1>📸 老照片修复工具</h1>
        <p style="color: #666; margin-top: -0.5em;">Real-ESRGAN + CodeFormer/GFPGAN · 两步修复法 · 本地 GPU 加速</p>
    </div>
    """)

    with gr.Tabs():
        # ── Tab 1: 单张修复 ──
        with gr.Tab("🖼️ 单张修复", id="single"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_img = gr.Image(
                        label="上传老照片",
                        type="numpy",
                        height=400,
                        sources=["upload", "clipboard"],
                    )

                    gr.HTML("""
                    <div class="tip-box">
                        💡 <b>合照建议</b>：开启「两步修复」+ CodeFormer 引擎，保真度 0.5~0.7
                    </div>
                    """)

                    with gr.Group():
                        scale_radio = gr.Radio(
                            choices=[2, 4], value=4,
                            label="放大倍数",
                            info="4x 效果更好，2x 速度更快",
                        )

                        engine_radio = gr.Radio(
                            choices=["codeformer", "gfpgan"],
                            value="codeformer",
                            label="人脸修复引擎",
                            info="CodeFormer 更稳定（推荐合照），GFPGAN 速度更快",
                        )

                        face_check = gr.Checkbox(
                            value=True,
                            label="人脸增强",
                            info="自动检测并修复所有人脸",
                        )

                        two_pass_check = gr.Checkbox(
                            value=True,
                            label="两步修复（推荐合照）",
                            info="先超分再修脸，解决小脸变形问题",
                        )

                        fidelity_slider = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.5, step=0.05,
                            label="人脸保真度",
                            info="← AI 重建（更清晰） | 保留原貌（更真实）→",
                        )

                    restore_btn = gr.Button(
                        "🚀 开始修复", variant="primary", size="lg",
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
                        lines=7,
                        elem_classes=["info-box"],
                    )

            # 联动显示/隐藏
            def update_face_options(face_on):
                return [
                    gr.update(visible=face_on),  # engine
                    gr.update(visible=face_on),  # two_pass
                    gr.update(visible=face_on),  # fidelity
                ]

            face_check.change(
                fn=update_face_options,
                inputs=face_check,
                outputs=[engine_radio, two_pass_check, fidelity_slider],
            )

            restore_btn.click(
                fn=restore,
                inputs=[input_img, scale_radio, engine_radio, face_check, fidelity_slider, two_pass_check],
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
                        batch_scale = gr.Radio(choices=[2, 4], value=4, label="放大倍数")
                        batch_engine = gr.Radio(
                            choices=["codeformer", "gfpgan"], value="codeformer",
                            label="人脸修复引擎",
                        )
                        batch_face = gr.Checkbox(value=True, label="人脸增强")
                        batch_two_pass = gr.Checkbox(value=True, label="两步修复")
                        batch_fidelity = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.5, step=0.05,
                            label="人脸保真度",
                        )
                    batch_btn = gr.Button("🚀 批量修复", variant="primary", size="lg")

                with gr.Column():
                    batch_gallery = gr.Gallery(
                        label="修复结果", columns=3, height=400, object_fit="contain",
                    )
                    batch_status = gr.Textbox(
                        label="状态", interactive=False, lines=2,
                        elem_classes=["info-box"],
                    )

            batch_btn.click(
                fn=restore_batch,
                inputs=[batch_input, batch_scale, batch_engine, batch_face, batch_fidelity, batch_two_pass],
                outputs=[batch_gallery, batch_status],
            )

        # ── Tab 3: 使用说明 ──
        with gr.Tab("📖 使用说明", id="help"):
            gr.Markdown("""
## 修复模式对比

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| **两步修复** ✅ | 先整体超分，再在大图上修复人脸 | **多人合照**（人脸 < 100px）|
| **一步修复** | 超分和人脸修复同时进行 | 单人照 / 人脸较大的照片 |

### 为什么需要两步修复？

合照中每个人的脸可能只有 20~50 像素。如果直接做人脸修复，模型拿到的信息量太少，
只能"猜"出一张标准的 AI 脸，导致所有人长得一样。

**两步修复**先把整张图放大 4 倍，此时每张脸变成 80~200 像素，
然后再做人脸修复，模型能看到足够的原始特征，修复结果更真实。

## 引擎对比

| 引擎 | 特点 | 推荐场景 |
|------|------|----------|
| **CodeFormer** ✅ | 保真度控制更精细，小脸更稳定 | 合照、老照片 |
| **GFPGAN** | 速度快，增强力度大 | 单人照、快速预览 |

## 参数建议

### 10+ 人合照
- ✅ 两步修复
- 引擎: CodeFormer
- 放大: 4x
- 保真度: **0.5~0.7**（先试 0.5，不像再调高）

### 2~3 人合照
- 两步修复或一步修复都可以
- 保真度: 0.5

### 单人大头照
- 一步修复即可
- 任意引擎
- 保真度: 0.3~0.5（AI 增强效果更明显）
            """)

    gr.HTML("""
    <div style="text-align: center; color: #999; font-size: 0.8em; padding: 1em;">
        Real-ESRGAN + CodeFormer/GFPGAN · 两步修复法 · 本地运行 · 数据不上传
    </div>
    """)


if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
    )
