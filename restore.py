"""
老照片修复工具
===============
Real-ESRGAN 整体超分辨率 + GFPGAN 人脸增强

用法:
    python restore.py                          # 处理 input/ 目录下所有图片
    python restore.py --input photo.jpg        # 处理单张图片
    python restore.py --scale 2                # 2倍放大（默认4倍）
    python restore.py --face-enhance           # 强制开启人脸增强（默认开启）
    python restore.py --no-face-enhance        # 只做超分，不做人脸修复
    python restore.py --fidelity 0.7           # 人脸保真度 0~1，越高越接近原图
"""

import argparse
import cv2
import glob
import os
import sys
import time
import numpy as np
import torch
from pathlib import Path

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from gfpgan import GFPGANer


# ── 模型自动下载 ──────────────────────────────────────────────────
WEIGHT_DIR = Path(__file__).parent / "weights"

MODEL_URLS = {
    "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "GFPGANv1.4":        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
}


def ensure_weight(name: str) -> Path:
    """确保模型权重存在，不存在则自动下载"""
    filename = name + ".pth"
    path = WEIGHT_DIR / filename
    if path.exists():
        print(f"  [OK] {filename} 已存在")
        return path

    url = MODEL_URLS.get(name)
    if not url:
        raise FileNotFoundError(f"未知模型: {name}")

    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  [下载] {filename} ...")
    print(f"         {url}")

    # 使用 torch.hub 下载（自带进度条）
    torch.hub.download_url_to_file(url, str(path), progress=True)
    print(f"  [OK] 下载完成: {path}")
    return path


# ── 核心修复函数 ─────────────────────────────────────────────────
def create_restorer(scale: int = 4, face_enhance: bool = True, fidelity: float = 0.5):
    """创建修复器实例"""

    # 根据 scale 选择模型
    if scale == 2:
        model_name = "RealESRGAN_x2plus"
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=2)
    else:
        model_name = "RealESRGAN_x4plus"
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        scale = 4  # 强制为4

    # 下载 / 加载 Real-ESRGAN
    model_path = ensure_weight(model_name)
    upsampler = RealESRGANer(
        scale=scale,
        model_path=str(model_path),
        model=model,
        tile=400,           # 分块处理，防爆显存
        tile_pad=10,
        pre_pad=0,
        half=True,          # RTX 4060 fp16 更快
        gpu_id=0,
    )

    # GFPGAN 人脸增强
    face_enhancer = None
    if face_enhance:
        gfpgan_path = ensure_weight("GFPGANv1.4")
        face_enhancer = GFPGANer(
            model_path=str(gfpgan_path),
            upscale=scale,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=upsampler,
        )

    return upsampler, face_enhancer


def restore_image(img_path: str, upsampler, face_enhancer, output_dir: str, fidelity: float = 0.5):
    """修复单张图片"""
    basename = os.path.splitext(os.path.basename(img_path))[0]
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        print(f"  [跳过] 无法读取: {img_path}")
        return None

    h, w = img.shape[:2]
    print(f"  原始尺寸: {w}x{h}")

    t0 = time.time()

    if face_enhancer is not None:
        # GFPGAN 会同时做背景超分 + 人脸增强
        _, _, output = face_enhancer.enhance(
            img,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=fidelity,     # 保真度权重
        )
    else:
        # 仅 Real-ESRGAN 超分
        output, _ = upsampler.enhance(img, outscale=upsampler.scale)

    elapsed = time.time() - t0
    oh, ow = output.shape[:2]

    # 保存
    out_path = os.path.join(output_dir, f"{basename}_restored.png")
    cv2.imwrite(out_path, output)

    print(f"  输出尺寸: {ow}x{oh} | 耗时: {elapsed:.1f}s")
    print(f"  保存至: {out_path}")
    return out_path


# ── 主入口 ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="老照片修复工具 - Real-ESRGAN + GFPGAN")
    parser.add_argument("--input", "-i", type=str, default=None,
                        help="输入图片路径，不指定则处理 input/ 目录下所有图片")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出目录，默认为 output/")
    parser.add_argument("--scale", "-s", type=int, default=4, choices=[2, 4],
                        help="放大倍数: 2 或 4（默认4）")
    parser.add_argument("--face-enhance", action="store_true", default=True,
                        help="开启人脸增强（默认开启）")
    parser.add_argument("--no-face-enhance", action="store_true",
                        help="关闭人脸增强")
    parser.add_argument("--fidelity", "-f", type=float, default=0.5,
                        help="人脸保真度 0~1，越高越接近原图面部细节（默认0.5）")
    args = parser.parse_args()

    face_enhance = not args.no_face_enhance
    output_dir = args.output or str(Path(__file__).parent / "output")
    os.makedirs(output_dir, exist_ok=True)

    # 收集输入图片
    if args.input:
        if os.path.isfile(args.input):
            img_list = [args.input]
        elif os.path.isdir(args.input):
            img_list = sorted(glob.glob(os.path.join(args.input, "*")))
        else:
            print(f"错误: 找不到 {args.input}")
            sys.exit(1)
    else:
        input_dir = str(Path(__file__).parent / "input")
        img_list = sorted(glob.glob(os.path.join(input_dir, "*")))

    # 过滤非图片文件
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    img_list = [p for p in img_list if Path(p).suffix.lower() in img_extensions]

    if not img_list:
        print("=" * 50)
        print("没有找到图片！")
        print(f"请把老照片放到 input/ 目录下，或用 --input 指定路径")
        print("=" * 50)
        sys.exit(0)

    print("=" * 50)
    print(f"老照片修复工具")
    print(f"=" * 50)
    print(f"  放大倍数: {args.scale}x")
    print(f"  人脸增强: {'开启' if face_enhance else '关闭'}")
    if face_enhance:
        print(f"  人脸保真度: {args.fidelity}")
    print(f"  待处理: {len(img_list)} 张图片")
    print(f"  输出目录: {output_dir}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"=" * 50)

    # 创建修复器
    print("\n正在加载模型...")
    upsampler, face_enhancer_model = create_restorer(
        scale=args.scale,
        face_enhance=face_enhance,
        fidelity=args.fidelity,
    )
    print("模型加载完成！\n")

    # 逐张处理
    total_t0 = time.time()
    results = []
    for i, img_path in enumerate(img_list):
        print(f"[{i+1}/{len(img_list)}] 处理: {os.path.basename(img_path)}")
        out = restore_image(img_path, upsampler, face_enhancer_model, output_dir, args.fidelity)
        if out:
            results.append(out)
        print()

    total_elapsed = time.time() - total_t0
    print("=" * 50)
    print(f"全部完成！共处理 {len(results)} 张，总耗时 {total_elapsed:.1f}s")
    print(f"结果保存在: {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
