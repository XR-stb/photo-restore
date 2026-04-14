"""
老照片修复工具
===============
Real-ESRGAN 整体超分辨率 + GFPGAN/CodeFormer 人脸增强

核心策略：两步修复法
  第一步：Real-ESRGAN 整体超分（让小脸变大脸）
  第二步：在超分后的大图上做人脸修复（信息量充足，不会变形）

用法:
    python restore.py                              # 默认两步修复
    python restore.py --input photo.jpg            # 处理单张
    python restore.py --engine codeformer          # 用 CodeFormer（推荐合照）
    python restore.py --engine gfpgan              # 用 GFPGAN
    python restore.py --scale 2                    # 2倍放大
    python restore.py --fidelity 0.7               # 人脸保真度
    python restore.py --no-face-enhance            # 仅超分不修脸
    python restore.py --one-pass                   # 旧版一步到位模式
"""

import argparse
import cv2
import glob
import os
import sys
import time
import warnings
import numpy as np
import torch
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


# ── 模型自动下载 ──────────────────────────────────────────────────
WEIGHT_DIR = Path(__file__).parent / "weights"

MODEL_URLS = {
    "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x2plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "GFPGANv1.4":        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    "CodeFormer":         "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
}


def ensure_weight(name: str) -> Path:
    """确保模型权重存在，不存在则自动下载"""
    filename = name + ".pth"
    path = WEIGHT_DIR / filename
    if path.exists():
        return path

    url = MODEL_URLS.get(name)
    if not url:
        raise FileNotFoundError(f"未知模型: {name}")

    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  [下载] {filename} ...")
    print(f"         {url}")
    torch.hub.download_url_to_file(url, str(path), progress=True)
    print(f"  [OK] 下载完成: {path}")
    return path


# ── 创建 Real-ESRGAN 超分器 ─────────────────────────────────────
def create_upsampler(scale: int = 4):
    if scale == 2:
        model_name = "RealESRGAN_x2plus"
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=2)
    else:
        model_name = "RealESRGAN_x4plus"
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        scale = 4

    model_path = ensure_weight(model_name)
    return RealESRGANer(
        scale=scale, model_path=str(model_path), model=model,
        tile=400, tile_pad=10, pre_pad=0, half=True, gpu_id=0,
    )


# ── 创建人脸修复器 ───────────────────────────────────────────────
def create_face_enhancer(engine: str, bg_upsampler=None):
    """
    engine: 'gfpgan' 或 'codeformer'
    bg_upsampler: 一步模式下传入 Real-ESRGAN，两步模式下传 None
    """
    if engine == "gfpgan":
        from gfpgan import GFPGANer
        gfpgan_path = ensure_weight("GFPGANv1.4")
        return GFPGANer(
            model_path=str(gfpgan_path),
            upscale=1 if bg_upsampler is None else bg_upsampler.scale,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=bg_upsampler,
        )
    elif engine == "codeformer":
        from codeformer import CodeFormerEnhancer
        codeformer_path = ensure_weight("CodeFormer")
        return CodeFormerEnhancer(
            model_path=str(codeformer_path),
            upscale=1 if bg_upsampler is None else bg_upsampler.scale,
            bg_upsampler=bg_upsampler,
        )
    else:
        raise ValueError(f"未知引擎: {engine}")


def enhance_faces_codeformer(img_bgr, fidelity=0.5, upscale=1, bg_upsampler=None):
    """
    使用 CodeFormer 修复人脸（手动调用底层 API，更可控）
    """
    from codeformer.facelib.utils.face_restoration_helper import FaceRestoreHelper
    from codeformer.basicsr.archs.codeformer_arch import CodeFormer
    from codeformer.basicsr.utils import img2tensor, tensor2img
    from torchvision.transforms.functional import normalize

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    codeformer_path = ensure_weight("CodeFormer")
    net = CodeFormer(
        dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(device)
    checkpoint = torch.load(str(codeformer_path), map_location=device, weights_only=True)
    net.load_state_dict(checkpoint["params_ema"])
    net.eval()

    # 人脸检测与对齐
    face_helper = FaceRestoreHelper(
        upscale_factor=upscale,
        face_size=512,
        crop_ratio=(1, 1),
        det_model="retinaface_resnet50",
        save_ext="png",
        device=device,
    )
    face_helper.read_image(img_bgr)
    face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
    face_helper.align_warp_face()

    num_faces = len(face_helper.cropped_faces)
    print(f"    检测到 {num_faces} 张人脸")

    # 逐张修复
    for idx, cropped_face in enumerate(face_helper.cropped_faces):
        cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
        normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        cropped_face_t = cropped_face_t.unsqueeze(0).to(device)

        with torch.no_grad():
            output = net(cropped_face_t, w=fidelity, adain=True)[0]
            restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))

        restored_face = restored_face.astype("uint8")
        face_helper.add_restored_face(restored_face, cropped_face)

    # 背景超分
    if bg_upsampler is not None:
        bg_img, _ = bg_upsampler.enhance(img_bgr, outscale=upscale)
    else:
        bg_img = img_bgr

    face_helper.get_inverse_affine(None)
    restored_img = face_helper.paste_faces_to_input_image(upsample_img=bg_img)

    del net
    torch.cuda.empty_cache()

    return restored_img


# ── 两步修复法（核心）───────────────────────────────────────────
def restore_two_pass(img_bgr, upsampler, engine="codeformer", fidelity=0.5):
    """
    两步修复法：
    1. Real-ESRGAN 整体超分（背景 + 人脸一起放大）
    2. 在超分后的大图上做人脸修复（此时人脸像素充足）

    这样做的好处：
    - 人脸修复器拿到的是 120px+ 的脸而不是 30px 的脸
    - 信息量充足，修复结果更真实，不会出现"AI 标准脸"
    """
    h, w = img_bgr.shape[:2]
    scale = upsampler.scale

    # 第一步：整体超分
    print(f"    [Step 1/2] Real-ESRGAN {scale}x 整体超分...")
    t0 = time.time()
    upscaled_bgr, _ = upsampler.enhance(img_bgr, outscale=scale)
    t1 = time.time()
    uh, uw = upscaled_bgr.shape[:2]
    print(f"    超分完成: {w}x{h} → {uw}x{uh} ({t1-t0:.1f}s)")

    # 第二步：在大图上修复人脸（upscale=1，不再放大）
    print(f"    [Step 2/2] {engine} 人脸修复...")
    t2 = time.time()

    if engine == "codeformer":
        output_bgr = enhance_faces_codeformer(
            upscaled_bgr, fidelity=fidelity, upscale=1, bg_upsampler=None,
        )
    else:
        from gfpgan import GFPGANer
        gfpgan_path = ensure_weight("GFPGANv1.4")
        face_enhancer = GFPGANer(
            model_path=str(gfpgan_path), upscale=1, arch="clean",
            channel_multiplier=2, bg_upsampler=None,
        )
        _, _, output_bgr = face_enhancer.enhance(
            upscaled_bgr, has_aligned=False, only_center_face=False,
            paste_back=True, weight=fidelity,
        )

    t3 = time.time()
    print(f"    人脸修复完成 ({t3-t2:.1f}s)")

    return output_bgr


# ── 一步修复法（旧版兼容）───────────────────────────────────────
def restore_one_pass(img_bgr, upsampler, engine="gfpgan", fidelity=0.5):
    """一步到位：超分 + 人脸修复同时进行（小脸可能变形）"""
    if engine == "codeformer":
        output_bgr = enhance_faces_codeformer(
            img_bgr, fidelity=fidelity,
            upscale=upsampler.scale, bg_upsampler=upsampler,
        )
    else:
        from gfpgan import GFPGANer
        gfpgan_path = ensure_weight("GFPGANv1.4")
        face_enhancer = GFPGANer(
            model_path=str(gfpgan_path), upscale=upsampler.scale,
            arch="clean", channel_multiplier=2, bg_upsampler=upsampler,
        )
        _, _, output_bgr = face_enhancer.enhance(
            img_bgr, has_aligned=False, only_center_face=False,
            paste_back=True, weight=fidelity,
        )
    return output_bgr


# ── 处理单张图片 ─────────────────────────────────────────────────
def restore_image(img_path, upsampler, output_dir, engine="codeformer",
                  fidelity=0.5, face_enhance=True, two_pass=True):
    basename = os.path.splitext(os.path.basename(img_path))[0]
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        print(f"  [跳过] 无法读取: {img_path}")
        return None

    h, w = img.shape[:2]
    print(f"  原始尺寸: {w}x{h}")

    t0 = time.time()

    if face_enhance:
        if two_pass:
            output = restore_two_pass(img, upsampler, engine, fidelity)
        else:
            output = restore_one_pass(img, upsampler, engine, fidelity)
    else:
        output, _ = upsampler.enhance(img, outscale=upsampler.scale)

    elapsed = time.time() - t0
    oh, ow = output.shape[:2]

    out_path = os.path.join(output_dir, f"{basename}_restored.png")
    cv2.imwrite(out_path, output)

    print(f"  输出尺寸: {ow}x{oh} | 耗时: {elapsed:.1f}s")
    print(f"  保存至: {out_path}")
    return out_path


# ── 主入口 ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="老照片修复工具 - Real-ESRGAN + GFPGAN/CodeFormer")
    parser.add_argument("--input", "-i", type=str, default=None,
                        help="输入图片路径或目录，不指定则处理 input/")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出目录，默认 output/")
    parser.add_argument("--scale", "-s", type=int, default=4, choices=[2, 4],
                        help="放大倍数: 2 或 4（默认4）")
    parser.add_argument("--engine", "-e", type=str, default="codeformer",
                        choices=["codeformer", "gfpgan"],
                        help="人脸修复引擎: codeformer（推荐）或 gfpgan")
    parser.add_argument("--face-enhance", action="store_true", default=True,
                        help="开启人脸增强（默认开启）")
    parser.add_argument("--no-face-enhance", action="store_true",
                        help="关闭人脸增强")
    parser.add_argument("--fidelity", "-f", type=float, default=0.5,
                        help="人脸保真度 0~1（默认0.5）")
    parser.add_argument("--one-pass", action="store_true",
                        help="使用一步修复模式（不推荐合照）")
    args = parser.parse_args()

    face_enhance = not args.no_face_enhance
    two_pass = not args.one_pass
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

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    img_list = [p for p in img_list if Path(p).suffix.lower() in img_extensions]

    if not img_list:
        print("=" * 55)
        print("没有找到图片！请把老照片放到 input/ 目录下")
        print("=" * 55)
        sys.exit(0)

    mode_str = "两步修复（推荐合照）" if two_pass else "一步修复"

    print("=" * 55)
    print(f"  老照片修复工具")
    print(f"=" * 55)
    print(f"  放大倍数:  {args.scale}x")
    print(f"  修复模式:  {mode_str}")
    print(f"  人脸增强:  {'开启' if face_enhance else '关闭'}")
    if face_enhance:
        print(f"  修复引擎:  {args.engine}")
        print(f"  保真度:    {args.fidelity}")
    print(f"  待处理:    {len(img_list)} 张")
    print(f"  输出目录:  {output_dir}")
    print(f"  GPU:       {torch.cuda.get_device_name(0)}")
    print(f"=" * 55)

    print("\n正在加载模型...")
    upsampler = create_upsampler(args.scale)
    print("模型加载完成！\n")

    total_t0 = time.time()
    results = []
    for i, img_path in enumerate(img_list):
        print(f"[{i+1}/{len(img_list)}] 处理: {os.path.basename(img_path)}")
        out = restore_image(
            img_path, upsampler, output_dir,
            engine=args.engine, fidelity=args.fidelity,
            face_enhance=face_enhance, two_pass=two_pass,
        )
        if out:
            results.append(out)
        print()

    total_elapsed = time.time() - total_t0
    print("=" * 55)
    print(f"全部完成！共处理 {len(results)} 张，总耗时 {total_elapsed:.1f}s")
    print(f"结果保存在: {output_dir}")
    print("=" * 55)


if __name__ == "__main__":
    main()
