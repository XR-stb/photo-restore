"""
修复 basicsr 与新版 torchvision 的兼容性问题
torchvision >= 0.18 移除了 transforms.functional_tensor 模块
"""

import importlib
import os
import sys


def fix_basicsr_compat():
    try:
        spec = importlib.util.find_spec("basicsr")
        if spec is None or spec.origin is None:
            print("  [跳过] basicsr 未安装")
            return

        basicsr_dir = os.path.dirname(spec.origin)
        target = os.path.join(basicsr_dir, "data", "degradations.py")

        if not os.path.exists(target):
            print(f"  [跳过] 未找到 {target}")
            return

        with open(target, "r", encoding="utf-8") as f:
            content = f.read()

        old_import = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
        new_import = "from torchvision.transforms.functional import rgb_to_grayscale"

        if old_import in content:
            content = content.replace(old_import, new_import)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"  [OK] 已修复: {target}")
        else:
            print("  [OK] 无需修复，已是最新")

    except Exception as e:
        print(f"  [警告] 修复失败: {e}")
        print("  如果后续运行出错，请手动编辑 basicsr/data/degradations.py")
        print("  将 functional_tensor 改为 functional")


if __name__ == "__main__":
    fix_basicsr_compat()
