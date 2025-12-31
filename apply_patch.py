import os
import sys
import subprocess
import sglang

def main():
    # 1. 获取 sglang 安装目录
    # sglang.__file__ 通常指向 .../sglang/__init__.py
    # 我们需要的根目录是 .../sglang (包含 srt 子目录的那一层)
    sglang_dir = os.path.dirname(os.path.abspath(sglang.__file__))
    print(f"[Info] Found sglang installation at: {sglang_dir}")

    # 验证目录结构
    if not os.path.exists(os.path.join(sglang_dir, "srt")):
        print(f"[Error] 'srt' directory not found in {sglang_dir}. Is this a valid sglang installation?")
        sys.exit(1)

    # 2. 定位 patch 文件
    # 按照优先级查找 patch 文件
    # 根据你的环境，v0.5.0rc0 是最匹配的
    candidate_patches = [
        "docker/patch/v0.5.0rc0-cu126/sglang.patch", # 优先匹配指定版本
        "docker/patch/latest/sglang.patch",          # 备选
    ]

    patch_file = None
    cwd = os.getcwd()
    for rel_path in candidate_patches:
        abs_path = os.path.join(cwd, rel_path)
        if os.path.exists(abs_path):
            patch_file = abs_path
            print(f"[Info] Found patch file: {rel_path}")
            break
    
    if patch_file is None:
        print("[Error] Could not find sglang.patch file.")
        print(f"Please run this script from the root of the 'slime' repository.")
        print(f"Searched paths: {candidate_patches}")
        sys.exit(1)

    # 3. 检查系统 patch 命令
    try:
        subprocess.run(["patch", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("[Error] 'patch' command not found. Please install it (e.g., 'apt-get install patch').")
        sys.exit(1)

    # 4. 执行 Patch
    # Patch 文件中的路径通常是 a/python/sglang/srt/...
    # 我们的目标目录是 .../site-packages/sglang/
    # 所以需要去除 3 层前缀 (a, python, sglang) -> -p3
    cmd = ["patch", "-p3", "-d", sglang_dir, "-i", patch_file, "--forward"]
    
    print(f"[Info] Applying patch...")
    print(f"Command: {' '.join(cmd)}")
    
    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("\n[Success] SGLang patched successfully!")
        print("Please restart your training/rollout processes to apply changes.")
    else:
        print("\n[Warning] Patch command finished with non-zero exit code.")
        print("This might happen if the patch was already applied (check output above).")
        print("If it asked about 'Reversed (or previously applied) patch detected', you can usually skip or assume it's done.")

if __name__ == "__main__":
    main()