#!/usr/bin/env bash

# 任意安装步骤失败时立即退出，并禁止使用未定义变量。
set -euo pipefail

# 始终在项目根目录执行，避免虚拟环境和本地源码使用错误路径。
cd "$(dirname "$0")"

# Apple Silicon 使用系统 Python 创建独立环境；PyTorch 会自动使用 MPS。
python3 -m venv .venv-rtmpose

# 使用新环境中的解释器安装依赖，避免污染系统 Python。MMEngine 仍调用
# pkg_resources，因此暂时固定保留该模块的 setuptools 版本。
.venv-rtmpose/bin/python -m pip install \
  --upgrade pip "setuptools==80.9.0" wheel

# xtcocotools 的构建脚本会提前导入 NumPy，因此先单独安装 NumPy。
.venv-rtmpose/bin/python -m pip install numpy==2.0.2
.venv-rtmpose/bin/python -m pip install -r requirements-rtmpose.txt

# PyPI 源码包缺少生成后的 C 文件，因此固定使用官方 xtcocoapi 源码提交。
if [[ ! -d third_party/xtcocoapi/.git ]]; then
  git clone https://github.com/jin-s13/xtcocoapi.git third_party/xtcocoapi
fi
git -C third_party/xtcocoapi checkout 17252e742ed4306a6323d74055f4c15c75cba6ad
.venv-rtmpose/bin/python -m pip install cython
.venv-rtmpose/bin/python -m pip install \
  --no-build-isolation ./third_party/xtcocoapi

# chumpy 的旧构建脚本需要直接访问当前环境中的 pip。
.venv-rtmpose/bin/python -m pip install --no-build-isolation chumpy==0.70

# MMPose 使用项目内固定提交的源码，以便后续直接研究和修改网络结构。
.venv-rtmpose/bin/python -m pip install -e third_party/mmpose-upstream

# 输出设备信息，便于确认 Apple MPS 是否可用。
.venv-rtmpose/bin/python -c \
  'import torch; print(f"torch={torch.__version__}, mps={torch.backends.mps.is_available()}")'
