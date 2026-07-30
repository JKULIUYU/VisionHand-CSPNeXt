#!/usr/bin/env bash

# 任意命令失败时立即退出，避免使用不完整环境继续推理。
set -e

# 进入脚本所在的项目根目录，确保所有相对路径稳定。
cd "$(dirname "$0")"

# 允许少数尚未原生支持 MPS 的 PyTorch 算子安全退回 CPU。
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 使用独立虚拟环境运行带中文注释的单图验证入口。
exec .venv-rtmpose/bin/python -m rtmpose_hand.demo_image "$@"
