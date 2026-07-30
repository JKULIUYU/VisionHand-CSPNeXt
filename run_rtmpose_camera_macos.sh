#!/usr/bin/env bash

# 任意命令失败时立即退出。
set -e

# 进入脚本所在的项目根目录。
cd "$(dirname "$0")"

# 允许少数尚未支持 MPS 的 PyTorch 算子退回 CPU。
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 使用无缓冲输出启动实时推理，异常和性能指标会立即显示在终端。
exec .venv-rtmpose/bin/python -u -m rtmpose_hand.realtime_camera "$@"
