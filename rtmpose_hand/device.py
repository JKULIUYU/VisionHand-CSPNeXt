"""PyTorch 推理设备选择工具。"""

from __future__ import annotations

import torch


def select_torch_device(requested_device: str = "auto") -> str:
    """选择可用的 PyTorch 推理设备。

    参数:
        requested_device: ``auto``、``mps``、``cuda`` 或 ``cpu``。

    返回:
        可以直接传给 MMPose ``init_model`` 的设备名称。

    异常:
        RuntimeError: 用户明确指定的硬件后端不可用。
        ValueError: 设备名称不在支持列表中。
    """

    # 将用户输入统一转换为小写，避免 ``MPS`` 与 ``mps`` 被当成不同设备。
    normalized_device = requested_device.strip().lower()

    # 自动模式优先选择 NVIDIA CUDA，其次选择 Apple MPS，最后退回 CPU。
    if normalized_device == "auto":
        # Windows/Linux NVIDIA 设备优先使用 CUDA。
        if torch.cuda.is_available():
            return "cuda"

        # Apple Silicon 设备使用 Metal Performance Shaders。
        if torch.backends.mps.is_available():
            return "mps"

        # 没有可用加速器时仍允许使用 CPU 完成功能验证。
        return "cpu"

    # 只允许显式选择项目已经验证过的三个 PyTorch 后端。
    if normalized_device not in {"cuda", "mps", "cpu"}:
        raise ValueError(
            f"不支持的设备 {requested_device!r}，可选值为 auto、cuda、mps、cpu。"
        )

    # 用户指定 CUDA 时必须确认当前 PyTorch 能访问 NVIDIA GPU。
    if normalized_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用的 CUDA 设备。")

    # 用户指定 MPS 时必须确认当前 PyTorch 已启用 Apple Metal 后端。
    if normalized_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("当前环境没有可用的 MPS 设备。")

    # CPU 永远可用，CUDA 和 MPS 则已经通过上面的可用性检查。
    return normalized_device
