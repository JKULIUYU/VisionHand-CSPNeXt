"""兼容可信旧版 OpenMMLab 权重的加载工具。"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch


@contextmanager
def allow_trusted_legacy_checkpoint() -> Iterator[None]:
    """临时允许加载可信的旧版 OpenMMLab 权重。

    PyTorch 2.6 以后 ``torch.load`` 默认启用 ``weights_only``。部分官方
    OpenMMLab 权重包含旧版 NumPy 元数据，因此需要在模型初始化期间显式
    关闭该限制。本函数只应用于项目文档给出的官方权重。
    """

    # 保存 PyTorch 原始加载函数，退出上下文时必须完整恢复。
    original_torch_load = torch.load

    def load_trusted_checkpoint(*args: Any, **kwargs: Any) -> Any:
        """调用原始加载器，并为旧版官方权重关闭纯权重限制。"""

        # 仅在上游没有明确指定时补充参数，避免覆盖调用者的显式选择。
        kwargs.setdefault("weights_only", False)

        # 将参数原样转交给 PyTorch 的真实实现。
        return original_torch_load(*args, **kwargs)

    # MMEngine 初始化阶段会间接调用 ``torch.load``。
    torch.load = load_trusted_checkpoint

    try:
        # 将控制权交给模型初始化代码。
        yield
    finally:
        # 无论初始化成功或抛出异常，都恢复 PyTorch 原始函数。
        torch.load = original_torch_load
