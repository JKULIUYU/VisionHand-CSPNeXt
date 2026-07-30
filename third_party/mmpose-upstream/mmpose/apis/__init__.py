# Copyright (c) OpenMMLab. All rights reserved.
"""VisionModel2 所需的最小二维手部姿态推理接口。"""

from .inference import inference_topdown, init_model

__all__ = ["init_model", "inference_topdown"]
