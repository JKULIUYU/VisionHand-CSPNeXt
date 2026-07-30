"""RTMPose-M Hand5 的工程化推理封装。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from mmengine.registry import DefaultScope
from mmpose.apis import inference_topdown, init_model

from .checkpoint import allow_trusted_legacy_checkpoint
from .device import select_torch_device
from .types import HandPoseResult


class RtmposeHandEstimator:
    """加载 RTMPose-M Hand5，并输出统一的二十一点手骨架。

    这个类只负责手部姿态估计，不绑定具体手部检测器。调用者既可以传入
    检测器给出的手框，也可以在验证阶段使用整幅图像作为手框。
    """

    def __init__(
        self,
        config_path: Path,
        checkpoint_path: Path,
        device: str = "auto",
        enable_flip_test: bool = True,
    ) -> None:
        """创建 RTMPose-M Hand5 推理器。

        参数:
            config_path: MMPose Hand5 模型配置文件。
            checkpoint_path: RTMPose-M Hand5 权重文件。
            device: ``auto``、``mps``、``cuda`` 或 ``cpu``。
            enable_flip_test: 是否执行原图与翻转图的双次测试。
        """

        # 将输入路径立即转换为绝对路径，避免工作目录变化造成加载失败。
        self._config_path = Path(config_path).expanduser().resolve()
        self._checkpoint_path = Path(checkpoint_path).expanduser().resolve()

        # 在加载大型权重前检查配置文件是否存在，以便尽早给出明确错误。
        if not self._config_path.is_file():
            raise FileNotFoundError(f"找不到模型配置: {self._config_path}")

        # 检查权重文件，防止 MMPose 把路径错误误报为网络下载问题。
        if not self._checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到模型权重: {self._checkpoint_path}")

        # 根据当前机器能力选择 CUDA、MPS 或 CPU。
        self._device = select_torch_device(device)

        # 仅在加载可信官方权重期间兼容 PyTorch 2.6 之后的安全加载默认值。
        with allow_trusted_legacy_checkpoint():
            # 使用官方 MMPose 构建器创建完整的 CSPNeXt 与 RTMCCHead 网络。
            self._model = init_model(
                str(self._config_path),
                str(self._checkpoint_path),
                device=self._device,
            )

        # 固定为推理模式，关闭 Dropout 并使用推理阶段的归一化行为。
        self._model.eval()

        # 实时模式可以关闭翻转测试，将单帧网络计算量减半。
        self._model.test_cfg["flip_test"] = enable_flip_test

    @property
    def device(self) -> str:
        """返回当前模型实际使用的设备名称。"""

        # 返回初始化阶段已经验证过的设备字符串。
        return self._device

    def infer(
        self,
        image_bgr: np.ndarray,
        bounding_box_xyxy: Optional[Sequence[float]] = None,
    ) -> HandPoseResult:
        """估计一只手的二十一组二维关键点。

        参数:
            image_bgr: OpenCV BGR 图像，形状为 ``(height, width, 3)``。
            bounding_box_xyxy: 可选手框。没有传入时使用整幅图像。

        返回:
            关键点坐标、置信度和实际使用手框组成的 ``HandPoseResult``。
        """

        # 检查图像类型与通道数，避免在 MMPose 深层流水线中才出现难读错误。
        if not isinstance(image_bgr, np.ndarray):
            raise TypeError("image_bgr 必须是 numpy.ndarray。")

        # RTMPose-Hand 接收三通道彩色图像。
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("image_bgr 的形状必须为 (height, width, 3)。")

        # 读取原图尺寸，手框坐标始终定义在这个原始像素坐标系中。
        image_height, image_width = image_bgr.shape[:2]

        # 未提供检测框时，将整幅图像视为一只手的裁剪图。
        if bounding_box_xyxy is None:
            bounding_box = np.array(
                [0.0, 0.0, float(image_width), float(image_height)],
                dtype=np.float32,
            )
        else:
            # 将外部检测器的坐标转换成 MMPose 需要的单精度数组。
            bounding_box = np.asarray(bounding_box_xyxy, dtype=np.float32)

        # 一个手框必须恰好包含左上角与右下角的四个数值。
        if bounding_box.shape != (4,):
            raise ValueError("bounding_box_xyxy 必须包含四个数值。")

        # 防止越界手框在仿射裁剪阶段产生无效区域。
        bounding_box[0] = np.clip(bounding_box[0], 0.0, image_width - 1.0)
        bounding_box[1] = np.clip(bounding_box[1], 0.0, image_height - 1.0)
        bounding_box[2] = np.clip(bounding_box[2], 1.0, float(image_width))
        bounding_box[3] = np.clip(bounding_box[3], 1.0, float(image_height))

        # 检查右下角必须位于左上角右下方。
        if (
            bounding_box[2] <= bounding_box[0]
            or bounding_box[3] <= bounding_box[1]
        ):
            raise ValueError("手部边界框的宽度和高度必须大于零。")

        # MMPose 的 top-down 接口要求边界框数组形状为 (N, 4)。
        batched_boxes = bounding_box.reshape(1, 4)

        # 显式切换到 mmpose 注册域，防止检测器覆盖全局作用域。
        with DefaultScope.overwrite_default_scope("mmpose"):
            # inference_mode 同时关闭梯度记录和版本计数，减少实时推理开销。
            with torch.inference_mode():
                pose_samples = inference_topdown(
                    self._model,
                    image_bgr,
                    bboxes=batched_boxes,
                )

        # 当前接口只提交一个手框，因此必须恰好返回一只手。
        if len(pose_samples) != 1:
            raise RuntimeError(
                f"期望返回一只手，实际返回 {len(pose_samples)} 个结果。"
            )

        # 取出 MMPose 的预测实例容器。
        predicted_instances = pose_samples[0].pred_instances

        # 删除批次维度，得到固定形状 (21, 2)。
        keypoints_xy = np.asarray(
            predicted_instances.keypoints[0],
            dtype=np.float32,
        )

        # 删除批次维度，得到固定形状 (21,)。
        scores = np.asarray(
            predicted_instances.keypoint_scores[0],
            dtype=np.float32,
        )

        # 立即验证接口契约，防止错误配置输出非 Hand5 关键点集合。
        if keypoints_xy.shape != (21, 2):
            raise RuntimeError(
                f"RTMPose-Hand 应输出 (21, 2)，实际为 {keypoints_xy.shape}。"
            )

        # 返回副本，避免调用者修改 MMPose 内部张量共享的内存。
        return HandPoseResult(
            keypoints_xy=keypoints_xy.copy(),
            scores=scores.copy(),
            bounding_box_xyxy=bounding_box.copy(),
        )
