"""RTMDet-nano 单手检测器封装。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from mmdet.apis import inference_detector, init_detector
from mmengine.registry import DefaultScope

from .checkpoint import allow_trusted_legacy_checkpoint
from .types import HandDetection


class RtmDetHandDetector:
    """使用 RTMDet-nano 从完整图像中定位置信度最高的一只手。"""

    def __init__(
        self,
        config_path: Path,
        checkpoint_path: Path,
        device: str = "cpu",
        score_threshold: float = 0.35,
    ) -> None:
        """加载手部检测器。

        参数:
            config_path: RTMDet-nano Hand 配置文件。
            checkpoint_path: 官方手部检测权重。
            device: 检测器设备。Mac 默认使用 CPU，因为 MMCV NMS 不支持 MPS。
            score_threshold: 接受检测框的最低置信度。
        """

        # 将配置路径规范化为绝对路径。
        self._config_path = Path(config_path).expanduser().resolve()

        # 将权重路径规范化为绝对路径。
        self._checkpoint_path = Path(checkpoint_path).expanduser().resolve()

        # 在初始化模型前检查配置文件存在。
        if not self._config_path.is_file():
            raise FileNotFoundError(f"找不到检测器配置: {self._config_path}")

        # 在初始化模型前检查权重文件存在。
        if not self._checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到检测器权重: {self._checkpoint_path}")

        # 检测阈值必须位于概率的合法范围内。
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold 必须位于 [0, 1]。")

        # 保存设备名称，便于实时画面展示实际运行后端。
        self._device = device

        # 保存检测阈值。
        self._score_threshold = score_threshold

        # 只在加载可信官方权重期间启用旧格式兼容。
        with allow_trusted_legacy_checkpoint():
            # palette 参数避免初始化器尝试读取训练数据集文件。
            self._model = init_detector(
                str(self._config_path),
                str(self._checkpoint_path),
                device=self._device,
                palette="random",
                cfg_options={
                    # 在 NMS 前过滤低分背景框，避免复杂摄像头画面耗时暴涨。
                    "model.test_cfg.score_thr": self._score_threshold,
                    # 单手场景只保留少量高分候选参与 NMS。
                    "model.test_cfg.nms_pre": 100,
                    # 当前接口只消费最佳手框，无需保留一百个结果。
                    "model.test_cfg.max_per_img": 10,
                },
            )

        # 固定为推理模式。
        self._model.eval()

    @property
    def device(self) -> str:
        """返回检测器实际使用的设备。"""

        # 返回初始化时保存的设备名称。
        return self._device

    def detect(self, image_bgr: np.ndarray) -> Optional[HandDetection]:
        """检测置信度最高的一只手，没有可信结果时返回 ``None``。"""

        # 检查输入必须为三通道 OpenCV 图像。
        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
        ):
            raise ValueError("image_bgr 必须是形状为 (height, width, 3) 的图像。")

        # 显式切换到 mmdet 注册域，防止后加载的 MMPose 覆盖全局作用域。
        with DefaultScope.overwrite_default_scope("mmdet"):
            # 关闭梯度记录，减少实时推理内存和计算开销。
            with torch.inference_mode():
                # 调用 MMDetection 的标准单图推理接口。
                detection_sample = inference_detector(self._model, image_bgr)

        # 将预测实例从设备内存复制到 CPU。
        predicted_instances = detection_sample.pred_instances.cpu()

        # 没有任何候选框时直接报告未检测到手。
        if len(predicted_instances) == 0:
            return None

        # 将候选框置信度转换为 NumPy 数组。
        scores = predicted_instances.scores.numpy()

        # 找到最高置信度候选框的索引。
        best_index = int(np.argmax(scores))

        # 读取最高置信度。
        best_score = float(scores[best_index])

        # 低于阈值时视为当前帧没有可靠手框。
        if best_score < self._score_threshold:
            return None

        # 读取对应边界框并转换为单精度数组。
        bounding_box = np.asarray(
            predicted_instances.bboxes[best_index].numpy(),
            dtype=np.float32,
        )

        # 返回不与 MMDetection 内部共享内存的检测结果。
        return HandDetection(
            bounding_box_xyxy=bounding_box.copy(),
            score=best_score,
        )
