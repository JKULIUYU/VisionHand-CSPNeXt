"""RTMPose 手部推理的数据结构。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HandDetection:
    """一只手的检测框结果。

    属性:
        bounding_box_xyxy: 形状为 ``(4,)`` 的手框。
        score: 检测器给出的手部置信度。
    """

    # 保存原始图像像素坐标系中的手部边界框。
    bounding_box_xyxy: np.ndarray

    # 保存当前检测框的置信度。
    score: float


@dataclass(frozen=True)
class HandPoseResult:
    """一只手的二维关键点推理结果。

    属性:
        keypoints_xy: 形状为 ``(21, 2)`` 的像素坐标，列顺序为 ``x, y``。
        scores: 形状为 ``(21,)`` 的关键点置信度。
        bounding_box_xyxy: 形状为 ``(4,)`` 的手框，顺序为
            ``x_min, y_min, x_max, y_max``。
    """

    # 保存二十一个关键点在原始图像坐标系中的像素位置。
    keypoints_xy: np.ndarray

    # 保存每个关键点对应的模型置信度。
    scores: np.ndarray

    # 保存本次推理使用的手部边界框，便于排查检测与姿态误差。
    bounding_box_xyxy: np.ndarray
