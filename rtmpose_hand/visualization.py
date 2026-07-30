"""二十一点手骨架的 OpenCV 绘制工具。"""

from __future__ import annotations

import cv2
import numpy as np

from .types import HandPoseResult


# 每组索引表示需要绘制连线的两个关键点。
HAND_SKELETON_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_hand_pose(
    image_bgr: np.ndarray,
    result: HandPoseResult,
    score_threshold: float = 0.25,
) -> np.ndarray:
    """将可信的手部关键点和骨架绘制到图像副本上。

    参数:
        image_bgr: OpenCV BGR 原图。
        result: RTMPose-Hand 的结构化结果。
        score_threshold: 低于该置信度的点和连线不绘制。

    返回:
        已绘制骨架的新图像，不修改调用者传入的原图。
    """

    # 复制图像，保证可视化函数没有修改输入对象的副作用。
    canvas = image_bgr.copy()

    # 先绘制骨架边，确保关键点圆形最终显示在线条上方。
    for start_index, end_index in HAND_SKELETON_EDGES:
        # 只有线段两端都可信时才绘制这条骨架边。
        if (
            result.scores[start_index] < score_threshold
            or result.scores[end_index] < score_threshold
        ):
            continue

        # 将浮点像素坐标转换成 OpenCV 需要的整数元组。
        start_point = tuple(
            np.rint(result.keypoints_xy[start_index]).astype(int)
        )

        # 将线段终点转换为整数像素坐标。
        end_point = tuple(
            np.rint(result.keypoints_xy[end_index]).astype(int)
        )

        # 使用青色线条绘制骨架连接关系。
        cv2.line(canvas, start_point, end_point, (255, 220, 0), 2)

    # 再逐个绘制关键点。
    for keypoint_index, (keypoint_xy, score) in enumerate(
        zip(result.keypoints_xy, result.scores)
    ):
        # 跳过置信度不足的关键点。
        if score < score_threshold:
            continue

        # 将当前关键点坐标转换为整数像素位置。
        point = tuple(np.rint(keypoint_xy).astype(int))

        # 用红色实心圆标记关键点中心。
        cv2.circle(canvas, point, 4, (0, 70, 255), -1)

        # 在关键点旁标出索引，便于核对二十一点顺序。
        cv2.putText(
            canvas,
            str(keypoint_index),
            (point[0] + 4, point[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 返回完成绘制的图像。
    return canvas
