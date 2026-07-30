"""跨平台、只保留最新帧的 OpenCV 摄像头采集器。"""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    """一帧摄像头图像及其采集元数据。"""

    # 保存连续递增的帧序号。
    sequence: int

    # 保存 OpenCV BGR 图像。
    image_bgr: np.ndarray

    # 保存采集完成时的单调时钟时间。
    captured_at: float


def open_camera(
    camera_index: int,
    width: int,
    height: int,
    fps: float,
) -> cv2.VideoCapture:
    """使用当前操作系统首选后端打开并配置摄像头。"""

    # 获取当前操作系统名称。
    system_name = platform.system()

    # macOS 使用 AVFoundation，减少自动后端探测的不确定性。
    if system_name == "Darwin":
        backends = ((cv2.CAP_AVFOUNDATION, "AVFoundation"),)

    # Windows 优先使用 DirectShow，再尝试 Media Foundation。
    elif system_name == "Windows":
        backends = (
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            (cv2.CAP_ANY, "automatic"),
        )

    # Linux 优先使用 V4L2。
    elif system_name == "Linux":
        backends = (
            (cv2.CAP_V4L2, "V4L2"),
            (cv2.CAP_ANY, "automatic"),
        )

    # 未知平台交给 OpenCV 自动选择后端。
    else:
        backends = ((cv2.CAP_ANY, "automatic"),)

    # 依次尝试候选后端。
    for backend, backend_name in backends:
        # 创建指定设备索引的摄像头对象。
        capture = cv2.VideoCapture(camera_index, backend)

        # 当前后端无法打开设备时释放资源并尝试下一项。
        if not capture.isOpened():
            capture.release()
            continue

        # 请求目标采集宽度。
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)

        # 请求目标采集高度。
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # 请求目标采集帧率。
        capture.set(cv2.CAP_PROP_FPS, fps)

        # 将内部缓冲区压到最小；不支持该属性的后端会安全忽略。
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # 输出实际使用的后端，便于排查跨平台摄像头问题。
        print(f"camera_backend={backend_name}")

        # 返回已经打开并配置的摄像头。
        return capture

    # 所有后端均失败时给出明确排查方向。
    raise RuntimeError(
        f"无法打开摄像头 {camera_index}。请检查系统摄像头权限或尝试 --camera 1。"
    )


class LatestFrameCamera:
    """后台持续采集图像，并覆盖尚未处理的旧帧。"""

    def __init__(self, capture: cv2.VideoCapture) -> None:
        """保存已经打开的摄像头，并创建后台采集线程。"""

        # 保存 OpenCV 摄像头对象。
        self._capture = capture

        # 条件变量负责通知推理线程有新帧到达。
        self._condition = threading.Condition()

        # 停止事件用于安全结束后台线程。
        self._stop_event = threading.Event()

        # 最新帧初始为空。
        self._latest_frame: Optional[CameraFrame] = None

        # 创建只负责采集的守护线程。
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="rtmpose-latest-frame-camera",
            daemon=True,
        )

        # 记录线程是否已经启动，避免重复启动。
        self._started = False

    def start(self) -> None:
        """启动后台采集；重复调用不会创建多个线程。"""

        # 已经启动时不执行任何操作。
        if self._started:
            return

        # 标记采集器已经启动。
        self._started = True

        # 启动后台线程。
        self._thread.start()

    def read_latest(
        self,
        after_sequence: int,
        timeout_seconds: float = 1.0,
    ) -> CameraFrame:
        """等待并返回序号大于指定值的最新帧。"""

        # 计算等待截止时间。
        deadline = time.monotonic() + max(0.0, timeout_seconds)

        # 在条件变量保护下检查最新帧。
        with self._condition:
            # 持续等待直到获得新帧、超时或采集器停止。
            while not self._stop_event.is_set():
                # 只返回比调用者上一帧更新的图像。
                if (
                    self._latest_frame is not None
                    and self._latest_frame.sequence > after_sequence
                ):
                    return self._latest_frame

                # 计算剩余等待时间。
                remaining_seconds = deadline - time.monotonic()

                # 超时后抛出明确异常。
                if remaining_seconds <= 0.0:
                    raise TimeoutError("摄像头在限定时间内没有提供新帧。")

                # 等待后台线程通知。
                self._condition.wait(remaining_seconds)

        # 采集器停止时不再返回旧帧。
        raise RuntimeError("摄像头采集已经停止。")

    def close(self) -> None:
        """停止后台线程并释放摄像头。"""

        # 尚未启动时只需释放设备。
        if not self._started:
            self._capture.release()
            return

        # 通知后台线程退出。
        self._stop_event.set()

        # 唤醒正在等待新帧的推理线程。
        with self._condition:
            self._condition.notify_all()

        # 等待当前一次摄像头读取自然完成。
        self._thread.join(timeout=1.0)

        # 后台线程退出后再释放 AVFoundation，避免跨线程释放异常。
        self._capture.release()

    def _capture_loop(self) -> None:
        """持续读取摄像头，并始终只保存最新一帧。"""

        # 从零开始生成连续帧序号。
        sequence = 0

        # 在收到停止请求前持续采集。
        while not self._stop_event.is_set():
            # 从摄像头读取一帧。
            succeeded, image_bgr = self._capture.read()

            # 暂时读取失败时短暂等待，避免空循环占满 CPU。
            if not succeeded:
                time.sleep(0.005)
                continue

            # 创建带时间戳的不可变帧对象。
            camera_frame = CameraFrame(
                sequence=sequence,
                image_bgr=image_bgr,
                captured_at=time.perf_counter(),
            )

            # 为下一帧递增序号。
            sequence += 1

            # 原子替换最新帧并通知推理线程。
            with self._condition:
                self._latest_frame = camera_frame
                self._condition.notify_all()
