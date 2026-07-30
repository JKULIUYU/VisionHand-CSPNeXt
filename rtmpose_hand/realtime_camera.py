"""RTMDet-nano 与 RTMPose-M Hand5 的实时摄像头演示。"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .camera import LatestFrameCamera, open_camera
from .detector import RtmDetHandDetector
from .estimator import RtmposeHandEstimator
from .types import HandPoseResult
from .visualization import draw_hand_pose


# 隐藏 MMDetection 仍使用旧 autocast 接口产生的已知弃用警告。
warnings.filterwarnings(
    "ignore",
    message="`torch.cuda.amp.autocast",
    category=FutureWarning,
)

# 隐藏旧版 RTMDet 网格生成接口的已知兼容性提醒。
warnings.filterwarnings(
    "ignore",
    message="torch.meshgrid:",
    category=UserWarning,
)


def build_argument_parser() -> argparse.ArgumentParser:
    """创建实时摄像头演示的命令行参数。"""

    # 创建带中文说明的参数解析器。
    parser = argparse.ArgumentParser(
        description="使用 RTMDet-nano 和 RTMPose-M Hand5 实时追踪一只手。"
    )

    # 指定 OpenCV 摄像头索引。
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引。")

    # 请求摄像头采集宽度。
    parser.add_argument("--width", type=int, default=640, help="采集宽度。")

    # 请求摄像头采集高度。
    parser.add_argument("--height", type=int, default=480, help="采集高度。")

    # 请求摄像头硬件帧率。
    parser.add_argument("--fps", type=float, default=30.0, help="采集帧率。")

    # 默认镜像显示，使交互方向与照镜子一致。
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="关闭镜像显示。",
    )

    # 自动模式在 Mac 上选择 MPS，在 NVIDIA 机器上选择 CUDA。
    parser.add_argument(
        "--pose-device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="RTMPose 推理设备。",
    )

    # Mac 的 MMCV NMS 暂不支持 MPS，因此检测器默认使用 CPU。
    parser.add_argument(
        "--detector-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="RTMDet 推理设备。",
    )

    # 置信度过低的检测框不交给姿态网络。
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.35,
        help="手部检测置信度阈值。",
    )

    # 检测器低频刷新，其余帧由关键点更新手框。
    parser.add_argument(
        "--detection-interval",
        type=int,
        default=4,
        help="每隔多少个处理帧重新运行一次检测器。",
    )

    # 设为正数时自动退出，便于无界面自检。
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="运行秒数，零表示持续运行。",
    )

    # 无界面模式只用于自动测试，不调用 imshow。
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="不显示窗口。",
    )

    # 返回配置完成的解析器。
    return parser


def bounding_box_from_pose(
    result: HandPoseResult,
    image_shape: tuple,
    score_threshold: float = 0.25,
    margin_ratio: float = 0.35,
) -> Optional[np.ndarray]:
    """根据可信关键点生成下一帧使用的扩展手框。"""

    # 选出置信度达到阈值的关键点。
    valid_points = result.keypoints_xy[result.scores >= score_threshold]

    # 少于五个可信点时不更新手框，避免错误关键点导致框漂移。
    if len(valid_points) < 5:
        return None

    # 计算关键点集合的左上角。
    minimum_xy = valid_points.min(axis=0)

    # 计算关键点集合的右下角。
    maximum_xy = valid_points.max(axis=0)

    # 计算关键点覆盖区域的宽高。
    size_xy = maximum_xy - minimum_xy

    # 根据较长边计算四周扩展距离。
    margin = max(float(size_xy.max()) * margin_ratio, 12.0)

    # 获取图像高度和宽度。
    image_height, image_width = image_shape[:2]

    # 扩展并限制左上角坐标。
    x_min = np.clip(minimum_xy[0] - margin, 0.0, image_width - 1.0)
    y_min = np.clip(minimum_xy[1] - margin, 0.0, image_height - 1.0)

    # 扩展并限制右下角坐标。
    x_max = np.clip(maximum_xy[0] + margin, 1.0, float(image_width))
    y_max = np.clip(maximum_xy[1] + margin, 1.0, float(image_height))

    # 返回单精度边界框。
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


def smooth_bounding_box(
    previous_box: Optional[np.ndarray],
    current_box: np.ndarray,
    current_weight: float = 0.45,
) -> np.ndarray:
    """对连续边界框做指数平滑，减少裁剪区域抖动。"""

    # 没有历史框时直接采用当前结果。
    if previous_box is None:
        return current_box.copy()

    # 按权重融合历史框和当前框。
    smoothed_box = (
        previous_box * (1.0 - current_weight)
        + current_box * current_weight
    )

    # 返回统一的单精度数组。
    return np.asarray(smoothed_box, dtype=np.float32)


def draw_runtime_overlay(
    image_bgr: np.ndarray,
    processing_fps: float,
    detector_ms: float,
    pose_ms: float,
    pipeline_ms: float,
    detector_device: str,
    pose_device: str,
    detection_score: float,
) -> None:
    """在画面左上角绘制实时性能和设备信息。"""

    # 组织三行紧凑运行信息。
    lines = (
        f"FPS {processing_fps:4.1f}  PIPE {pipeline_ms:5.1f} ms",
        f"DET {detector_ms:5.1f} ms  POSE {pose_ms:5.1f} ms",
        (
            f"RTMDet {detector_device.upper()}  "
            f"RTMPose {pose_device.upper()}  BOX {detection_score:.2f}"
        ),
    )

    # 绘制半透明深色背景。
    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (520, 92), (18, 25, 38), -1)
    cv2.addWeighted(overlay, 0.82, image_bgr, 0.18, 0.0, image_bgr)

    # 逐行绘制文字。
    for line_index, line in enumerate(lines):
        cv2.putText(
            image_bgr,
            line,
            (12, 25 + line_index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )


def main() -> int:
    """启动低延迟采集、手框检测、关键点估计和实时显示循环。"""

    # 解析命令行参数。
    arguments = build_argument_parser().parse_args()

    # 检测刷新间隔必须为正整数。
    if arguments.detection_interval <= 0:
        raise ValueError("--detection-interval 必须大于零。")

    # 加载 RTMDet-nano 手部检测器。
    detector = RtmDetHandDetector(
        config_path=Path(
            "configs/rtmdet_nano_hand.py"
        ),
        checkpoint_path=Path("checkpoints/rtmdet_nano_hand.pth"),
        device=arguments.detector_device,
        score_threshold=arguments.detection_threshold,
    )

    # 加载 RTMPose-M Hand5 姿态模型。
    pose_estimator = RtmposeHandEstimator(
        config_path=Path(
            "configs/rtmpose_m_hand5.py"
        ),
        checkpoint_path=Path("checkpoints/rtmpose-m_hand5_256x256.pth"),
        device=arguments.pose_device,
        enable_flip_test=False,
    )

    # 创建目标摄像头尺寸的黑色预热图像。
    warmup_image = np.zeros(
        (arguments.height, arguments.width, 3),
        dtype=np.uint8,
    )

    # 预热 RTMDet，排除第一次正式检测的图构建开销。
    detector.detect(warmup_image)

    # 预热 RTMPose 和 MPS 命令队列。
    pose_estimator.infer(
        warmup_image,
        [0.0, 0.0, float(arguments.width), float(arguments.height)],
    )

    # 打开并配置摄像头。
    capture = open_camera(
        camera_index=arguments.camera,
        width=arguments.width,
        height=arguments.height,
        fps=arguments.fps,
    )

    # 创建只保留最新帧的后台采集器。
    camera = LatestFrameCamera(capture)

    # 启动后台采集线程。
    camera.start()

    # 尚未处理任何摄像头帧。
    last_sequence = -1

    # 尚未建立手部跟踪框。
    tracked_box: Optional[np.ndarray] = None

    # 尚无检测置信度。
    detection_score = 0.0

    # 初始化检测器耗时。
    detector_ms = 0.0

    # 初始化姿态估计耗时。
    pose_ms = 0.0

    # 初始化流水线耗时。
    pipeline_ms = 0.0

    # 初始化平滑处理帧率。
    processing_fps = 0.0

    # 已处理帧计数从零开始。
    processed_frames = 0

    # 记录实时循环开始时间。
    started_at = time.perf_counter()

    try:
        # 持续处理最新摄像头帧。
        while True:
            # 等待一帧比上一帧更新的图像。
            camera_frame = camera.read_latest(last_sequence)

            # 更新已消费帧序号。
            last_sequence = camera_frame.sequence

            # 复制图像，避免绘制操作修改采集线程持有的最新帧。
            image_bgr = camera_frame.image_bgr.copy()

            # 摄像头后端忽略尺寸请求时，显式缩放到固定推理分辨率。
            if image_bgr.shape[:2] != (arguments.height, arguments.width):
                image_bgr = cv2.resize(
                    image_bgr,
                    (arguments.width, arguments.height),
                    interpolation=cv2.INTER_AREA,
                )

            # 默认镜像画面，使操作者动作方向符合直觉。
            if not arguments.no_mirror:
                image_bgr = cv2.flip(image_bgr, 1)

            # 记录当前处理帧起点。
            pipeline_started_at = time.perf_counter()

            # 按固定周期运行检测器；无手时也不重复处理每一帧。
            should_detect = (
                processed_frames % arguments.detection_interval == 0
            )

            # 按需要刷新手部检测框。
            if should_detect:
                # 记录检测器起点。
                detector_started_at = time.perf_counter()

                # 在完整摄像头画面中寻找一只手。
                detection = detector.detect(image_bgr)

                # 计算本次检测耗时。
                detector_ms = (
                    time.perf_counter() - detector_started_at
                ) * 1000.0

                # 有可信检测时更新跟踪框。
                if detection is not None:
                    tracked_box = smooth_bounding_box(
                        tracked_box,
                        detection.bounding_box_xyxy,
                    )
                    detection_score = detection.score

                # 首次检测失败时保持无手状态。
                elif tracked_box is None:
                    detection_score = 0.0

            # 当前有手框时运行姿态估计。
            if tracked_box is not None:
                # 记录姿态估计起点。
                pose_started_at = time.perf_counter()

                # 使用当前跟踪框估计二十一点。
                pose_result = pose_estimator.infer(image_bgr, tracked_box)

                # 计算姿态估计耗时。
                pose_ms = (
                    time.perf_counter() - pose_started_at
                ) * 1000.0

                # 根据最新关键点更新下一帧手框。
                pose_box = bounding_box_from_pose(
                    pose_result,
                    image_bgr.shape,
                )

                # 关键点质量足够时平滑更新手框。
                if pose_box is not None:
                    tracked_box = smooth_bounding_box(
                        tracked_box,
                        pose_box,
                    )

                # 在图像副本上绘制 RTMPose 的二十一点骨架。
                image_bgr = draw_hand_pose(image_bgr, pose_result)

                # 将当前跟踪框绘制为绿色矩形。
                box = np.rint(tracked_box).astype(int)
                cv2.rectangle(
                    image_bgr,
                    (box[0], box[1]),
                    (box[2], box[3]),
                    (70, 220, 110),
                    2,
                )

            # 没有手框时将姿态耗时归零。
            else:
                pose_ms = 0.0

                # 在画面中提示当前未检测到手。
                cv2.putText(
                    image_bgr,
                    "NO HAND",
                    (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 180, 255),
                    2,
                    cv2.LINE_AA,
                )

            # 计算当前处理帧完整耗时。
            current_pipeline_ms = (
                time.perf_counter() - pipeline_started_at
            ) * 1000.0

            # 使用指数平滑减少画面指标跳动。
            pipeline_ms = (
                current_pipeline_ms
                if processed_frames == 0
                else pipeline_ms * 0.85 + current_pipeline_ms * 0.15
            )

            # 将平滑流水线耗时换算为处理帧率。
            processing_fps = 1000.0 / max(pipeline_ms, 0.001)

            # 绘制运行时指标。
            draw_runtime_overlay(
                image_bgr=image_bgr,
                processing_fps=processing_fps,
                detector_ms=detector_ms,
                pose_ms=pose_ms,
                pipeline_ms=pipeline_ms,
                detector_device=detector.device,
                pose_device=pose_estimator.device,
                detection_score=detection_score,
            )

            # 有界面模式下显示实时窗口。
            if not arguments.no_display:
                cv2.imshow("RTMDet + RTMPose Hand5", image_bgr)

                # 读取键盘输入。
                pressed_key = cv2.waitKey(1) & 0xFF

                # Q 或 Escape 立即退出。
                if pressed_key in (ord("q"), 27):
                    break

            # 增加已处理帧计数。
            processed_frames += 1

            # 每三十帧输出一次终端状态，便于无界面调试。
            if processed_frames % 30 == 0:
                print(
                    f"frames={processed_frames} "
                    f"fps={processing_fps:.1f} "
                    f"det_ms={detector_ms:.1f} "
                    f"pose_ms={pose_ms:.1f}"
                )

            # 达到指定运行时间时自动退出。
            if (
                arguments.duration > 0.0
                and time.perf_counter() - started_at >= arguments.duration
            ):
                break

    finally:
        # 无论正常退出或发生异常，都释放摄像头。
        camera.close()

        # 关闭 OpenCV 创建的全部窗口。
        cv2.destroyAllWindows()

    # 输出最终处理统计。
    print(f"processed_frames={processed_frames}")
    print(f"final_processing_fps={processing_fps:.2f}")
    print(f"last_detector_ms={detector_ms:.2f}")
    print(f"last_pose_ms={pose_ms:.2f}")

    # 正常结束。
    return 0


if __name__ == "__main__":
    # 通过模块方式运行时将返回值交给操作系统。
    raise SystemExit(main())
