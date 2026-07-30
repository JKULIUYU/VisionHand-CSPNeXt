"""测量 RTMPose-M Hand5 纯姿态网络的单手推理速度。"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import List

import cv2
import torch

from .estimator import RtmposeHandEstimator


def build_argument_parser() -> argparse.ArgumentParser:
    """创建速度测试命令行参数解析器。"""

    # 创建命令行解析器，并明确本测试不包含手部检测器耗时。
    parser = argparse.ArgumentParser(
        description="测试 RTMPose-M Hand5 单手姿态估计耗时。"
    )

    # 默认使用 MMPose 仓库随附的 OneHand10K 单手样例。
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(
            "assets/onehand10k_sample.jpg"
        ),
        help="测试图像路径。",
    )

    # 默认使用已经固定的 RTMPose-M Hand5 官方配置。
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/rtmpose_m_hand5.py"
        ),
        help="MMPose 配置文件路径。",
    )

    # 默认读取项目检查点目录中的官方 Hand5 权重。
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/rtmpose-m_hand5_256x256.pth"),
        help="模型权重路径。",
    )

    # auto 会在 Apple Silicon 上选择 MPS，在 NVIDIA 机器上选择 CUDA。
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="PyTorch 推理设备。",
    )

    # 预热阶段不计入统计，用来排除首次编译和缓存建立的额外耗时。
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="正式计时前的预热次数。",
    )

    # 正式迭代次数越多，均值和分位数越稳定。
    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="正式计时次数。",
    )

    # 返回已经定义全部参数的解析器。
    return parser


def synchronize_device(device: str) -> None:
    """等待异步加速器完成当前队列中的全部算子。"""

    # CUDA 算子默认异步执行，计时边界前必须主动同步。
    if device == "cuda":
        torch.cuda.synchronize()

    # MPS 同样使用异步命令队列，需要同步后才能得到真实耗时。
    elif device == "mps":
        torch.mps.synchronize()


def percentile(values: List[float], ratio: float) -> float:
    """使用最近秩方法计算耗时分位数。"""

    # 对耗时从小到大排序，避免修改调用者维护的原始顺序。
    sorted_values = sorted(values)

    # 将分位比例映射到合法数组索引。
    index = min(
        len(sorted_values) - 1,
        max(0, round((len(sorted_values) - 1) * ratio)),
    )

    # 返回指定位置的耗时值。
    return sorted_values[index]


def main() -> int:
    """初始化模型、预热设备并输出延迟与吞吐量。"""

    # 解析终端参数。
    arguments = build_argument_parser().parse_args()

    # 计时次数必须为正数，否则无法计算统计指标。
    if arguments.iterations <= 0:
        raise ValueError("--iterations 必须大于零。")

    # 预热次数允许为零，但不能是负数。
    if arguments.warmup < 0:
        raise ValueError("--warmup 不能小于零。")

    # 使用 OpenCV 读取测试图像。
    image_bgr = cv2.imread(str(arguments.image))

    # 输入路径错误时立即停止，避免把图像问题误判为模型问题。
    if image_bgr is None:
        raise FileNotFoundError(f"无法读取图像: {arguments.image}")

    # 初始化与单图演示完全相同的推理器。
    estimator = RtmposeHandEstimator(
        config_path=arguments.config,
        checkpoint_path=arguments.checkpoint,
        device=arguments.device,
    )

    # 预热模型，排除首次图优化和内存分配带来的异常高耗时。
    for _ in range(arguments.warmup):
        estimator.infer(image_bgr)

    # 确保预热任务已经全部执行完毕。
    synchronize_device(estimator.device)

    # 保存每一次端到端姿态估计耗时，单位为毫秒。
    latency_milliseconds: List[float] = []

    # 执行固定次数的正式计时。
    for _ in range(arguments.iterations):
        # 同步设备，保证本轮开始前不存在上一轮遗留任务。
        synchronize_device(estimator.device)

        # 使用高精度单调时钟记录起点。
        start_time = time.perf_counter()

        # 对同一张单手图像执行一次完整 top-down 姿态估计。
        estimator.infer(image_bgr)

        # 等待当前推理真正完成，避免只测到任务提交耗时。
        synchronize_device(estimator.device)

        # 将秒转换为毫秒并保存。
        latency_milliseconds.append(
            (time.perf_counter() - start_time) * 1000.0
        )

    # 计算平均延迟。
    mean_latency = statistics.fmean(latency_milliseconds)

    # 根据平均延迟换算单手姿态网络每秒可处理的帧数。
    frames_per_second = 1000.0 / mean_latency

    # 输出设备和样本规模，便于不同机器之间复现实验。
    print(f"device={estimator.device}")
    print(f"iterations={arguments.iterations}")

    # 输出平均值以及更能反映实时抖动的 P50、P95。
    print(f"mean_latency_ms={mean_latency:.3f}")
    print(f"p50_latency_ms={percentile(latency_milliseconds, 0.50):.3f}")
    print(f"p95_latency_ms={percentile(latency_milliseconds, 0.95):.3f}")
    print(f"pose_only_fps={frames_per_second:.2f}")

    # 正常结束进程。
    return 0


if __name__ == "__main__":
    # 通过模块方式运行时将 main 的返回值交给操作系统。
    raise SystemExit(main())
