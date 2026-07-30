"""使用官方 OneHand10K 样例验证 RTMPose-M Hand5。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .estimator import RtmposeHandEstimator
from .visualization import draw_hand_pose


def build_argument_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器。"""

    # 创建带有中文用途说明的参数解析器。
    parser = argparse.ArgumentParser(
        description="在单张手部图像上运行 RTMPose-M Hand5。"
    )

    # 输入图像默认使用 MMPose 仓库自带的 OneHand10K 测试样例。
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(
            "assets/onehand10k_sample.jpg"
        ),
        help="输入图像路径。",
    )

    # 默认使用项目固定的 Hand5 配置。
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/rtmpose_m_hand5.py"
        ),
        help="MMPose 配置文件路径。",
    )

    # 默认加载已经下载到本地检查点目录的权重。
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/rtmpose-m_hand5_256x256.pth"),
        help="模型权重路径。",
    )

    # auto 会在 Mac 上选择 MPS，在 NVIDIA 机器上选择 CUDA。
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="PyTorch 推理设备。",
    )

    # 默认输出到被 git 忽略的构建目录。
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/rtmpose_hand_demo.jpg"),
        help="可视化结果输出路径。",
    )

    # 返回配置完成的解析器。
    return parser


def main() -> int:
    """加载模型、执行一次推理并保存可视化结果。"""

    # 解析终端传入的参数。
    arguments = build_argument_parser().parse_args()

    # 使用 OpenCV 读取 BGR 图像。
    image_bgr = cv2.imread(str(arguments.image))

    # 图像读取失败时给出具体路径。
    if image_bgr is None:
        raise FileNotFoundError(f"无法读取图像: {arguments.image}")

    # 初始化统一的 RTMPose-M Hand5 推理接口。
    estimator = RtmposeHandEstimator(
        config_path=arguments.config,
        checkpoint_path=arguments.checkpoint,
        device=arguments.device,
    )

    # 样例图已经是手部裁剪，因此直接使用整幅图像作为手框。
    result = estimator.infer(image_bgr)

    # 将二十一点和骨架连接关系绘制到图像副本。
    visualized_image = draw_hand_pose(image_bgr, result)

    # 创建输出目录，避免首次运行时写入失败。
    arguments.output.parent.mkdir(parents=True, exist_ok=True)

    # 将结果编码并写入指定路径。
    write_succeeded = cv2.imwrite(
        str(arguments.output),
        visualized_image,
    )

    # OpenCV 写入失败时立即报告。
    if not write_succeeded:
        raise RuntimeError(f"无法写入结果图像: {arguments.output}")

    # 输出关键环境与结果信息，便于确认 MPS/CUDA 是否真正启用。
    print(f"device={estimator.device}")
    print(f"keypoints_shape={result.keypoints_xy.shape}")
    print(f"scores_shape={result.scores.shape}")
    print(f"mean_score={float(result.scores.mean()):.4f}")
    print(f"output={arguments.output.resolve()}")

    # 返回零表示程序执行成功。
    return 0


if __name__ == "__main__":
    # 通过模块方式启动时将 main 的返回值交给操作系统。
    raise SystemExit(main())
