# VisionHand-CSPNeXt

VisionHand-CSPNeXt is the standalone research workspace for fully open-source
hand detection and two-dimensional hand pose estimation. The local development
directory is named `VisionModel2`. This repository is intentionally separated
from `VisionHand`, which remains the stable MediaPipe-to-dexterous-hand control
project.

## Current Baseline

- Hand detector: RTMDet-Nano Hand
- Hand pose estimator: RTMPose-M Hand5
- Pose backbone: CSPNeXt-M
- Pose head: RTMCCHead with SimCC
- Output: 21 two-dimensional hand keypoints and confidence scores
- Acceleration: CUDA on NVIDIA systems, MPS on Apple Silicon, CPU fallback

The project-owned implementation is under `rtmpose_hand/`. A source-level
pruned MMPose runtime is under `third_party/mmpose-upstream/`; it retains only
the RTMPose-M Hand5 inference chain and its required support code.
The `xtcocotools` build uses the open-source `xtcocoapi` snapshot fixed at
commit `17252e742ed4306a6323d74055f4c15c75cba6ad`.

## Setup

On macOS:

```bash
./setup_macos.sh
```

Model checkpoints are intentionally excluded from Git history. Before running
the demos, place the trusted detector and pose-estimator checkpoints at:

```text
checkpoints/rtmdet_nano_hand.pth
checkpoints/rtmpose-m_hand5_256x256.pth
```

The detector and pose estimator use independent weights. Do not replace them
with untrusted `.pth` files.

Run the single-image smoke test:

```bash
./run_rtmpose_hand_macos.sh
```

Run real-time camera inference:

```bash
./run_rtmpose_camera_macos.sh
```

For implementation details, model boundaries, and benchmark notes, see
`rtmpose_hand/README_zh-CN.md`.

## Retained Model Path

```text
image
  -> RTMDet-Nano Hand bounding box
  -> top-down crop and affine transform
  -> CSPNeXt-M pose backbone
  -> RTMCCHead
  -> SimCC decoding
  -> 21 two-dimensional keypoints and confidence scores
```

Training tools, unrelated datasets, documentation sites, tests, 3D pose
models, whole-body models, and other MMPose configurations are not included.
See `third_party/mmpose-upstream/README.md` for the exact retained boundary and
upstream provenance.

## Project Boundary

This repository is used for model architecture study, training, evaluation,
occlusion robustness, temporal stability, and deployment optimization. Robot
retargeting, ROS 2 integration, and RH56E2 control remain in `VisionHand`.
## 模型源码从这里开始

神经网络架构、真实 PyTorch 前向文件和中文阅读顺序统一放在：

- [`model_source/README.md`](model_source/README.md)

不要从工程脚本或整个 OpenMMLab 目录开始翻。该入口已经把 RTMDet 手框检测器
和 RTMPose-M Hand5 姿态网络分开，并标明哪些是实际运行源码、哪些是依赖源码
的中文阅读副本。
