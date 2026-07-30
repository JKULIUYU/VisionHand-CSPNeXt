# RTMPose-M Hand5 基线

本目录提供一层由项目维护的 RTMPose-M Hand5 推理接口，用于先验证
OpenMMLab 的完全可训练手部关键点基线，再逐步接入检测器、摄像头和灵巧手
重定向。项目只保留 RTMPose-M Hand5 推理链路所需的 MMPose 源码；项目自己的
接口、参数检查、设备选择和结果契约集中在本目录，便于后续替换模型或修改网络。

## 当前验证状态

- 模型：RTMPose-M Hand5，输入分辨率 `256 x 256`。
- 输出：一只手的 `21 x 2` 二维关键点及 `21` 个置信度。
- 骨干网络：CSPNeXt-M。
- 关键点头：RTMCCHead，使用 SimCC 坐标分类表示。
- Mac 加速：PyTorch MPS，不是 CUDA。
- Windows/Linux NVIDIA 加速：PyTorch CUDA。
- 上游版本：MMPose `759b39c13fea6ba094afc1fa932f51dc1b11cbf9`。
- 官方权重 SHA-256：
  `b74fb5941684fe13c337b8d4fce644293e12903fed5407f8b27921f107dc6003`。

M4 MacBook Air 上已经完成官方 OneHand10K 样例的端到端验证，实际选择
`mps`，输出形状为 `(21, 2)`，平均关键点置信度为 `0.7208`。在官方
`flip_test=True` 配置下，五十次纯姿态推理的平均延迟为 `49.25 ms`，
P95 为 `53.04 ms`，约为 `20.3 FPS`。该结果只代表当前机器和当前依赖组合。

## 为什么 Mac 不使用 CUDA

CUDA 是 NVIDIA GPU 的计算平台，Apple M4 不包含 NVIDIA GPU，因此不能安装
或使用 CUDA。Apple Silicon 对应的 PyTorch 加速后端是 MPS，它通过 Metal
调用 Apple GPU。代码中的 `auto` 设备策略为：

1. NVIDIA CUDA 可用时选择 `cuda`；
2. Apple MPS 可用时选择 `mps`；
3. 两者都不可用时选择 `cpu`。

同一套项目接口可以在 Mac MPS 和 4070 Windows/Linux CUDA 环境之间切换。

## 运行单图验证

在项目根目录执行：

```bash
./run_rtmpose_hand_macos.sh
```

结果保存在：

```text
build/rtmpose_hand_demo.jpg
```

也可以指定其他手部裁剪图：

```bash
./run_rtmpose_hand_macos.sh --image /absolute/path/to/hand.jpg
```

当前基线是 top-down 手部姿态模型。传入普通场景图像前，应先由手部检测器
提供 `x_min, y_min, x_max, y_max` 手框；官方样例已经是单手主体图，因此验证
阶段直接使用整幅图像作为手框。

## 测量纯姿态网络速度

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 \
  .venv-rtmpose/bin/python -m rtmpose_hand.benchmark
```

输出包括平均延迟、P50、P95 和纯姿态网络 FPS。该数字不包含摄像头采集、
手部检测、网络传输、绘制和灵巧手控制耗时，不能直接当作完整系统 FPS。

## 实时摄像头推理

在 Mac 项目根目录执行：

```bash
./run_rtmpose_camera_macos.sh
```

程序会显示实时摄像头窗口，按 `Q` 或 `Esc` 退出。画面包含：

- RTMDet-nano 检测的绿色手框；
- RTMPose-M Hand5 输出的二十一个关键点；
- 处理 FPS、检测耗时、姿态耗时和完整流水线耗时；
- RTMDet 与 RTMPose 实际使用的计算设备。

当前链路完全使用 OpenMMLab 模型，不依赖 MediaPipe：

```text
Mac 摄像头
  -> 只保留最新帧的后台采集器
  -> RTMDet-nano Hand 手框检测
  -> RTMPose-M Hand5 二十一点估计
  -> 关键点更新下一帧手框
  -> 实时骨架与性能指标
```

Mac 上 RTMDet 默认使用 CPU，因为 MMCV 2.1 的 NMS 算子没有 MPS 实现；
RTMPose 使用 MPS。检测器每四个处理帧刷新一次，其余帧通过关键点更新手框，
避免检测器限制整体帧率。当前 M4 实测约 `17.5 FPS`，典型姿态推理耗时约
`28-40 ms`。实际结果会随画面复杂度、手框数量和系统负载变化。

常用参数：

```bash
# 摄像头不是默认索引时
./run_rtmpose_camera_macos.sh --camera 1

# 降低检测频率，提高跟踪阶段帧率
./run_rtmpose_camera_macos.sh --detection-interval 6

# 提高检测阈值，减少复杂背景误检
./run_rtmpose_camera_macos.sh --detection-threshold 0.45
```

Windows/Linux NVIDIA 环境可让两个模型都使用 CUDA：

```bash
python -m rtmpose_hand.realtime_camera \
  --detector-device cuda \
  --pose-device cuda
```

## 项目接口

```python
from pathlib import Path

import cv2

from rtmpose_hand import RtmposeHandEstimator

image = cv2.imread("/absolute/path/to/hand.jpg")
estimator = RtmposeHandEstimator(
    config_path=Path("configs/rtmpose_m_hand5.py"),
    checkpoint_path=Path("checkpoints/rtmpose-m_hand5_256x256.pth"),
    device="auto",
)
result = estimator.infer(image)
print(result.keypoints_xy.shape)
print(result.scores.shape)
```

`RtmposeHandEstimator.infer` 也接受检测器产生的手框：

```python
result = estimator.infer(
    image,
    bounding_box_xyxy=[x_min, y_min, x_max, y_max],
)
```

## 当前环境版本

本机已验证组合：

| 依赖 | 版本 |
|---|---:|
| Python | 3.9 |
| PyTorch | 2.8.0 |
| MMCV | 2.1.0 |
| MMEngine | 0.10.7 |
| MMDetection | 3.2.0 |
| MMPose | 1.3.2 |

Apple Silicon 上的 MMCV 2.1.0 是本地源码编译版本。官方 Hand5 权重由旧版
OpenMMLab 工具链保存，PyTorch 2.6 以后默认采用更严格的权重反序列化策略。
本项目只在初始化明确可信的官方权重时临时启用旧格式兼容，加载结束后立即恢复
PyTorch 原始行为。不要把来源不明的 `.pth` 文件替换成项目权重。

## 代码边界

- `device.py`：统一选择 CUDA、MPS 或 CPU。
- `types.py`：定义稳定的二十一点输出数据契约。
- `estimator.py`：封装 MMPose 初始化、手框检查和单手推理。
- `detector.py`：封装 RTMDet-nano 手部检测器。
- `camera.py`：跨平台、只保留最新帧的摄像头采集。
- `realtime_camera.py`：完整实时检测与关键点追踪循环。
- `visualization.py`：绘制二十一点及骨架连接。
- `demo_image.py`：官方样例的最小可运行入口。
- `benchmark.py`：测量纯姿态网络延迟和吞吐量。

裁剪后的 MMPose 源码位于 `third_party/mmpose-upstream`，并纳入项目版本管理。
其中保留 RTMCCHead、SimCC、TopdownPoseEstimator、必要的数据变换、损失函数
和数据结构；训练工具、无关数据集、其他姿态任务、测试及文档均已移除。后续可
直接修改所保留的模型源码并进行实验版本管理。RTMDet-Nano 的 CSPNeXt、PAFPN
与检测头由固定版本的 MMDetection 依赖提供，项目配置位于
`configs/rtmdet_nano_hand.py`。
