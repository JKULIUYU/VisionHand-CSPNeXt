# 正式模型源码阅读入口

本目录不再保存缩小版或结构等价的教学网络。这里收录或链接的都是当前项目所用
版本的正式源码，中文注释只解释代码，不改变网络结构、参数名称与计算行为。

## 一次训练迭代的真实调用顺序

```text
DataLoader 读入图像、关键点坐标和可见性
    |
    v
PoseDataPreprocessor.forward()
    图像搬到设备、归一化、补边、组成批次
    |
    v
BaseModel.train_step()
    调用 model(..., mode='loss')
    汇总 loss_kpt 等损失项
    |
    v
TopdownPoseEstimator.loss()
    CSPNeXt-M 提取特征
    RTMCCHead.loss() 预测 X/Y SimCC 分布
    |
    v
SimCCLabel.encode()
    真实二维坐标 -> X/Y 一维高斯标签
    |
    v
KLDiscretLoss.forward()
    预测分布与标签分布计算 KL 散度
    |
    v
OptimWrapper.update_params()
    loss.backward() -> 可选梯度裁剪 -> optimizer.step() -> zero_grad()
```

## 实际运行的姿态网络源码

目录：`pose_runtime/`

这些文件是符号链接，直接指向 `third_party/mmpose-upstream/mmpose/` 中当前运行的
正式 MMPose 源码。修改链接中的文件就是修改实际推理和训练行为。

1. `rtmcc_head.py`
   - CSPNeXt 特征如何变成 21 个关键点 token。
   - RTMCCBlock 如何融合关键点之间的信息。
   - X/Y 两个 SimCC 分类器如何输出坐标分布。
   - `loss()` 如何读取标签并调用关键点损失。
2. `rtmcc_block.py`
   - ScaleNorm、旋转位置编码、门控注意力和残差连接。
3. `simcc_label.py`
   - 真实坐标如何编码成 X/Y 一维高斯标签。
   - 推理分布如何解码回二维关键点坐标。

## 实际训练链源码

目录：`pose_training_runtime/`

这里同样是指向正式 MMPose 源码的符号链接。

1. `pose_data_preprocessor.py`
   - 批次图像的设备搬运、归一化、补边和批增强。
2. `base_pose_estimator.py`
   - `mode='loss'`、`mode='predict'` 与普通前向传播的统一入口。
3. `topdown_pose_estimator.py`
   - 训练时按 `backbone -> neck -> head.loss()` 计算损失。
4. `classification_loss.py`
   - 当前配置真正使用的 `KLDiscretLoss`。
5. `simcc_label.py`
   - 数据管线生成训练标签所用的正式编码器。

## 反向传播与参数更新源码

目录：`engine_training_runtime/`

这些文件是从当前 `.venv-rtmpose` 安装的 MMEngine 版本复制出的同版本源码阅读
副本。MMPose 的 Runner 实际调用同版本 MMEngine 包中的对应类。

1. `base_model.py`
   - `train_step()` 如何连接数据预处理、模型损失前向和优化器更新。
   - `parse_losses()` 如何只汇总名称中含 `loss` 的可求导张量。
2. `loops.py`
   - `EpochBasedTrainLoop` 如何遍历 epoch 和 mini-batch。
   - `run_iter()` 如何调用 `model.train_step()`。
3. `optimizer_wrapper.py`
   - `update_params()` 如何串起损失缩放、反向传播、更新和清梯度。
   - `backward()` 内部真正执行 `loss.backward()`。
   - `step()` 内部真正执行 `optimizer.step()`。

## 手框检测器参考源码

目录：`detector_reference/`

这些文件是从当前 MMDetection 版本提取的同版本阅读副本。运行时的 RTMDet 仍由
虚拟环境中的 `mmdet` 包提供，因此修改这里不会直接改变推理。

```text
RGB 图像
  -> CSPNeXt-Nano Backbone
  -> CSPNeXtPAFPN 多尺度融合
  -> RTMDetSepBNHead 分类与边框回归
  -> NMS
  -> 手部边界框
```

姿态模型在手框裁剪图上运行：

```text
手部裁剪图
  -> CSPNeXt-M Backbone
  -> RTMCCHead
  -> X/Y SimCC 分布
  -> 21 个二维关键点与置信度
```

两个模型都使用 CSPNeXt 思想，但规模、输出尺度、权重和训练任务不同，不能混用。

## 研究修改边界

- 关键点在遮挡后直接消失或坐标跳变：先看 `rtmcc_head.py`、
  `rtmcc_block.py`、标签可见性权重和时序模块。
- 手框本身丢失或裁剪错误：再看 `detector_reference/` 对应的 RTMDet 检测链。
- 修改损失前，先确认是标签权重把遮挡点屏蔽了，还是网络确实没有预测能力。
- 修改任何实际运行源码前应提交 Git 版本，避免后续无法区分上游实现与实验改动。
