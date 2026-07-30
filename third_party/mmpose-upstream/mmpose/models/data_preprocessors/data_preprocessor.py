"""姿态训练与推理共用的图像数据预处理器。"""
# 导入列表、可选值、序列和联合类型标注。
from typing import List, Optional, Sequence, Union

# 导入 NumPy，用于补边尺寸的向上取整。
import numpy as np
# 导入 PyTorch 张量接口。
import torch
# 导入 PyTorch 神经网络模块接口。
import torch.nn as nn
# 导入 MMEngine 通用图像数据预处理器。
from mmengine.model import ImgDataPreprocessor
# 导入序列元素类型检查函数。
from mmengine.utils import is_seq_of

# 导入 MMPose 模型注册表。
from mmpose.registry import MODELS


# 将姿态数据预处理器注册到模型注册表。
@MODELS.register_module()
# 定义姿态训练和推理共用的数据预处理器。
class PoseDataPreprocessor(ImgDataPreprocessor):
    """把 DataLoader 输出整理成姿态网络可以直接接收的批次。

    本类完成设备搬运、颜色通道转换、均值方差归一化、批次补边、张量堆叠，
    并把实际批次输入尺寸写入每个姿态样本。训练时还可以执行批级数据增强。

    参数:
        mean: 三个颜色通道的像素均值。
        std: 三个颜色通道的像素标准差。
        pad_size_divisor: 补边后宽高需要整除的数值。
        pad_value: 补边区域使用的像素值。
        bgr_to_rgb: 是否把 BGR 通道顺序转换成 RGB。
        rgb_to_bgr: 是否把 RGB 通道顺序转换成 BGR。
        non_blocking: 数据搬运到设备时是否使用非阻塞方式。
        batch_augments: 批级数据增强配置列表。
    """

    # 初始化基础图像预处理和可选批级增强模块。
    def __init__(self,
                 mean: Sequence[float] = None,
                 std: Sequence[float] = None,
                 pad_size_divisor: int = 1,
                 pad_value: Union[float, int] = 0,
                 bgr_to_rgb: bool = False,
                 rgb_to_bgr: bool = False,
                 non_blocking: Optional[bool] = False,
                 batch_augments: Optional[List[dict]] = None):
        # 父类负责设备搬运、颜色通道转换、均值方差归一化和补边。
        super().__init__(
            mean=mean,
            std=std,
            pad_size_divisor=pad_size_divisor,
            pad_value=pad_value,
            bgr_to_rgb=bgr_to_rgb,
            rgb_to_bgr=rgb_to_bgr,
            non_blocking=non_blocking)

        # 配置提供批级增强时构建对应模块列表。
        if batch_augments is not None:
            # 把配置中的批级数据增强逐个构建为 nn.Module。
            self.batch_augments = nn.ModuleList(
                [MODELS.build(aug) for aug in batch_augments])
        # 未配置批级增强时保存空值。
        else:
            # 空值可让前向传播快速跳过增强阶段。
            self.batch_augments = None

    # 执行一个批次的设备搬运、归一化、补边和可选增强。
    def forward(self, data: dict, training: bool = False) -> dict:
        """预处理一个批次，并返回 inputs 与 data_samples。"""
        # 父类补边前先计算每张原图最终应达到的尺寸。
        batch_pad_shape = self._get_pad_shape(data)
        # 执行设备搬运、归一化、通道转换、补边和 batch 堆叠。
        data = super().forward(data=data, training=training)
        # inputs 是 NCHW 图像张量；data_samples 保存标注和图像元信息。
        inputs, data_samples = data['inputs'], data['data_samples']

        # 补边可能改变图像尺寸，因此把实际输入尺寸写回每个样本。
        batch_input_shape = tuple(inputs[0].size()[-2:])
        # 逐个样本写入批次输入尺寸和自身补边尺寸。
        for data_sample, pad_shape in zip(data_samples, batch_pad_shape):
            # 更新当前样本的图像元信息。
            data_sample.set_metainfo({
                'batch_input_shape': batch_input_shape,
                'pad_shape': pad_shape
            })

        # 只有训练阶段才启用 MixUp 等批级数据增强。
        # 只有训练阶段且存在增强配置时才运行批级增强。
        if training and self.batch_augments is not None:
            # 按配置顺序执行每一个批级增强模块。
            for batch_aug in self.batch_augments:
                # 同时更新图像张量和对应姿态样本。
                inputs, data_samples = batch_aug(inputs, data_samples)

        # BaseModel.train_step() 会把这两个字段传给模型 forward。
        return {'inputs': inputs, 'data_samples': data_samples}

    # 计算批次中每张图像经过整除约束后的补边尺寸。
    def _get_pad_shape(self, data: dict) -> List[tuple]:
        """根据 pad_size_divisor 计算每张图的目标补边尺寸。"""
        # inputs 可能是 Tensor 列表，也可能已被默认 collate 堆成 NCHW Tensor。
        _batch_inputs = data['inputs']
        # pseudo_collate：逐张图仍保持独立 Tensor。
        if is_seq_of(_batch_inputs, torch.Tensor):
            # 创建当前批次的目标补边尺寸列表。
            batch_pad_shape = []
            # 逐张处理尚未堆叠的图像张量。
            for ori_input in _batch_inputs:
                # 向上取整到 pad_size_divisor 的整数倍。
                pad_h = int(
                    np.ceil(ori_input.shape[1] /
                            self.pad_size_divisor)) * self.pad_size_divisor
                # 计算宽度方向需要补齐到的最小整数倍尺寸。
                pad_w = int(
                    np.ceil(ori_input.shape[2] /
                            self.pad_size_divisor)) * self.pad_size_divisor
                # 保存当前图像的目标高宽。
                batch_pad_shape.append((pad_h, pad_w))
        # default_collate：输入已经是四维批次 Tensor。
        elif isinstance(_batch_inputs, torch.Tensor):
            # 已堆叠输入必须符合 NCHW 四维布局。
            assert _batch_inputs.dim() == 4, (
                'The input of `ImgDataPreprocessor` should be a NCHW tensor '
                'or a list of tensor, but got a tensor with shape: '
                f'{_batch_inputs.shape}')
            # 计算批次统一目标高度。
            pad_h = int(
                np.ceil(_batch_inputs.shape[1] /
                        self.pad_size_divisor)) * self.pad_size_divisor
            # 计算批次统一目标宽度。
            pad_w = int(
                np.ceil(_batch_inputs.shape[2] /
                        self.pad_size_divisor)) * self.pad_size_divisor
            # 为批次中的每张图复制同一个目标尺寸。
            batch_pad_shape = [(pad_h, pad_w)] * _batch_inputs.shape[0]
        # 其他输入类型不符合预处理器协议。
        else:
            # 抛出包含实际输入类型和值的异常。
            raise TypeError('Output of `cast_data` should be a dict '
                            'or a tuple with inputs and data_samples, but got'
                            f'{type(data)}: {data}')
        # 返回每张图像的目标补边尺寸。
        return batch_pad_shape
