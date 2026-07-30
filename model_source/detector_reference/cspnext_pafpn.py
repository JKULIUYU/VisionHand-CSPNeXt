"""RTMDet 的 CSPNeXt PAFPN 多尺度特征融合网络。

Backbone 输出多个分辨率的特征后，本模块先自顶向下传播强语义信息，
再自底向上传播精细定位信息，最后把各尺度通道统一后交给检测头。
"""

# 导入数学函数，用于设置 Kaiming 卷积初始化参数。
import math
# 导入序列与元组类型，明确多尺度输入输出的数据结构。
from typing import Sequence, Tuple

# 导入 PyTorch，用于多尺度特征的通道拼接。
import torch
# 导入神经网络模块命名空间，用于创建模块列表和上采样层。
import torch.nn as nn
# 导入普通卷积模块和深度可分离卷积模块。
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
# 导入 MMEngine 模型基类，统一管理参数初始化。
from mmengine.model import BaseModule
# 导入张量类型，标注前向传播的输入与输出。
from torch import Tensor

# 导入模型注册器，使配置文件可以按名称创建 PAFPN。
from mmdet.registry import MODELS
# 导入配置类型别名，约束网络配置和初始化配置。
from mmdet.utils import ConfigType, OptMultiConfig
# 导入 CSP 分流与融合层。
from ..layers import CSPLayer


# 把 CSPNeXtPAFPN 登记到 MMDetection 的模型注册表中。
@MODELS.register_module()
class CSPNeXtPAFPN(BaseModule):
    """带 CSPNeXt Block 的路径聚合特征金字塔。

    自顶向下路径：深层特征降通道、上采样，与浅层特征拼接。
    自底向上路径：融合结果下采样，再与较深层结果拼接。
    这样每个输出尺度同时含有定位细节和高层语义。

    参数说明：
        in_channels：骨干网络各尺度输入通道数。
        out_channels：每个输出尺度统一后的通道数。
        num_csp_blocks：每个 CSPLayer 堆叠的基本块数量。
        use_depthwise：是否使用深度可分离卷积。
        expand_ratio：CSP 两条支路内部通道的缩放比例。
        upsample_cfg：上采样倍率和插值方式配置。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        init_cfg：参数初始化配置。
    """

    # 创建自顶向下、自底向上和输出通道统一三部分结构。
    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int,
        num_csp_blocks: int = 3,
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        upsample_cfg: ConfigType = dict(scale_factor=2, mode='nearest'),
        conv_cfg: bool = None,
        norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: ConfigType = dict(type='Swish'),
        init_cfg: OptMultiConfig = dict(
            type='Kaiming',
            layer='Conv2d',
            a=math.sqrt(5),
            distribution='uniform',
            mode='fan_in',
            nonlinearity='leaky_relu')
    ) -> None:
        # 让基类保存并执行卷积参数初始化策略。
        super().__init__(init_cfg)
        # 保存每个输入尺度的通道数，前向传播会据此检查输入数量。
        self.in_channels = in_channels
        # 保存检测头要求的统一输出通道数。
        self.out_channels = out_channels

        # 根据配置选择普通卷积或深度可分离卷积。
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        # 自顶向下路径：深层特征上采样后与浅层高分辨率特征融合。
        self.upsample = nn.Upsample(**upsample_cfg)
        # 保存各层深层特征的通道压缩卷积。
        self.reduce_layers = nn.ModuleList()
        # 保存各层自顶向下拼接后的 CSP 融合模块。
        self.top_down_blocks = nn.ModuleList()
        # 从最低分辨率特征开始，逐级向高分辨率方向构建融合路径。
        for idx in range(len(in_channels) - 1, 0, -1):
            # 用 1x1 卷积把当前深层通道调整为相邻浅层通道数。
            self.reduce_layers.append(
                ConvModule(
                    in_channels[idx],
                    in_channels[idx - 1],
                    1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
            # 创建拼接后的 CSP 融合模块，输入通道是两路通道之和。
            self.top_down_blocks.append(
                CSPLayer(
                    in_channels[idx - 1] * 2,
                    in_channels[idx - 1],
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    use_depthwise=use_depthwise,
                    use_cspnext_block=True,
                    expand_ratio=expand_ratio,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))

        # 自底向上路径：把定位细节重新向深层尺度传递。
        self.downsamples = nn.ModuleList()
        # 保存各层自底向上拼接后的 CSP 融合模块。
        self.bottom_up_blocks = nn.ModuleList()
        # 从最高分辨率融合特征开始，逐级向低分辨率方向构建路径。
        for idx in range(len(in_channels) - 1):
            # 创建步长为二的卷积，把高分辨率特征下采样到下一尺度。
            self.downsamples.append(
                conv(
                    in_channels[idx],
                    in_channels[idx],
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
            # 创建下采样结果与深层特征拼接后的 CSP 融合模块。
            self.bottom_up_blocks.append(
                CSPLayer(
                    in_channels[idx] * 2,
                    in_channels[idx + 1],
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    use_depthwise=use_depthwise,
                    use_cspnext_block=True,
                    expand_ratio=expand_ratio,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))

        # 输出卷积把所有尺度统一为检测头要求的 out_channels。
        self.out_convs = nn.ModuleList()
        # 为每个尺度分别创建输出卷积。
        for i in range(len(in_channels)):
            # 用 3x3 卷积统一当前尺度的通道数并继续融合局部信息。
            self.out_convs.append(
                conv(
                    in_channels[i],
                    out_channels,
                    3,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))

    # 定义双向多尺度特征融合的完整前向流程。
    def forward(self, inputs: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        """融合 Backbone 输出的多尺度特征。

        输入是从高分辨率到低分辨率排列的特征元组。
        输出是尺度数量不变、语义和定位信息已经双向融合的特征元组。
        """
        # 输入特征数量必须与构造时记录的尺度数量完全一致。
        assert len(inputs) == len(self.in_channels)

        # 自顶向下：低分辨率深层特征 -> 上采样 -> 与浅层特征拼接。
        inner_outs = [inputs[-1]]
        # 从最低分辨率尺度向最高分辨率尺度逐级传播语义信息。
        for idx in range(len(self.in_channels) - 1, 0, -1):
            # 读取当前已经融合的最深层特征。
            feat_heigh = inner_outs[0]
            # 读取相邻的浅层高分辨率特征。
            feat_low = inputs[idx - 1]
            # 用对应的 1x1 卷积把深层特征通道调整到可拼接状态。
            feat_heigh = self.reduce_layers[len(self.in_channels) - 1 - idx](
                feat_heigh)
            # 用降通道后的特征替换列表中的旧深层特征。
            inner_outs[0] = feat_heigh

            # 将深层特征放大到与相邻浅层特征相同的空间尺寸。
            upsample_feat = self.upsample(feat_heigh)

            # 通道维拼接后，用 CSPLayer 消除简单拼接造成的特征割裂。
            inner_out = self.top_down_blocks[len(self.in_channels) - 1 - idx](
                torch.cat([upsample_feat, feat_low], 1))
            # 把新的高分辨率融合结果插到列表最前端。
            inner_outs.insert(0, inner_out)

        # 自底向上：高分辨率融合特征 -> 下采样 -> 与深层融合结果拼接。
        outs = [inner_outs[0]]
        # 从最高分辨率尺度向最低分辨率尺度逐级回传定位信息。
        for idx in range(len(self.in_channels) - 1):
            # 读取当前路径最末端的高分辨率融合特征。
            feat_low = outs[-1]
            # 读取自顶向下路径中相邻的深层融合特征。
            feat_height = inner_outs[idx + 1]
            # 用步长为二的卷积把高分辨率特征下采样。
            downsample_feat = self.downsamples[idx](feat_low)
            # 拼接下采样结果和深层特征，再通过 CSP 层融合。
            out = self.bottom_up_blocks[idx](
                torch.cat([downsample_feat, feat_height], 1))
            # 保存当前尺度的最终融合结果。
            outs.append(out)

        # 将各尺度输出通道统一，供同一种检测头处理。
        for idx, conv in enumerate(self.out_convs):
            # 对当前尺度应用对应的输出卷积。
            outs[idx] = conv(outs[idx])

        # 转成不可变元组，作为检测头的标准多尺度输入。
        return tuple(outs)
