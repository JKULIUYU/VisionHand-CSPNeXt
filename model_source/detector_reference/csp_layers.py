"""CSPNeXt 的核心网络块。

读架构时重点看 ``CSPNeXtBlock`` 和 ``CSPLayer``：

* ``CSPNeXtBlock``：两层卷积提取局部特征，可选残差连接。
* ``CSPLayer``：把输入拆成主分支和短接分支，主分支经过多个 Block，
  两路再拼接、通道注意力和 1x1 卷积融合。
"""

# 导入 PyTorch，用于张量拼接等基础运算。
import torch
# 导入神经网络模块命名空间，用于构造顺序容器。
import torch.nn as nn
# 导入标准卷积模块和深度可分离卷积模块。
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
# 导入 MMEngine 模型基类，统一处理参数初始化。
from mmengine.model import BaseModule
# 导入张量类型，便于标注函数输入与输出。
from torch import Tensor

# 导入配置类型别名，约束卷积、归一化和初始化配置。
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
# 导入通道注意力模块，用于重新加权拼接后的通道。
from .se_layer import ChannelAttention


class DarknetBottleneck(BaseModule):
    """Darknet 风格的两层瓶颈残差块。

    第一层 1x1 卷积改变通道数，第二层 3x3 卷积提取空间特征。
    输入输出形状一致且允许残差时，将输入直接加到卷积结果。

    参数说明：
        in_channels：输入通道数。
        out_channels：输出通道数。
        expansion：中间通道相对输出通道的缩放比例。
        add_identity：是否允许加入残差连接。
        use_depthwise：第二层是否使用深度可分离卷积。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        init_cfg：参数初始化配置。
    """

    # 创建瓶颈块内部的两层卷积及残差开关。
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 expansion: float = 0.5,
                 add_identity: bool = True,
                 use_depthwise: bool = False,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(
                     type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='Swish'),
                 init_cfg: OptMultiConfig = None) -> None:
        # 让基类记录并执行统一的参数初始化策略。
        super().__init__(init_cfg=init_cfg)
        # 按扩张比例计算瓶颈内部较窄的通道数。
        hidden_channels = int(out_channels * expansion)
        # 根据配置选择普通卷积或深度可分离卷积。
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        # 第一层 1x1 卷积负责压缩或调整通道。
        self.conv1 = ConvModule(
            in_channels,
            hidden_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 第二层 3x3 卷积负责提取局部空间特征并恢复输出通道。
        self.conv2 = conv(
            hidden_channels,
            out_channels,
            3,
            stride=1,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 只有输入输出通道一致时，逐元素残差相加才具有合法形状。
        self.add_identity = \
            add_identity and in_channels == out_channels

    # 定义单个瓶颈块从输入到输出的前向传播。
    def forward(self, x: Tensor) -> Tensor:
        """依次执行两层卷积，并按条件加入输入残差。"""
        # 保存原输入，供后面的残差连接使用。
        identity = x
        # 先用 1x1 卷积调整通道。
        out = self.conv1(x)
        # 再用 3x3 卷积提取空间特征。
        out = self.conv2(out)

        # 输入输出形状相同时，把原输入直接加回卷积结果。
        if self.add_identity:
            # 返回带残差的输出，改善深层网络中的梯度传播。
            return out + identity
        # 不满足残差条件时进入普通前馈返回路径。
        else:
            # 直接返回两层卷积计算出的结果。
            return out


class CSPNeXtBlock(BaseModule):
    """CSPNeXt 的基本残差块。

    第一个 3x3 卷积负责通道压缩和局部特征提取；第二个 5x5 深度可分离
    卷积扩大感受野。输入输出通道一致且允许残差时，将输入直接加到输出。

    参数说明：
        in_channels：输入通道数。
        out_channels：输出通道数。
        expansion：中间通道相对输出通道的缩放比例。
        add_identity：输入输出通道一致时是否加入残差。
        use_depthwise：第一层是否使用深度可分离卷积。
        kernel_size：第二层深度可分离卷积的卷积核尺寸。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        init_cfg：参数初始化配置。
    """

    # 创建 CSPNeXt 基本块内部的卷积和残差路径。
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 expansion: float = 0.5,
                 add_identity: bool = True,
                 use_depthwise: bool = False,
                 kernel_size: int = 5,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(
                     type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU'),
                 init_cfg: OptMultiConfig = None) -> None:
        # 让基类接管统一的参数初始化配置。
        super().__init__(init_cfg=init_cfg)
        # 根据扩张比例计算块内部的隐藏通道数。
        hidden_channels = int(out_channels * expansion)
        # 根据开关选择普通卷积或深度可分离卷积作为第一层。
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        # 3x3 卷积：先把通道压缩到 hidden_channels。
        self.conv1 = conv(
            in_channels,
            hidden_channels,
            3,
            stride=1,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 5x5 深度可分离卷积：以较低计算量扩大空间感受野。
        self.conv2 = DepthwiseSeparableConvModule(
            hidden_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 记录当前输入输出能否执行逐元素残差相加。
        self.add_identity = \
            add_identity and in_channels == out_channels

    # 定义 CSPNeXt 基本块的前向传播。
    def forward(self, x: Tensor) -> Tensor:
        """执行两层卷积，并在条件满足时加入残差连接。"""
        # 保存原输入，供残差路径使用。
        identity = x
        # 第一层卷积先调整通道并提取局部特征。
        out = self.conv1(x)
        # 第二层大卷积核深度可分离卷积扩大感受野。
        out = self.conv2(out)

        # 仅在输入输出通道一致且配置允许时执行残差相加。
        if self.add_identity:
            # 残差让深层网络更易训练，也保留原始特征。
            return out + identity
        # 不满足残差条件时进入普通前馈路径。
        else:
            # 返回卷积后的特征张量。
            return out


class CSPLayer(BaseModule):
    """跨阶段部分连接层，是 CSPNeXt 的主要特征融合模块。

    输入首先经过两个独立的 1x1 卷积形成两条支路：

    * 主分支：经过若干个 ``CSPNeXtBlock`` 深加工；
    * 短接分支：绕过这些 Block，保留较原始的信息。

    两条支路在通道维拼接，可选通道注意力，最后由 1x1 卷积融合。

    参数说明：
        in_channels：输入通道数。
        out_channels：输出通道数。
        expand_ratio：两条支路内部通道相对输出通道的比例。
        num_blocks：主分支串联的基本块数量。
        add_identity：基本块内部是否允许残差连接。
        use_depthwise：基本块是否使用深度可分离卷积。
        use_cspnext_block：使用 CSPNeXtBlock 还是 DarknetBottleneck。
        channel_attention：拼接后是否使用通道注意力。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        init_cfg：参数初始化配置。
    """

    # 创建 CSP 分流、主分支加工、通道拼接和最终融合结构。
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 expand_ratio: float = 0.5,
                 num_blocks: int = 1,
                 add_identity: bool = True,
                 use_depthwise: bool = False,
                 use_cspnext_block: bool = False,
                 channel_attention: bool = False,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(
                     type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='Swish'),
                 init_cfg: OptMultiConfig = None) -> None:
        # 让基类处理统一的参数初始化流程。
        super().__init__(init_cfg=init_cfg)
        # 根据配置选择主分支中反复堆叠的基本块类型。
        block = CSPNeXtBlock if use_cspnext_block else DarknetBottleneck
        # 计算主分支和短接分支各自使用的中间通道数。
        mid_channels = int(out_channels * expand_ratio)
        # 保存通道注意力开关，供前向传播判断。
        self.channel_attention = channel_attention
        # 主分支入口：后续会通过多个 CSPNeXtBlock。
        self.main_conv = ConvModule(
            in_channels,
            mid_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 短接分支：不经过深层 Block，用来保留原始信息和稳定梯度。
        self.short_conv = ConvModule(
            in_channels,
            mid_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 拼接后通道数为 2 * mid_channels，最终压回 out_channels。
        self.final_conv = ConvModule(
            2 * mid_channels,
            out_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

        # 主分支串联的核心卷积块数量由模型深度系数决定。
        self.blocks = nn.Sequential(*[
            block(
                mid_channels,
                mid_channels,
                1.0,
                add_identity,
                use_depthwise,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg) for _ in range(num_blocks)
        ])
        # 仅在开启通道注意力时创建对应模块。
        if channel_attention:
            # 通道注意力学习两条分支拼接后各通道的重要程度。
            self.attention = ChannelAttention(2 * mid_channels)

    # 定义 CSP 层完整的数据流。
    def forward(self, x: Tensor) -> Tensor:
        """执行“分流 -> 主分支加工 -> 拼接 -> 注意力 -> 融合”流程。"""
        # 短接分支只做通道对齐。
        x_short = self.short_conv(x)

        # 主分支通过多个 CSPNeXtBlock 提取更深层特征。
        x_main = self.main_conv(x)
        # 让通道对齐后的主分支继续通过全部基本块。
        x_main = self.blocks(x_main)

        # 在通道维拼接，两路的空间尺寸保持一致。
        x_final = torch.cat((x_main, x_short), dim=1)

        # 开启注意力时，对拼接后的每个通道学习一个权重。
        if self.channel_attention:
            # 用通道权重突出有效特征并压低无关响应。
            x_final = self.attention(x_final)
        # 用 1x1 卷积混合两路通道，得到本 Stage 的输出。
        return self.final_conv(x_final)
