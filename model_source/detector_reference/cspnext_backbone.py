"""RTMDet 使用的 CSPNeXt 主干网络。

主干前向路径：
输入图像 -> Stem -> Stage1 -> Stage2 -> Stage3 -> Stage4。
每个 Stage 的基本结构是：
步长为 2 的卷积下采样 -> 可选 SPP 空间金字塔池化 -> CSP 特征融合层。
"""

# 导入数学函数，用于设置 Kaiming 卷积初始化参数。
import math
# 导入序列与元组类型，明确多尺度输出的数据结构。
from typing import Sequence, Tuple

# 导入神经网络模块命名空间，用于构造 Stem 顺序容器。
import torch.nn as nn
# 导入标准卷积模块和深度可分离卷积模块。
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
# 导入 MMEngine 模型基类，统一管理初始化配置。
from mmengine.model import BaseModule
# 导入张量类型，标注前向传播的输入与输出。
from torch import Tensor
# 导入批归一化基类，用于统一冻结各种批归一化层。
from torch.nn.modules.batchnorm import _BatchNorm

# 导入模型注册器，使配置文件能够按名称创建 CSPNeXt。
from mmdet.registry import MODELS
# 导入配置类型别名，约束卷积、归一化和初始化参数。
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
# 导入 CSP 分流与融合层。
from ..layers import CSPLayer
# 导入空间金字塔池化瓶颈块。
from .csp_darknet import SPPBottleneck


# 把 CSPNeXt 登记到 MMDetection 的模型注册表中。
@MODELS.register_module()
class CSPNeXt(BaseModule):
    """RTMDet 使用的 CSPNeXt 特征提取主干。

    它不直接输出手框，只负责把 RGB 图像逐级变成低分辨率、高语义的特征图。
    检测配置通常取 Stage2、Stage3、Stage4 三个尺度交给 PAFPN。

    参数说明：
        arch：选择 P5 或 P6 的阶段结构。
        expand_ratio：CSP 两条支路内部通道的缩放比例。
        deepen_factor：缩放每个 CSP 层堆叠的基本块数量。
        widen_factor：缩放各阶段通道数。
        out_indices：指定返回哪些阶段的特征。
        frozen_stages：冻结 Stem 和前若干阶段，负一表示不冻结。
        use_depthwise：是否使用深度可分离卷积。
        arch_ovewrite：自定义阶段结构，用于覆盖默认结构。
        spp_kernel_sizes：空间金字塔池化核尺寸。
        channel_attention：CSP 拼接后是否加入通道注意力。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        norm_eval：训练时是否固定批归一化统计量。
        init_cfg：参数初始化配置。
    """
    # 每一项从左到右分别表示：
    # 输入通道、输出通道、CSP 块数量、是否使用残差、是否插入 SPP。
    arch_settings = {
        'P5': [[64, 128, 3, True, False], [128, 256, 6, True, False],
               [256, 512, 6, True, False], [512, 1024, 3, False, True]],
        'P6': [[64, 128, 3, True, False], [128, 256, 6, True, False],
               [256, 512, 6, True, False], [512, 768, 3, True, False],
               [768, 1024, 3, False, True]]
    }

    # 根据结构、深度和宽度配置创建完整 CSPNeXt 骨干网络。
    def __init__(
        self,
        arch: str = 'P5',
        deepen_factor: float = 1.0,
        widen_factor: float = 1.0,
        out_indices: Sequence[int] = (2, 3, 4),
        frozen_stages: int = -1,
        use_depthwise: bool = False,
        expand_ratio: float = 0.5,
        arch_ovewrite: dict = None,
        spp_kernel_sizes: Sequence[int] = (5, 9, 13),
        channel_attention: bool = True,
        conv_cfg: OptConfigType = None,
        norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: ConfigType = dict(type='SiLU'),
        norm_eval: bool = False,
        init_cfg: OptMultiConfig = dict(
            type='Kaiming',
            layer='Conv2d',
            a=math.sqrt(5),
            distribution='uniform',
            mode='fan_in',
            nonlinearity='leaky_relu')
    ) -> None:
        # 让基类保存并执行统一的参数初始化策略。
        super().__init__(init_cfg=init_cfg)
        # 读取 P5 或 P6 对应的阶段参数表。
        arch_setting = self.arch_settings[arch]
        # 提供自定义结构时，用它替换默认阶段参数表。
        if arch_ovewrite:
            # 保存用户给出的阶段结构。
            arch_setting = arch_ovewrite
        # 确认所有输出索引都处于 Stem 和现有 Stage 范围内。
        assert set(out_indices).issubset(
            i for i in range(len(arch_setting) + 1))
        # 检查冻结阶段数量是否越界。
        if frozen_stages not in range(-1, len(arch_setting) + 1):
            # 配置越界时立即终止，避免训练时冻结错误模块。
            raise ValueError('frozen_stages must be in range(-1, '
                             'len(arch_setting) + 1). But received '
                             f'{frozen_stages}')

        # 保存需要返回给 PAFPN 的阶段索引。
        self.out_indices = out_indices
        # 保存冻结阶段配置。
        self.frozen_stages = frozen_stages
        # 保存深度可分离卷积开关。
        self.use_depthwise = use_depthwise
        # 保存批归一化统计量冻结开关。
        self.norm_eval = norm_eval
        # 根据配置选择阶段下采样卷积的实现。
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        # Stem：第一次把 RGB 图像下采样到原尺寸的 1/2，并扩展通道。
        # 三个卷积连续使用，避免一次激进卷积造成过多低层细节损失。
        self.stem = nn.Sequential(
            ConvModule(
                3,
                int(arch_setting[0][0] * widen_factor // 2),
                3,
                padding=1,
                stride=2,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg),
            ConvModule(
                int(arch_setting[0][0] * widen_factor // 2),
                int(arch_setting[0][0] * widen_factor // 2),
                3,
                padding=1,
                stride=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg),
            ConvModule(
                int(arch_setting[0][0] * widen_factor // 2),
                int(arch_setting[0][0] * widen_factor),
                3,
                padding=1,
                stride=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg))
        # 保存前向传播的第一层名称。
        self.layers = ['stem']

        # 逐级构建 Stage。每经过一个 Stage，空间尺寸约缩小一半。
        for i, (in_channels, out_channels, num_blocks, add_identity,
                use_spp) in enumerate(arch_setting):
            # 按宽度系数缩放当前阶段的输入通道。
            in_channels = int(in_channels * widen_factor)
            # 按宽度系数缩放当前阶段的输出通道。
            out_channels = int(out_channels * widen_factor)
            # 按深度系数缩放基本块数量，并保证至少保留一个块。
            num_blocks = max(round(num_blocks * deepen_factor), 1)
            # 创建列表，按执行顺序收集当前阶段的子模块。
            stage = []
            # Stage 的第一个卷积 stride=2，负责下采样和通道变换。
            conv_layer = conv(
                in_channels,
                out_channels,
                3,
                stride=2,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)
            # 把下采样卷积加入当前阶段。
            stage.append(conv_layer)
            # 仅在结构表指定时插入 SPP。
            if use_spp:
                # SPP 只在指定的深层 Stage 使用，以多个感受野聚合上下文。
                spp = SPPBottleneck(
                    out_channels,
                    out_channels,
                    kernel_sizes=spp_kernel_sizes,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg)
                # 把 SPP 接在下采样卷积之后。
                stage.append(spp)
            # CSP 层把特征拆成主分支和捷径分支，再拼接融合。
            csp_layer = CSPLayer(
                out_channels,
                out_channels,
                num_blocks=num_blocks,
                add_identity=add_identity,
                use_depthwise=use_depthwise,
                use_cspnext_block=True,
                expand_ratio=expand_ratio,
                channel_attention=channel_attention,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)
            # 把 CSP 特征融合层接在当前阶段末尾。
            stage.append(csp_layer)
            # 将阶段列表包装成顺序容器并登记为模型子模块。
            self.add_module(f'stage{i + 1}', nn.Sequential(*stage))
            # 记录阶段名称，供前向传播按顺序访问。
            self.layers.append(f'stage{i + 1}')

    # 冻结配置指定的 Stem 和前若干 Stage。
    def _freeze_stages(self) -> None:
        # 非负值表示至少需要冻结 Stem。
        if self.frozen_stages >= 0:
            # 遍历所有需要冻结的层编号。
            for i in range(self.frozen_stages + 1):
                # 根据层名称取得实际子模块。
                m = getattr(self, self.layers[i])
                # 切换为评估模式，停止更新归一化统计量。
                m.eval()
                # 遍历当前子模块的全部参数。
                for param in m.parameters():
                    # 关闭梯度计算，使优化器不再更新这些参数。
                    param.requires_grad = False

    # 重写训练状态切换函数，同时应用冻结配置。
    def train(self, mode=True) -> None:
        # 先让父类递归切换全部子模块的训练或评估状态。
        super().train(mode)
        # 再把配置指定的阶段强制恢复为冻结状态。
        self._freeze_stages()
        # 训练模式且开启 norm_eval 时固定所有批归一化统计量。
        if mode and self.norm_eval:
            # 遍历模型内部的全部子模块。
            for m in self.modules():
                # 找出普通批归一化及其派生类型。
                if isinstance(m, _BatchNorm):
                    # 使用已有均值和方差，不再更新运行统计量。
                    m.eval()

    # 按顺序执行 Stem 和各 Stage，并返回指定的多尺度特征。
    def forward(self, x: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        """按 Stem 和各 Stage 顺序执行，并返回配置指定的多尺度特征。

        输入是形状通常为 B×3×H×W 的图像张量。
        输出是配置指定的多尺度特征元组。
        """
        # 创建列表保存需要交给 PAFPN 的多尺度特征。
        outs = []
        # 遍历 Stem 和全部 Stage 的名称与顺序编号。
        for i, layer_name in enumerate(self.layers):
            # 根据名称取得当前需要执行的子模块。
            layer = getattr(self, layer_name)
            # 把上一层输出送入当前层继续提取特征。
            x = layer(x)
            # 只收集配置指定的阶段输出。
            if i in self.out_indices:
                # 只保留配置中要求的 Stage 输出，减少无用特征传递。
                outs.append(x)
        # 转成不可变元组，符合检测器骨干网络的标准接口。
        return tuple(outs)
