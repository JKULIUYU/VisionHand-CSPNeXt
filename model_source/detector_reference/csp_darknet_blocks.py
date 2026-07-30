"""CSPDarknet 与 CSPNeXt 共用的输入重排、空间池化和骨干网络参考实现。"""

# 导入数学函数，用于设置 Kaiming 卷积初始化参数。
import math

# 导入 PyTorch，用于张量拼接和自动混合精度控制。
import torch
# 导入神经网络模块命名空间。
import torch.nn as nn
# 导入普通卷积模块和深度可分离卷积模块。
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
# 导入 MMEngine 模型基类，统一管理参数初始化。
from mmengine.model import BaseModule
# 导入批归一化基类，用于统一识别各种批归一化层。
from torch.nn.modules.batchnorm import _BatchNorm

# 导入模型注册器，使配置文件可以按名称构建本类。
from mmdet.registry import MODELS
# 导入 CSP 特征分流与融合层。
from ..layers import CSPLayer


class Focus(nn.Module):
    """把宽高方向的相邻像素重排到通道维。

    输入被按奇偶行列切成四块，每块宽高减半，再在通道维拼接。
    因而形状从 B×C×H×W 变为 B×4C×H/2×W/2，随后由卷积融合。

    参数说明：
        in_channels：输入通道数。
        out_channels：卷积融合后的输出通道数。
        kernel_size：融合卷积的卷积核尺寸。
        stride：融合卷积的步长。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
    """

    # 创建 Focus 重排后的通道融合卷积。
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=1,
                 stride=1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish')):
        # 初始化 PyTorch 模块基类。
        super().__init__()
        # 输入重排后通道扩大四倍，因此卷积输入通道为原通道的四倍。
        self.conv = ConvModule(
            in_channels * 4,
            out_channels,
            kernel_size,
            stride,
            padding=(kernel_size - 1) // 2,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

    # 定义 Focus 的空间切片、通道拼接和卷积融合过程。
    def forward(self, x):
        # 取偶数行与偶数列，形成左上采样子图。
        patch_top_left = x[..., ::2, ::2]
        # 取偶数行与奇数列，形成右上采样子图。
        patch_top_right = x[..., ::2, 1::2]
        # 取奇数行与偶数列，形成左下采样子图。
        patch_bot_left = x[..., 1::2, ::2]
        # 取奇数行与奇数列，形成右下采样子图。
        patch_bot_right = x[..., 1::2, 1::2]
        # 在通道维拼接四个子图，实现无参数的二倍空间下采样。
        x = torch.cat(
            (
                patch_top_left,
                patch_bot_left,
                patch_top_right,
                patch_bot_right,
            ),
            dim=1,
        )
        # 用卷积混合四组像素信息并得到设定的输出通道数。
        return self.conv(x)


class SPPBottleneck(BaseModule):
    """空间金字塔池化块，用多个感受野汇聚上下文。

    这里的 SPP 不是另一个完整网络。它先用 1x1 卷积压缩通道，再分别使用
    5x5、9x9、13x13 最大池化观察不同范围，最后拼接并用 1x1 卷积融合。
    stride 始终为 1，因此不会改变特征图宽高。

    参数说明：
        in_channels：输入通道数。
        out_channels：输出通道数。
        kernel_sizes：并行最大池化分支的卷积核尺寸。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        init_cfg：参数初始化配置。
    """

    # 创建通道压缩卷积、多尺度池化分支和输出融合卷积。
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_sizes=(5, 9, 13),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 init_cfg=None):
        # 让基类记录并执行参数初始化配置。
        super().__init__(init_cfg)
        # 将输入通道减半，降低多个池化分支的内存与计算成本。
        mid_channels = in_channels // 2
        # 先把通道减半，降低后续多分支池化与拼接的计算量。
        self.conv1 = ConvModule(
            in_channels,
            mid_channels,
            1,
            stride=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 并行的不同尺寸池化核，对应不同大小的空间感受野。
        self.poolings = nn.ModuleList([
            nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2)
            for ks in kernel_sizes
        ])
        # 拼接内容包括原特征和每个池化分支，因此通道倍数为分支数加一。
        conv2_channels = mid_channels * (len(kernel_sizes) + 1)
        # 原特征与各池化结果拼接后，用 1x1 卷积重新融合。
        self.conv2 = ConvModule(
            conv2_channels,
            out_channels,
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

    # 定义空间金字塔池化块的前向传播。
    def forward(self, x):
        """执行通道压缩、多尺度池化拼接和通道融合。"""
        # 先用 1x1 卷积压缩输入通道。
        x = self.conv1(x)
        # 临时关闭自动混合精度，避免最大池化拼接时出现精度兼容问题。
        with torch.cuda.amp.autocast(enabled=False):
            # 拼接原特征和三个池化分支，空间尺寸不变、通道数增加。
            x = torch.cat(
                [x] + [pooling(x) for pooling in self.poolings], dim=1)
        # 用 1x1 卷积融合不同感受野的通道信息。
        x = self.conv2(x)
        # 返回宽高不变、通道数已经统一的特征图。
        return x


# 把 CSPDarknet 注册到 MMDetection 的模型注册表。
@MODELS.register_module()
class CSPDarknet(BaseModule):
    """供 YOLO 系列使用的 CSPDarknet 骨干网络参考实现。

    参数说明：
        arch：选择 P5 或 P6 的阶段结构。
        deepen_factor：缩放每个 CSP 层堆叠的基本块数量。
        widen_factor：缩放各阶段的通道数。
        out_indices：指定返回哪些阶段的特征。
        frozen_stages：冻结从 Stem 开始的前若干阶段，负一表示不冻结。
        use_depthwise：是否使用深度可分离卷积。
        arch_ovewrite：自定义阶段结构，用于覆盖默认结构。
        spp_kernal_sizes：空间金字塔池化核尺寸。
        conv_cfg：卷积层配置。
        norm_cfg：归一化层配置。
        act_cfg：激活函数配置。
        norm_eval：训练时是否固定批归一化统计量。
        init_cfg：参数初始化配置。
    """

    # 每个阶段依次记录输入通道、输出通道、基本块数、残差开关和 SPP 开关。
    arch_settings = {
        'P5': [[64, 128, 3, True, False], [128, 256, 9, True, False],
               [256, 512, 9, True, False], [512, 1024, 3, False, True]],
        'P6': [[64, 128, 3, True, False], [128, 256, 9, True, False],
               [256, 512, 9, True, False], [512, 768, 3, True, False],
               [768, 1024, 3, False, True]]
    }

    # 根据结构配置创建 Stem 和全部特征提取阶段。
    def __init__(self,
                 arch='P5',
                 deepen_factor=1.0,
                 widen_factor=1.0,
                 out_indices=(2, 3, 4),
                 frozen_stages=-1,
                 use_depthwise=False,
                 arch_ovewrite=None,
                 spp_kernal_sizes=(5, 9, 13),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 norm_eval=False,
                 init_cfg=dict(
                     type='Kaiming',
                     layer='Conv2d',
                     a=math.sqrt(5),
                     distribution='uniform',
                     mode='fan_in',
                     nonlinearity='leaky_relu')):
        # 让基类保存并执行卷积参数初始化策略。
        super().__init__(init_cfg)
        # 读取指定 P5 或 P6 结构对应的阶段参数表。
        arch_setting = self.arch_settings[arch]
        # 用户提供自定义结构时覆盖内置阶段参数表。
        if arch_ovewrite:
            # 使用外部结构定义替代默认结构。
            arch_setting = arch_ovewrite
        # 确认所有输出索引都位于 Stem 和现有阶段范围内。
        assert set(out_indices).issubset(
            i for i in range(len(arch_setting) + 1))
        # 冻结阶段数量必须处于合法范围。
        if frozen_stages not in range(-1, len(arch_setting) + 1):
            # 配置越界时立即报错，避免训练过程中静默冻结错误层。
            raise ValueError('frozen_stages must be in range(-1, '
                             'len(arch_setting) + 1). But received '
                             f'{frozen_stages}')

        # 保存需要作为多尺度输出返回的阶段编号。
        self.out_indices = out_indices
        # 保存冻结阶段配置，训练模式切换时会使用。
        self.frozen_stages = frozen_stages
        # 保存深度可分离卷积开关。
        self.use_depthwise = use_depthwise
        # 保存批归一化统计量冻结开关。
        self.norm_eval = norm_eval
        # 根据开关选择后续阶段使用的卷积模块类型。
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        # Focus 先把相邻像素重排到通道维，再用卷积形成 Stem 输出。
        self.stem = Focus(
            3,
            int(arch_setting[0][0] * widen_factor),
            kernel_size=3,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        # 用字符串列表记录前向传播时各层的执行顺序。
        self.layers = ['stem']

        # 逐项读取阶段参数并动态构建每个 Stage。
        for i, (in_channels, out_channels, num_blocks, add_identity,
                use_spp) in enumerate(arch_setting):
            # 按宽度系数缩放本阶段输入通道数。
            in_channels = int(in_channels * widen_factor)
            # 按宽度系数缩放本阶段输出通道数。
            out_channels = int(out_channels * widen_factor)
            # 按深度系数缩放基本块数量，并保证至少保留一个块。
            num_blocks = max(round(num_blocks * deepen_factor), 1)
            # 创建列表，按执行顺序收集本阶段的子模块。
            stage = []
            # 先用步长为二的卷积完成空间下采样和通道变换。
            conv_layer = conv(
                in_channels,
                out_channels,
                3,
                stride=2,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)
            # 把下采样卷积放入当前阶段。
            stage.append(conv_layer)
            # 仅在结构表指定时插入空间金字塔池化模块。
            if use_spp:
                # 创建多尺度最大池化与通道融合模块。
                spp = SPPBottleneck(
                    out_channels,
                    out_channels,
                    kernel_sizes=spp_kernal_sizes,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg)
                # 把 SPP 模块接在下采样卷积之后。
                stage.append(spp)
            # 创建 CSP 分流、基本块加工和通道融合模块。
            csp_layer = CSPLayer(
                out_channels,
                out_channels,
                num_blocks=num_blocks,
                add_identity=add_identity,
                use_depthwise=use_depthwise,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)
            # 把 CSP 层接到当前阶段末尾。
            stage.append(csp_layer)
            # 将阶段列表包装成顺序容器并登记为模型子模块。
            self.add_module(f'stage{i + 1}', nn.Sequential(*stage))
            # 记录新阶段名称，供前向传播按顺序访问。
            self.layers.append(f'stage{i + 1}')

    # 冻结配置指定的 Stem 和前若干 Stage。
    def _freeze_stages(self):
        # 非负值表示至少需要冻结 Stem。
        if self.frozen_stages >= 0:
            # 遍历需要冻结的层编号。
            for i in range(self.frozen_stages + 1):
                # 根据保存的层名称取得实际子模块。
                m = getattr(self, self.layers[i])
                # 切换为评估模式，停止更新归一化统计量。
                m.eval()
                # 遍历该层内部的全部可训练参数。
                for param in m.parameters():
                    # 关闭梯度计算，使优化器不再更新这些参数。
                    param.requires_grad = False

    # 重写训练模式切换函数，同时应用冻结策略。
    def train(self, mode=True):
        # 先让父类递归切换全部子模块的训练或评估状态。
        super(CSPDarknet, self).train(mode)
        # 再把配置指定的阶段强制恢复为冻结状态。
        self._freeze_stages()
        # 训练模式且开启 norm_eval 时固定所有批归一化统计量。
        if mode and self.norm_eval:
            # 遍历模型中的全部子模块。
            for m in self.modules():
                # 找出普通批归一化及其派生类型。
                if isinstance(m, _BatchNorm):
                    # 将批归一化层设为评估模式，使用已有均值和方差。
                    m.eval()

    # 按顺序执行 Stem 和各 Stage，并收集指定尺度特征。
    def forward(self, x):
        # 创建列表保存需要交给后续网络的多尺度输出。
        outs = []
        # 遍历已记录的层名称及其顺序编号。
        for i, layer_name in enumerate(self.layers):
            # 根据名称取得当前需要执行的子模块。
            layer = getattr(self, layer_name)
            # 把上一层特征送入当前层。
            x = layer(x)
            # 只收集配置指定的阶段输出。
            if i in self.out_indices:
                # 保存当前尺度特征，供特征金字塔或检测头使用。
                outs.append(x)
        # 转成不可变元组，作为骨干网络的标准多尺度输出。
        return tuple(outs)
