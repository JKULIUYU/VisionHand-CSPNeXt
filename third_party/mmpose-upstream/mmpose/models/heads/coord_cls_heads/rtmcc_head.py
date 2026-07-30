"""RTMPose 的关键点预测头。

这是姿态网络中最值得优先阅读的文件。CSPNeXt 骨干网络输出二维特征图后，
本模块完成以下工作：

1. 用卷积把通道数变成关键点数 K，本项目 K=21；
2. 把每个关键点的二维特征图展开成一个 token；
3. 用全连接层压缩 token；
4. 用 RTMCCBlock 在 21 个关键点之间建模全局依赖；
5. 分别预测 X 轴和 Y 轴上的一维 SimCC 概率分布。

所以它不是手部目标检测器，而是“已知手框后，预测 21 个关键点坐标”的网络头。
"""
# 导入警告模块，用于在可视化归一化可能改变分数时提醒用户。
import warnings
# 导入类型标注工具，使函数参数和返回值更容易理解。
from typing import Optional, Sequence, Tuple, Union

# 导入 PyTorch，负责张量运算和网络层实现。
import torch
# 导入分布式进程信息函数，避免多进程重复打印同一条警告。
from mmengine.dist import get_dist_info
# 导入像素级结果容器，用来封装可视化热图。
from mmengine.structures import PixelData
# 导入张量类型和神经网络模块命名空间。
from torch import Tensor, nn

# 导入 SimCC 分布归一化函数，仅用于生成可视化结果。
from mmpose.codecs.utils import get_simcc_normalized
# 导入 SimCC 关键点准确率计算函数，用于训练日志。
from mmpose.evaluation.functional import simcc_pck_accuracy
# 导入 RTMCC 核心块和尺度归一化层。
from mmpose.models.utils.rtmcc_block import RTMCCBlock, ScaleNorm
# 导入水平翻转预测恢复函数。
from mmpose.models.utils.tta import flip_vectors
# 导入编解码器和模型注册表。
from mmpose.registry import KEYPOINT_CODECS, MODELS
# 导入张量转 NumPy 数组的工具函数。
from mmpose.utils.tensor_utils import to_numpy
# 导入 MMPose 使用的配置、实例和样本类型标注。
from mmpose.utils.typing import (ConfigType, InstanceList, OptConfigType,
                                 OptSampleList)
# 导入所有关键点预测头共同继承的基类。
from ..base_head import BaseHead

# 定义“可选整数序列”的简写类型，供配置接口使用。
OptIntSeq = Optional[Sequence[int]]


# 把本类注册到 MMPose 模型注册表，配置文件才能通过名称创建它。
@MODELS.register_module()
# 定义 RTMPose 使用的二维关键点坐标分类头。
class RTMCCHead(BaseHead):
    """RTMPose 的自顶向下关键点预测头。

    输入为骨干网络最后一级特征图，输出为每个关键点的 X/Y 一维坐标分布。
    核心结构是“大核卷积 + MLP + GAU + 两个坐标分类器”。

    参数:
        in_channels: 输入特征图的通道数。
        out_channels: 输出关键点数，本项目为 21。
        input_size: 网络输入图像尺寸，顺序为宽和高。
        in_featuremap_size: 输入本预测头的特征图尺寸。
        simcc_split_ratio: 原图坐标轴离散化时的放大比例。
        final_layer_kernel_size: 最后一个二维卷积层的卷积核尺寸。
        gau_cfg: 门控注意力单元的结构配置。
        loss: 关键点损失函数配置。
        decoder: 将 SimCC 分布还原为坐标的解码器配置。
        init_cfg: 网络参数初始化配置。
    """

    # 初始化关键点预测头的网络层、损失函数和解码器。
    def __init__(
        self,
        in_channels: Union[int, Sequence[int]],
        out_channels: int,
        input_size: Tuple[int, int],
        in_featuremap_size: Tuple[int, int],
        simcc_split_ratio: float = 2.0,
        final_layer_kernel_size: int = 1,
        gau_cfg: ConfigType = dict(
            hidden_dims=256,
            s=128,
            expansion_factor=2,
            dropout_rate=0.,
            drop_path=0.,
            act_fn='ReLU',
            use_rel_bias=False,
            pos_enc=False),
        loss: ConfigType = dict(type='KLDiscretLoss', use_target_weight=True),
        decoder: OptConfigType = None,
        init_cfg: OptConfigType = None,
    ):

        # 未显式提供初始化方案时，使用本类给出的默认方案。
        if init_cfg is None:
            # 读取卷积、批归一化和线性层的默认初始化配置。
            init_cfg = self.default_init_cfg

        # 调用父类构造函数，让 MMEngine 记录并执行初始化配置。
        super().__init__(init_cfg)

        # 保存输入通道数，后续用于构造通道映射卷积。
        self.in_channels = in_channels
        # 保存关键点数量，也就是最终卷积层的输出通道数。
        self.out_channels = out_channels
        # 保存输入图像尺寸，用于计算 X 轴和 Y 轴分类数量。
        self.input_size = input_size
        # 保存输入特征图尺寸，用于计算展平后的特征长度。
        self.in_featuremap_size = in_featuremap_size
        # 保存 SimCC 坐标轴离散化倍率。
        self.simcc_split_ratio = simcc_split_ratio

        # 训练时比较预测 SimCC 分布与标签分布；纯推理时不会进入 loss()。
        self.loss_module = MODELS.build(loss)
        # 仅当配置提供了解码器时才创建坐标解码器。
        if decoder is not None:
            # 根据配置从关键点编解码器注册表中构建解码器。
            self.decoder = KEYPOINT_CODECS.build(decoder)
        # 没有解码器配置时明确保存空值。
        else:
            # 空解码器表示当前预测头不能独立把分布转换成坐标。
            self.decoder = None

        # 当前实现只支持单个输入特征图，不支持多层特征选择。
        if isinstance(in_channels, (tuple, list)):
            # 输入多个通道配置时立即报错，避免静默使用错误特征。
            raise ValueError(
                f'{self.__class__.__name__} does not support selecting '
                'multiple input features.')

        # 每个关键点特征图展开后的长度。例如 8x8 特征图对应 64。
        flatten_dims = self.in_featuremap_size[0] * self.in_featuremap_size[1]

        # 网络块 1：把骨干网络通道数转换为关键点数。
        # 输入 [B, C, H, W]，输出 [B, K, H, W]，本项目 K=21。
        self.final_layer = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=final_layer_kernel_size,
            stride=1,
            padding=final_layer_kernel_size // 2)
        # 网络块 2：把每个关键点的 HxW 特征压缩为 hidden_dims 维 token。
        # 输入 [B, K, H*W]，输出 [B, K, hidden_dims]。
        self.mlp = nn.Sequential(
            ScaleNorm(flatten_dims),
            nn.Linear(flatten_dims, gau_cfg['hidden_dims'], bias=False))

        # SimCC 将原图坐标轴离散化。256 像素乘 2.0 后，每条轴有 512 类。
        W = int(self.input_size[0] * self.simcc_split_ratio)
        # 计算 Y 轴离散分类数，例如 256 乘 2 得到 512 类。
        H = int(self.input_size[1] * self.simcc_split_ratio)

        # 网络块 3：Gated Attention Unit。
        # 21 个 token 分别代表 21 个手部关键点，GAU 让各关键点交换信息，
        # 例如利用腕点、MCP 和相邻指节之间的结构关系修正局部预测。
        self.gau = RTMCCBlock(
            self.out_channels,
            gau_cfg['hidden_dims'],
            gau_cfg['hidden_dims'],
            s=gau_cfg['s'],
            expansion_factor=gau_cfg['expansion_factor'],
            dropout_rate=gau_cfg['dropout_rate'],
            drop_path=gau_cfg['drop_path'],
            attn_type='self-attn',
            act_fn=gau_cfg['act_fn'],
            use_rel_bias=gau_cfg['use_rel_bias'],
            pos_enc=gau_cfg['pos_enc'])

        # 网络块 4：创建 X 轴坐标分类器，不直接回归浮点坐标。
        self.cls_x = nn.Linear(gau_cfg['hidden_dims'], W, bias=False)
        # 创建独立的 Y 轴坐标分类器，使两条坐标轴分别学习概率分布。
        self.cls_y = nn.Linear(gau_cfg['hidden_dims'], H, bias=False)

    # 执行一次关键点预测头的前向传播。
    def forward(self, feats: Tuple[Tensor]) -> Tuple[Tensor, Tensor]:
        """执行关键点头前向传播。

        参数:
            feats: 骨干网络输出的多尺度特征；本模型只使用最后一级。

        返回:
            pred_x: [B, K, W*split_ratio]，各关键点的 X 轴分类得分。
            pred_y: [B, K, H*split_ratio]，各关键点的 Y 轴分类得分。
        """
        # 只取 CSPNeXt 最后一级、语义最强的特征图。
        feats = feats[-1]

        # 通道映射：每一个输出通道对应一个手部关键点。
        feats = self.final_layer(feats)  # [B, C, H, W] -> [B, K, H, W]

        # 把每个关键点的二维空间特征展开成一维向量。
        feats = torch.flatten(feats, 2)

        # 对每个关键点单独做归一化和线性投影。
        feats = self.mlp(feats)  # [B, K, H*W] -> [B, K, hidden]

        # 在关键点 token 之间建模全局关系。
        feats = self.gau(feats)

        # 将结构化关键点 token 投影为 X 轴坐标分布。
        pred_x = self.cls_x(feats)
        # 将同一份结构化关键点 token 投影为 Y 轴坐标分布。
        pred_y = self.cls_y(feats)

        # 同时返回 X 轴和 Y 轴的未归一化分类得分。
        return pred_x, pred_y

    # 将网络特征转换成最终关键点实例结果。
    def predict(
        self,
        feats: Tuple[Tensor],
        batch_data_samples: OptSampleList,
        test_cfg: OptConfigType = {},
    ) -> InstanceList:
        """从骨干网络特征生成最终关键点预测。

        参数:
            feats: 骨干网络多阶段特征；启用测试增强时包含原图和翻转图两组特征。
            batch_data_samples: 当前批次的数据样本及其元信息。
            test_cfg: 推理配置，例如翻转测试和是否输出一维坐标分布。

        返回:
            每个实例的关键点坐标、关键点置信度，以及可选的 X/Y 一维分布。
        """

        # 检查是否启用了水平翻转测试增强。
        if test_cfg.get('flip_test', False):
            # 水平翻转测试增强：原图与翻转图各推理一次，再把预测对齐后求平均。
            assert isinstance(feats, list) and len(feats) == 2
            # 读取左右关键点在水平翻转后的索引对应关系。
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            # 拆出原始图像和翻转图像对应的两组骨干特征。
            _feats, _feats_flip = feats

            # 对原始图像特征执行前向传播。
            _batch_pred_x, _batch_pred_y = self.forward(_feats)

            # 对水平翻转图像特征执行前向传播。
            _batch_pred_x_flip, _batch_pred_y_flip = self.forward(_feats_flip)
            # 把翻转结果恢复到原图坐标方向和关键点顺序。
            _batch_pred_x_flip, _batch_pred_y_flip = flip_vectors(
                _batch_pred_x_flip,
                _batch_pred_y_flip,
                flip_indices=flip_indices)

            # 对原图与翻转图的 X 轴预测取平均。
            batch_pred_x = (_batch_pred_x + _batch_pred_x_flip) * 0.5
            # 对原图与翻转图的 Y 轴预测取平均。
            batch_pred_y = (_batch_pred_y + _batch_pred_y_flip) * 0.5
        # 未启用翻转增强时只执行一次普通前向传播。
        else:
            # 直接取得当前批次的 X/Y 轴预测。
            batch_pred_x, batch_pred_y = self.forward(feats)

        # 使用配置中的 SimCC 解码器把一维分布转换为关键点坐标。
        preds = self.decode((batch_pred_x, batch_pred_y))

        # 根据配置决定是否额外生成二维可视化热图。
        if test_cfg.get('output_heatmaps', False):
            # 获取当前进程在分布式任务中的编号。
            rank, _ = get_dist_info()
            # 只让主进程输出一次提示，避免多进程重复刷屏。
            if rank == 0:
                # 提醒用户：可视化归一化可能使热图数值与原始关键点分数略有差异。
                warnings.warn('预测的 SimCC 数值已为可视化进行归一化，'
                              '关键点分数与一维热图数值可能存在差异。')

            # 仅为可视化归一化 X 轴的一维坐标分布。
            batch_pred_x = get_simcc_normalized(batch_pred_x)
            # 仅为可视化归一化 Y 轴的一维坐标分布。
            batch_pred_y = get_simcc_normalized(batch_pred_y)

            # 读取批量大小和关键点数量。
            B, K, _ = batch_pred_x.shape
            # 把 X 分布调整为可与 Y 分布做外积的形状。
            x = batch_pred_x.reshape(B, K, 1, -1)
            # 把 Y 分布调整为可与 X 分布做外积的形状。
            y = batch_pred_y.reshape(B, K, -1, 1)
            # 通过两个一维分布的外积构造二维关键点热图。
            batch_heatmaps = torch.matmul(y, x)
            # 将每个样本的热图从计算图分离并封装成像素结果对象。
            pred_fields = [
                PixelData(heatmaps=hm) for hm in batch_heatmaps.detach()
            ]

            # 逐个样本保存归一化后的 X/Y 一维分布。
            for pred_instances, pred_x, pred_y in zip(preds,
                                                      to_numpy(batch_pred_x),
                                                      to_numpy(batch_pred_y)):

                # 为当前预测实例保存 X 轴一维标签形式。
                pred_instances.keypoint_x_labels = pred_x[None]
                # 为当前预测实例保存 Y 轴一维标签形式。
                pred_instances.keypoint_y_labels = pred_y[None]

            # 同时返回关键点实例与可视化热图。
            return preds, pred_fields
        # 不需要热图时只返回关键点实例。
        else:
            # 返回解码后的坐标和关键点置信度。
            return preds

    # 根据预测分布和标注分布计算训练损失与准确率。
    def loss(
        self,
        feats: Tuple[Tensor],
        batch_data_samples: OptSampleList,
        train_cfg: OptConfigType = {},
    ) -> dict:
        """计算训练损失；实时推理不会调用本函数。"""

        # 前向传播得到每个关键点的 X/Y 轴预测分布。
        pred_x, pred_y = self.forward(feats)

        # 拼接批次内所有样本的 X 轴 SimCC 标签。
        gt_x = torch.cat([
            d.gt_instance_labels.keypoint_x_labels for d in batch_data_samples
        ],
                         dim=0)
        # 拼接批次内所有样本的 Y 轴 SimCC 标签。
        gt_y = torch.cat([
            d.gt_instance_labels.keypoint_y_labels for d in batch_data_samples
        ],
                         dim=0)
        # 拼接关键点有效性权重，使不可见点不参与有效损失统计。
        keypoint_weights = torch.cat(
            [
                d.gt_instance_labels.keypoint_weights
                for d in batch_data_samples
            ],
            dim=0,
        )

        # 把两条坐标轴预测打包为损失函数要求的元组。
        pred_simcc = (pred_x, pred_y)
        # 把两条坐标轴标签打包为损失函数要求的元组。
        gt_simcc = (gt_x, gt_y)

        # KLDiscretLoss 约束预测的 X/Y 分布接近高斯 SimCC 标签。
        losses = dict()
        # 计算当前批次的关键点分布损失。
        loss = self.loss_module(pred_simcc, gt_simcc, keypoint_weights)

        # 以统一键名记录关键点损失，供 BaseModel 汇总并反向传播。
        losses.update(loss_kpt=loss)

        # 训练日志中的关键点准确率，不参与梯度反向传播。
        _, avg_acc, _ = simcc_pck_accuracy(
            output=to_numpy(pred_simcc),
            target=to_numpy(gt_simcc),
            simcc_split_ratio=self.simcc_split_ratio,
            mask=to_numpy(keypoint_weights) > 0,
        )

        # 把 NumPy 标量准确率转换成与模型同设备的张量。
        acc_pose = torch.tensor(avg_acc, device=gt_x.device)
        # 将准确率加入日志字典，但它不参与总损失求和。
        losses.update(acc_pose=acc_pose)

        # 返回训练框架需要的损失与指标字典。
        return losses

    # 提供网络层默认参数初始化方案。
    @property
    # 创建卷积层、批归一化层和线性层的初始化配置。
    def default_init_cfg(self):
        # 使用小方差正态分布初始化卷积和线性层，并固定批归一化缩放系数。
        init_cfg = [
            dict(type='Normal', layer=['Conv2d'], std=0.001),
            dict(type='Constant', layer='BatchNorm2d', val=1),
            dict(type='Normal', layer=['Linear'], std=0.01, bias=0),
        ]
        # 返回给 MMEngine 初始化器执行。
        return init_cfg
