"""RTMDet 检测头。

本项目使用的重点类是文件后半部分的 ``RTMDetSepBNHead``。它接收 PAFPN
输出的多个尺度特征，每个尺度都分成分类支路和边界框回归支路：

* 分类支路判断当前位置是不是手；
* 回归支路预测当前位置到框左、上、右、下四条边的距离；
* 可选 objectness 分支判断当前位置是否存在目标。

推理后处理再把距离解码成边界框，并通过阈值和 NMS 保留最终手框。
"""

# 导入容器和可选类型，用于标注多尺度张量及可空参数。
from typing import List, Optional, Tuple, Union

# 导入 PyTorch，用于张量变形、拼接和索引。
import torch
# 导入神经网络模块命名空间，用于创建卷积层和模块列表。
import torch.nn as nn
# 导入卷积模块、可学习尺度、归一化判断工具。
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule, Scale, is_norm
# 导入权重与偏置初始化函数。
from mmengine.model import bias_init_with_prob, constant_init, normal_init
# 导入实例数据容器，用于标签分配器和采样器之间传递框与分数。
from mmengine.structures import InstanceData
# 导入张量类型，标注函数输入和输出。
from torch import Tensor

# 导入模型和任务工具注册器。
from mmdet.registry import MODELS, TASK_UTILS
# 导入距离到边界框的解码函数。
from mmdet.structures.bbox import distance2bbox
# 导入配置、实例列表和分布式均值工具类型。
from mmdet.utils import ConfigType, InstanceList, OptInstanceList, reduce_mean
# 导入稳定的逆 Sigmoid 变换函数。
from ..layers.transformer import inverse_sigmoid
# 导入锚框有效区域判断函数。
from ..task_modules import anchor_inside_flags
# 导入多图像/多尺度转换、批量映射、置信度融合和索引还原工具。
from ..utils import (images_to_levels, multi_apply, sigmoid_geometric_mean,
                     unmap)
# 导入 ATSS 检测头父类，复用先验点生成、采样和后处理接口。
from .atss_head import ATSSHead


# 把基础 RTMDet 检测头登记到 MMDetection 模型注册表。
@MODELS.register_module()
class RTMDetHead(ATSSHead):
    """RTMDet 的基础检测头。

    该类实现不分尺度独立 BN 的基础版本；本项目配置主要使用其子类
    ``RTMDetSepBNHead``，两者预测语义相同。

    参数说明：
        num_classes：不包含背景类的目标类别数量。
        in_channels：每个输入特征尺度的通道数。
        with_objectness：是否增加目标存在性分支。
        act_cfg：卷积塔使用的激活函数配置。
        kwargs：传递给 ATSSHead 的其余检测头配置。
    """

    # 保存 RTMDet 特有配置，再由父类完成通用检测头初始化。
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 with_objectness: bool = True,
                 act_cfg: ConfigType = dict(type='ReLU'),
                 **kwargs) -> None:
        # 保存激活函数配置，创建卷积塔时使用。
        self.act_cfg = act_cfg
        # 保存目标存在性分支开关。
        self.with_objectness = with_objectness
        # 调用父类创建损失函数、先验点生成器和采样器等通用组件。
        super().__init__(num_classes, in_channels, **kwargs)
        # 只有训练配置存在时才需要创建标签分配器。
        if self.train_cfg:
            # 根据配置构建动态正负样本分配器。
            self.assigner = TASK_UTILS.build(self.train_cfg['assigner'])

    # 创建分类塔、回归塔及最终预测层。
    def _init_layers(self):
        """建立分类、框回归和目标存在性三个卷积分支。"""
        # 保存分类特征提取卷积。
        self.cls_convs = nn.ModuleList()
        # 保存边界框回归特征提取卷积。
        self.reg_convs = nn.ModuleList()
        # 按 stacked_convs 配置堆叠分类塔与回归塔。
        for i in range(self.stacked_convs):
            # 第一层接收原输入通道，后续层接收统一特征通道。
            chn = self.in_channels if i == 0 else self.feat_channels
            # 向分类塔加入一层卷积、归一化和激活组合。
            self.cls_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
            # 向回归塔加入一层结构相同但参数独立的组合。
            self.reg_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        # 根据预测卷积核大小计算保持宽高不变所需的填充。
        pred_pad_size = self.pred_kernel_size // 2
        # 创建类别预测卷积，每个先验点输出所有类别的原始分数。
        self.rtm_cls = nn.Conv2d(
            self.feat_channels,
            self.num_base_priors * self.cls_out_channels,
            self.pred_kernel_size,
            padding=pred_pad_size)
        # 创建边界框预测卷积，每个先验点输出左上右下四个距离。
        self.rtm_reg = nn.Conv2d(
            self.feat_channels,
            self.num_base_priors * 4,
            self.pred_kernel_size,
            padding=pred_pad_size)
        # 仅在配置开启时创建目标存在性预测卷积。
        if self.with_objectness:
            # 每个空间位置输出一个目标存在性原始分数。
            self.rtm_obj = nn.Conv2d(
                self.feat_channels,
                1,
                self.pred_kernel_size,
                padding=pred_pad_size)

        # 为每个特征尺度创建一个可学习回归缩放系数。
        self.scales = nn.ModuleList(
            [Scale(1.0) for _ in self.prior_generator.strides])

    # 初始化检测头中卷积、归一化和预测层的参数。
    def init_weights(self) -> None:
        """按 RTMDet 训练习惯初始化检测头参数。"""
        # 遍历检测头内部的全部子模块。
        for m in self.modules():
            # 对卷积权重使用均值为零的小方差正态分布。
            if isinstance(m, nn.Conv2d):
                # 初始化当前卷积层的权重和默认偏置。
                normal_init(m, mean=0, std=0.01)
            # 找出所有归一化层。
            if is_norm(m):
                # 将归一化缩放系数初始化为一。
                constant_init(m, 1)
        # 计算对应百分之一初始前景概率的分类偏置。
        bias_cls = bias_init_with_prob(0.01)
        # 用低前景先验初始化最终分类预测层。
        normal_init(self.rtm_cls, std=0.01, bias=bias_cls)
        # 初始化最终边界框回归预测层。
        normal_init(self.rtm_reg, std=0.01)
        # 仅在目标存在性分支启用时初始化其参数。
        if self.with_objectness:
            # 同样使用低前景先验，减少训练初期的背景误报。
            normal_init(self.rtm_obj, std=0.01, bias=bias_cls)

    # 将每个 PAFPN 尺度的特征转换为分类分数和框边距离。
    def forward(self, feats: Tuple[Tensor, ...]) -> tuple:
        """把多尺度特征转换为分类分数和边界框距离。

        输入是来自 PAFPN 的多尺度四维特征张量元组。
        输出包含各尺度分类分数元组和边界框距离元组。
        """

        # 创建列表保存各尺度分类结果。
        cls_scores = []
        # 创建列表保存各尺度框回归结果。
        bbox_preds = []
        # 同时遍历特征、可学习尺度和对应的图像步长。
        for idx, (x, scale, stride) in enumerate(
                zip(feats, self.scales, self.prior_generator.strides)):
            # 将当前尺度输入作为分类支路的初始特征。
            cls_feat = x
            # 将同一输入作为回归支路的初始特征，后续由另一组卷积独立处理。
            reg_feat = x

            # 分类支路：卷积提炼后输出每个位置的类别 logit。
            for cls_layer in self.cls_convs:
                # 依次执行分类塔中的每一层卷积。
                cls_feat = cls_layer(cls_feat)
            # 将分类特征映射为每个先验点的类别原始分数。
            cls_score = self.rtm_cls(cls_feat)

            # 回归支路：卷积提炼后预测左、上、右、下四个距离。
            for reg_layer in self.reg_convs:
                # 依次执行回归塔中的每一层卷积。
                reg_feat = reg_layer(reg_feat)

            # 开启目标存在性时，把类别与目标置信度融合。
            if self.with_objectness:
                # 将“属于手类别”和“该位置存在目标”合并为最终置信度。
                objectness = self.rtm_obj(reg_feat)
                # 在概率域计算几何平均，再转换回未激活的原始分数。
                cls_score = inverse_sigmoid(
                    sigmoid_geometric_mean(cls_score, objectness))

            # 乘当前特征层步长，把特征图单位恢复成输入图像像素单位。
            reg_dist = scale(self.rtm_reg(reg_feat).exp()).float() * stride[0]

            # 保存当前尺度的分类预测。
            cls_scores.append(cls_score)
            # 保存当前尺度的边界框距离预测。
            bbox_preds.append(reg_dist)
        # 返回保持尺度分组的分类与回归预测。
        return tuple(cls_scores), tuple(bbox_preds)

    # 计算一个特征尺度上的分类和边界框回归损失。
    def loss_by_feat_single(self, cls_score: Tensor, bbox_pred: Tensor,
                            labels: Tensor, label_weights: Tensor,
                            bbox_targets: Tensor, assign_metrics: Tensor,
                            stride: List[int]):
        """计算单尺度分类损失和框回归损失。

        cls_score 是 N×先验点类别数×H×W 的分类预测。
        bbox_pred 和 bbox_targets 是已经解码到图像坐标的预测框与真值框。
        labels、label_weights 和 assign_metrics 分别给出类别、样本权重和
        标签分配质量。返回分类损失、框损失及两个归一化因子。
        """
        # 当前实现要求特征图横纵方向使用相同下采样步长。
        assert stride[0] == stride[1], 'h stride is not equal to w stride!'
        # 把分类张量从 NCHW 排列展平为所有位置乘类别的二维矩阵。
        cls_score = cls_score.permute(0, 2, 3, 1).reshape(
            -1, self.cls_out_channels).contiguous()
        # 把预测框展平为每行一个边界框。
        bbox_pred = bbox_pred.reshape(-1, 4)
        # 把目标框展平为与预测框相同的形状。
        bbox_targets = bbox_targets.reshape(-1, 4)
        # 把类别标签展平成一维向量。
        labels = labels.reshape(-1)
        # 把标签分配质量展平成一维向量。
        assign_metrics = assign_metrics.reshape(-1)
        # 把样本权重展平成一维向量。
        label_weights = label_weights.reshape(-1)
        # 分类损失同时使用离散类别和连续分配质量作为监督目标。
        targets = (labels, assign_metrics)

        # 计算当前尺度的质量感知分类损失。
        loss_cls = self.loss_cls(
            cls_score, targets, label_weights, avg_factor=1.0)

        # 背景类别编号设为 num_classes，真实前景类别位于其之前。
        bg_class_ind = self.num_classes
        # 找出类别编号合法且不是背景的正样本索引。
        pos_inds = ((labels >= 0)
                    & (labels < bg_class_ind)).nonzero().squeeze(1)

        # 只有存在正样本时才计算边界框回归损失。
        if len(pos_inds) > 0:
            # 取出正样本对应的目标框。
            pos_bbox_targets = bbox_targets[pos_inds]
            # 取出正样本对应的预测框。
            pos_bbox_pred = bbox_pred[pos_inds]

            # 当前预测已经完成解码，因此无需再次变换。
            pos_decode_bbox_pred = pos_bbox_pred
            # 当前目标已经处于图像坐标，因此直接作为回归目标。
            pos_decode_bbox_targets = pos_bbox_targets

            # 使用标签分配质量作为每个正样本的框回归权重。
            pos_bbox_weight = assign_metrics[pos_inds]

            # 计算加权的边界框回归损失。
            loss_bbox = self.loss_bbox(
                pos_decode_bbox_pred,
                pos_decode_bbox_targets,
                weight=pos_bbox_weight,
                avg_factor=1.0)
        # 没有正样本时生成数值为零但仍连接计算图的损失。
        else:
            # 对预测求和再乘零，确保反向传播接口保持有效。
            loss_bbox = bbox_pred.sum() * 0
            # 创建同设备同类型的零权重归一化因子。
            pos_bbox_weight = bbox_targets.new_tensor(0.)

        # 返回两个损失及后续跨尺度归一化所需的权重和。
        return loss_cls, loss_bbox, assign_metrics.sum(), pos_bbox_weight.sum()

    # 汇总全部尺度预测，生成训练目标并计算整批损失。
    def loss_by_feat(self,
                     cls_scores: List[Tensor],
                     bbox_preds: List[Tensor],
                     batch_gt_instances: InstanceList,
                     batch_img_metas: List[dict],
                     batch_gt_instances_ignore: OptInstanceList = None):
        """计算整批图像在全部特征尺度上的检测损失。

        cls_scores 和 bbox_preds 是前向传播产生的多尺度分类与框预测。
        batch_gt_instances 保存每张图的真值框和类别，batch_img_metas 保存
        图像尺寸等元信息，可选忽略实例不参与训练。返回分类与框损失字典。
        """
        # 读取当前批次包含的图像数量。
        num_imgs = len(batch_img_metas)
        # 从分类预测中提取每个特征尺度的高和宽。
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        # 预测尺度数量必须与先验点生成器配置一致。
        assert len(featmap_sizes) == self.prior_generator.num_levels

        # 以分类预测所在设备作为后续先验点和目标张量的设备。
        device = cls_scores[0].device
        # 为每张图像生成多尺度先验框及其有效标记。
        anchor_list, valid_flag_list = self.get_anchors(
            featmap_sizes, batch_img_metas, device=device)
        # 把各尺度分类预测展平后沿先验点维拼接。
        flatten_cls_scores = torch.cat([
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.cls_out_channels)
            for cls_score in cls_scores
        ], 1)
        # 创建列表保存各尺度解码后的边界框。
        decoded_bboxes = []
        # 逐尺度把左上右下距离解码成图像坐标框。
        for anchor, bbox_pred in zip(anchor_list[0], bbox_preds):
            # 把当前尺度先验框展平为每行一个先验框。
            anchor = anchor.reshape(-1, 4)
            # 把当前尺度回归预测整理为批次乘先验点乘四坐标。
            bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            # 以先验点为参考，把四个边距转换成左上右下坐标。
            bbox_pred = distance2bbox(anchor, bbox_pred)
            # 保存当前尺度的解码框。
            decoded_bboxes.append(bbox_pred)

        # 沿先验点维拼接全部尺度的解码框。
        flatten_bboxes = torch.cat(decoded_bboxes, 1)

        # 根据预测、先验点和真值完成正负样本分配并生成监督目标。
        cls_reg_targets = self.get_targets(
            flatten_cls_scores,
            flatten_bboxes,
            anchor_list,
            valid_flag_list,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore)
        # 解包多尺度先验框、类别、权重、框目标、质量和采样结果。
        (anchor_list, labels_list, label_weights_list, bbox_targets_list,
         assign_metrics_list, sampling_results_list) = cls_reg_targets

        # 对每个尺度调用单尺度损失函数。
        losses_cls, losses_bbox,\
            cls_avg_factors, bbox_avg_factors = multi_apply(
                self.loss_by_feat_single,
                cls_scores,
                decoded_bboxes,
                labels_list,
                label_weights_list,
                bbox_targets_list,
                assign_metrics_list,
                self.prior_generator.strides)

        # 跨设备求正样本分类质量总和，并限制最小值为一避免除零。
        cls_avg_factor = reduce_mean(sum(cls_avg_factors)).clamp_(min=1).item()
        # 用全局分类归一化因子缩放每个尺度的分类损失。
        losses_cls = list(map(lambda x: x / cls_avg_factor, losses_cls))

        # 跨设备求框回归权重总和，并限制最小值为一。
        bbox_avg_factor = reduce_mean(
            sum(bbox_avg_factors)).clamp_(min=1).item()
        # 用全局框归一化因子缩放每个尺度的回归损失。
        losses_bbox = list(map(lambda x: x / bbox_avg_factor, losses_bbox))
        # 按 MMDetection 约定返回多尺度分类和框损失列表。
        return dict(loss_cls=losses_cls, loss_bbox=losses_bbox)

    # 为批次中每张图像生成多尺度分类和回归监督目标。
    def get_targets(self,
                    cls_scores: Tensor,
                    bbox_preds: Tensor,
                    anchor_list: List[List[Tensor]],
                    valid_flag_list: List[List[Tensor]],
                    batch_gt_instances: InstanceList,
                    batch_img_metas: List[dict],
                    batch_gt_instances_ignore: OptInstanceList = None,
                    unmap_outputs=True):
        """把整批预测与真值转换为按特征尺度组织的训练目标。

        分类预测形状为图像数×先验点数×类别数，框预测形状为
        图像数×先验点数×4。输入先验点最初按图像和尺度双层组织，
        输出包含各尺度先验点、类别、样本权重、框目标和分配质量。
        """
        # 读取当前批次图像数量。
        num_imgs = len(batch_img_metas)
        # 每张图的先验点列表和有效标记列表必须一一对应。
        assert len(anchor_list) == len(valid_flag_list) == num_imgs

        # 记录单张图像每个特征尺度各自包含的先验点数量。
        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]

        # 把每张图像的多尺度先验点和有效标记分别拼成单个张量。
        for i in range(num_imgs):
            # 当前图像的尺度数量必须与有效标记尺度数量一致。
            assert len(anchor_list[i]) == len(valid_flag_list[i])
            # 沿先验点维拼接当前图像全部尺度的先验框。
            anchor_list[i] = torch.cat(anchor_list[i])
            # 沿先验点维拼接当前图像全部尺度的有效标记。
            valid_flag_list[i] = torch.cat(valid_flag_list[i])

        # 未提供忽略实例时，为每张图补一个空占位。
        if batch_gt_instances_ignore is None:
            # 构造与图像数量一致的空忽略实例列表。
            batch_gt_instances_ignore = [None] * num_imgs
        # 对每张图像独立执行标签分配、采样和监督目标生成。
        (all_anchors, all_labels, all_label_weights, all_bbox_targets,
         all_assign_metrics, sampling_results_list) = multi_apply(
             self._get_targets_single,
             cls_scores.detach(),
             bbox_preds.detach(),
             anchor_list,
             valid_flag_list,
             batch_gt_instances,
             batch_img_metas,
             batch_gt_instances_ignore,
             unmap_outputs=unmap_outputs)
        # 任一图像没有有效先验点时，整批目标生成失败。
        if any([labels is None for labels in all_labels]):
            # 返回空值，让上层训练流程识别异常批次。
            return None

        # 把按图像组织的先验点重新拆成按特征尺度组织的列表。
        anchors_list = images_to_levels(all_anchors, num_level_anchors)
        # 把按图像组织的类别标签重新拆成多尺度列表。
        labels_list = images_to_levels(all_labels, num_level_anchors)
        # 把按图像组织的分类权重重新拆成多尺度列表。
        label_weights_list = images_to_levels(all_label_weights,
                                              num_level_anchors)
        # 把按图像组织的框目标重新拆成多尺度列表。
        bbox_targets_list = images_to_levels(all_bbox_targets,
                                             num_level_anchors)
        # 把按图像组织的分配质量重新拆成多尺度列表。
        assign_metrics_list = images_to_levels(all_assign_metrics,
                                               num_level_anchors)

        # 返回训练损失需要的全部多尺度目标和采样诊断结果。
        return (anchors_list, labels_list, label_weights_list,
                bbox_targets_list, assign_metrics_list, sampling_results_list)

    # 为单张图像执行有效区域筛选、标签分配和采样。
    def _get_targets_single(self,
                            cls_scores: Tensor,
                            bbox_preds: Tensor,
                            flat_anchors: Tensor,
                            valid_flags: Tensor,
                            gt_instances: InstanceData,
                            img_meta: dict,
                            gt_instances_ignore: Optional[InstanceData] = None,
                            unmap_outputs=True):
        """生成单张图像全部先验点的分类和框回归目标。

        输入包含展平后的分类预测、解码框、先验框、有效标记、真值实例和
        图像元信息。输出包含先验框、类别、分类权重、框目标、分配质量和
        采样结果；若要求还原，则输出长度恢复为筛选前的全部先验点数量。
        """
        # 同时依据有效标记、图像边界和允许越界距离筛选可用先验框。
        inside_flags = anchor_inside_flags(flat_anchors, valid_flags,
                                           img_meta['img_shape'][:2],
                                           self.train_cfg['allowed_border'])
        # 当前图像没有任何合法先验框时无法生成训练目标。
        if not inside_flags.any():
            # 用七个空值保持与正常返回结构一致。
            return (None, ) * 7
        # 只保留图像有效区域内的先验框。
        anchors = flat_anchors[inside_flags, :]

        # 将有效位置的预测分数、预测框和先验框封装为实例数据。
        pred_instances = InstanceData(
            scores=cls_scores[inside_flags, :],
            bboxes=bbox_preds[inside_flags, :],
            priors=anchors)

        # 由动态分配器根据分类与定位质量匹配预测和真值。
        assign_result = self.assigner.assign(pred_instances, gt_instances,
                                             gt_instances_ignore)

        # 根据分配结果得到正样本、负样本及对应真值索引。
        sampling_result = self.sampler.sample(assign_result, pred_instances,
                                              gt_instances)

        # 读取筛选后有效先验框数量。
        num_valid_anchors = anchors.shape[0]
        # 初始化全部框回归目标为零。
        bbox_targets = torch.zeros_like(anchors)
        # 初始化全部类别为背景类别编号 num_classes。
        labels = anchors.new_full((num_valid_anchors, ),
                                  self.num_classes,
                                  dtype=torch.long)
        # 初始化分类样本权重为零。
        label_weights = anchors.new_zeros(num_valid_anchors, dtype=torch.float)
        # 初始化动态标签分配质量为零。
        assign_metrics = anchors.new_zeros(
            num_valid_anchors, dtype=torch.float)

        # 读取采样器给出的正样本索引。
        pos_inds = sampling_result.pos_inds
        # 读取采样器给出的负样本索引。
        neg_inds = sampling_result.neg_inds
        # 只有存在正样本时才写入框和类别监督。
        if len(pos_inds) > 0:
            # 读取每个正样本匹配到的真值框。
            pos_bbox_targets = sampling_result.pos_gt_bboxes
            # 将真值框写入正样本对应位置。
            bbox_targets[pos_inds, :] = pos_bbox_targets

            # 将匹配到的真值类别写入正样本位置。
            labels[pos_inds] = sampling_result.pos_gt_labels
            # 非正数配置表示全部正样本使用默认权重一。
            if self.train_cfg['pos_weight'] <= 0:
                # 为全部正样本设置单位分类权重。
                label_weights[pos_inds] = 1.0
            # 正数配置表示使用指定的固定正样本权重。
            else:
                # 为全部正样本写入配置中的分类权重。
                label_weights[pos_inds] = self.train_cfg['pos_weight']
        # 只有存在负样本时才写入其分类权重。
        if len(neg_inds) > 0:
            # 负样本参与背景分类训练，因此权重设置为一。
            label_weights[neg_inds] = 1.0

        # 找出本图像正样本实际匹配到的不同真值编号。
        class_assigned_gt_inds = torch.unique(
            sampling_result.pos_assigned_gt_inds)
        # 逐个真值目标写入其所有正样本的动态匹配质量。
        for gt_inds in class_assigned_gt_inds:
            # 找出当前真值目标对应的全部正样本位置。
            gt_class_inds = pos_inds[sampling_result.pos_assigned_gt_inds ==
                                     gt_inds]
            # 使用分配器计算的最大重叠或对齐度作为软质量标签。
            assign_metrics[gt_class_inds] = assign_result.max_overlaps[
                gt_class_inds]

        # 根据开关把筛选后结果映射回原始全部先验点位置。
        if unmap_outputs:
            # 读取筛选前的先验点总数。
            num_total_anchors = flat_anchors.size(0)
            # 将有效先验框放回原索引，其余位置使用默认填充值。
            anchors = unmap(anchors, num_total_anchors, inside_flags)
            # 将类别放回原索引，无效位置填充为背景类别。
            labels = unmap(
                labels, num_total_anchors, inside_flags, fill=self.num_classes)
            # 将分类权重放回原索引，无效位置保持零。
            label_weights = unmap(label_weights, num_total_anchors,
                                  inside_flags)
            # 将框目标放回原索引，无效位置保持零框。
            bbox_targets = unmap(bbox_targets, num_total_anchors, inside_flags)
            # 将分配质量放回原索引，无效位置保持零。
            assign_metrics = unmap(assign_metrics, num_total_anchors,
                                   inside_flags)
        # 返回单张图像的监督目标和采样结果。
        return (anchors, labels, label_weights, bbox_targets, assign_metrics,
                sampling_result)

    # 根据特征图尺寸为批次中的每张图像生成多尺度先验框。
    def get_anchors(self,
                    featmap_sizes: List[tuple],
                    batch_img_metas: List[dict],
                    device: Union[torch.device, str] = 'cuda') \
            -> Tuple[List[List[Tensor]], List[List[Tensor]]]:
        """生成每张图像的多尺度先验框和有效标记。

        输入是各尺度特征图尺寸、批次图像元信息及目标设备。
        输出按图像和尺度双层组织的先验框列表与有效标记列表。
        """
        # 读取批次图像数量。
        num_imgs = len(batch_img_metas)

        # 同一批次特征图尺寸一致，因此只生成一次多尺度网格先验框。
        multi_level_anchors = self.prior_generator.grid_priors(
            featmap_sizes, device=device, with_stride=True)
        # 所有图像复用同一组几何先验框，后续标签内容仍分别计算。
        anchor_list = [multi_level_anchors for _ in range(num_imgs)]

        # 创建列表保存每张图像的多尺度有效标记。
        valid_flag_list = []
        # 图像填充尺寸可能不同，因此有效标记需要逐图计算。
        for img_id, img_meta in enumerate(batch_img_metas):
            # 根据当前图像填充尺寸判断各尺度哪些先验点有效。
            multi_level_flags = self.prior_generator.valid_flags(
                featmap_sizes, img_meta['pad_shape'], device)
            # 保存当前图像的多尺度有效标记。
            valid_flag_list.append(multi_level_flags)
        # 返回按图像组织的先验框和有效标记。
        return anchor_list, valid_flag_list

# 将该检测头注册到 MMDetection 的模型注册表中，便于配置文件按名称创建实例。
@MODELS.register_module()
class RTMDetSepBNHead(RTMDetHead):
    """本项目实际使用的 RTMDet 检测头。

    SepBN 表示不同特征尺度保留各自的批归一化参数和运行统计量，但可以共享
    卷积核权重。这样既适应不同尺度的特征分布，又减少重复卷积参数。

    num_classes 是不含背景类的目标类别数量。
    in_channels 是每个输入特征图的通道数。
    share_conv 决定不同尺度是否共享卷积核。
    use_depthwise 决定是否使用深度可分离卷积。
    norm_cfg 和 act_cfg 分别描述归一化层与激活层。
    pred_kernel_size 是最终预测卷积的卷积核尺寸。
    exp_on_reg 决定是否对回归输出取指数以保证距离为正。
    kwargs 继续传递给父类，用于配置损失函数、先验框和训练测试策略。
    """

    # 初始化分离批归一化版本的 RTMDet 检测头。
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 share_conv: bool = True,
                 use_depthwise: bool = False,
                 norm_cfg: ConfigType = dict(
                     type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU'),
                 pred_kernel_size: int = 1,
                 exp_on_reg=False,
                 **kwargs) -> None:
        # 保存是否在不同特征尺度之间共享卷积核的开关。
        self.share_conv = share_conv
        # 保存是否对边界框回归结果执行指数变换的开关。
        self.exp_on_reg = exp_on_reg
        # 保存是否使用深度可分离卷积的开关。
        self.use_depthwise = use_depthwise
        # 调用父类构造函数，完成通用检测头配置并触发网络层创建。
        super().__init__(
            num_classes,
            in_channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            pred_kernel_size=pred_kernel_size,
            **kwargs)

    # 为各个 PAFPN 特征尺度创建分类塔、回归塔和预测层。
    def _init_layers(self) -> None:
        """为每个特征尺度建立分类、回归和 objectness 分支。"""
        # 根据开关选择普通卷积模块或计算量更小的深度可分离卷积模块。
        conv = DepthwiseSeparableConvModule \
            if self.use_depthwise else ConvModule
        # 创建容器，保存每个尺度各自的分类卷积塔。
        self.cls_convs = nn.ModuleList()
        # 创建容器，保存每个尺度各自的边界框回归卷积塔。
        self.reg_convs = nn.ModuleList()

        # 创建容器，保存每个尺度的最终分类预测卷积。
        self.rtm_cls = nn.ModuleList()
        # 创建容器，保存每个尺度的最终边界框预测卷积。
        self.rtm_reg = nn.ModuleList()
        # 仅在启用目标存在性分支时创建对应的预测层容器。
        if self.with_objectness:
            # 创建容器，保存每个尺度的目标存在性预测卷积。
            self.rtm_obj = nn.ModuleList()
        # 每个 FPN 尺度都拥有独立 BN 和预测层。
        for n in range(len(self.prior_generator.strides)):
            # 创建当前尺度的分类卷积塔容器。
            cls_convs = nn.ModuleList()
            # 创建当前尺度的回归卷积塔容器。
            reg_convs = nn.ModuleList()
            # 分类塔和回归塔各由 stacked_convs 个 3x3 卷积块组成。
            for i in range(self.stacked_convs):
                # 第一层接收原始输入通道，后续层接收统一的中间特征通道。
                chn = self.in_channels if i == 0 else self.feat_channels
                # 向当前尺度的分类塔追加一个卷积、归一化和激活组合模块。
                cls_convs.append(
                    conv(
                        chn,
                        self.feat_channels,
                        3,
                        stride=1,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg))
                # 向当前尺度的回归塔追加一个结构相同但参数独立的组合模块。
                reg_convs.append(
                    conv(
                        chn,
                        self.feat_channels,
                        3,
                        stride=1,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg))
            # 将组装完成的当前尺度分类塔加入总容器。
            self.cls_convs.append(cls_convs)
            # 将组装完成的当前尺度回归塔加入总容器。
            self.reg_convs.append(reg_convs)

            # 分类预测层：每个空间位置输出类别分数。
            self.rtm_cls.append(
                nn.Conv2d(
                    self.feat_channels,
                    self.num_base_priors * self.cls_out_channels,
                    self.pred_kernel_size,
                    padding=self.pred_kernel_size // 2))
            # 框预测层：每个空间位置输出到左、上、右、下四条框边的距离。
            self.rtm_reg.append(
                nn.Conv2d(
                    self.feat_channels,
                    self.num_base_priors * 4,
                    self.pred_kernel_size,
                    padding=self.pred_kernel_size // 2))
            # 仅在启用目标存在性分支时为当前尺度创建一通道预测层。
            if self.with_objectness:
                # 目标存在性预测层：输出该位置是否存在任意目标。
                self.rtm_obj.append(
                    nn.Conv2d(
                        self.feat_channels,
                        1,
                        self.pred_kernel_size,
                        padding=self.pred_kernel_size // 2))

        # 根据配置决定是否让不同尺度共享分类塔和回归塔的卷积核。
        if self.share_conv:
            # 不同尺度共享卷积权重，但各自保留独立 BN 参数和运行统计量。
            for n in range(len(self.prior_generator.strides)):
                # 遍历当前尺度卷积塔中的每一层。
                for i in range(self.stacked_convs):
                    # 将当前尺度分类层的卷积对象替换为第一个尺度的卷积对象。
                    self.cls_convs[n][i].conv = self.cls_convs[0][i].conv
                    # 将当前尺度回归层的卷积对象替换为第一个尺度的卷积对象。
                    self.reg_convs[n][i].conv = self.reg_convs[0][i].conv

    # 初始化检测头中卷积层、归一化层和预测层的参数。
    def init_weights(self) -> None:
        """按照 RTMDet 的训练习惯初始化检测头参数。"""
        # 遍历检测头内部递归注册的所有子模块。
        for m in self.modules():
            # 普通卷积采用均值为零、标准差为 0.01 的正态分布初始化。
            if isinstance(m, nn.Conv2d):
                # 写入当前卷积层的初始权重。
                normal_init(m, mean=0, std=0.01)
            # 归一化层的缩放系数初始化为一，避免初始阶段改变特征幅值。
            if is_norm(m):
                # 将当前归一化层的可学习缩放参数设置为一。
                constant_init(m, 1)
        # 根据 1% 的初始前景概率计算分类偏置，降低训练初期的前景误报。
        bias_cls = bias_init_with_prob(0.01)
        # 同时遍历每个尺度的分类预测层和回归预测层。
        for rtm_cls, rtm_reg in zip(self.rtm_cls, self.rtm_reg):
            # 分类层使用较小随机权重和低前景概率对应的偏置。
            normal_init(rtm_cls, std=0.01, bias=bias_cls)
            # 回归层只使用较小随机权重，不额外设置分类式偏置。
            normal_init(rtm_reg, std=0.01)
        # 目标存在性分支存在时还需单独初始化其预测层。
        if self.with_objectness:
            # 遍历所有尺度的目标存在性预测卷积。
            for rtm_obj in self.rtm_obj:
                # 使用与分类分支相同的低前景概率偏置。
                normal_init(rtm_obj, std=0.01, bias=bias_cls)

    # 将多尺度特征图转换为对应尺度的分类分数和边界框距离。
    def forward(self, feats: Tuple[Tensor, ...]) -> tuple:
        """对每个 PAFPN 尺度分别预测手类别分数与边界框。

        feats 包含 PAFPN 输出的多个四维特征张量。
        返回值中的第一项是各尺度分类分数，第二项是各尺度边界框距离。
        """

        # 创建列表，按尺度收集分类预测结果。
        cls_scores = []
        # 创建列表，按尺度收集边界框回归结果。
        bbox_preds = []
        # 将每个尺度特征与该尺度对应的下采样步长配对处理。
        for idx, (x, stride) in enumerate(
                zip(feats, self.prior_generator.strides)):
            # 将当前尺度输入作为分类塔的初始特征。
            cls_feat = x
            # 将同一输入作为回归塔的初始特征，两个分支随后独立提取信息。
            reg_feat = x

            # 分类塔提取“是不是手”的判别特征。
            for cls_layer in self.cls_convs[idx]:
                # 用当前分类卷积块逐级更新分类特征。
                cls_feat = cls_layer(cls_feat)
            # 将分类特征映射为每个先验位置的类别原始分数。
            cls_score = self.rtm_cls[idx](cls_feat)

            # 回归塔提取手框几何位置特征。
            for reg_layer in self.reg_convs[idx]:
                # 用当前回归卷积块逐级更新几何特征。
                reg_feat = reg_layer(reg_feat)

            # 启用目标存在性分支时，将其置信度融合到类别分数中。
            if self.with_objectness:
                # 几何平均融合类别置信度与目标存在性，抑制背景误检。
                objectness = self.rtm_obj[idx](reg_feat)
                # 先在概率域融合，再变回原始分数域供后续统一处理。
                cls_score = inverse_sigmoid(
                    sigmoid_geometric_mean(cls_score, objectness))
            # 根据配置决定是否通过指数函数约束回归距离为正。
            if self.exp_on_reg:
                # 指数保证回归距离为正；部分配置关闭该选项。
                reg_dist = self.rtm_reg[idx](reg_feat).exp() * stride[0]
            # 未启用指数约束时直接缩放线性回归输出。
            else:
                # 乘以当前特征尺度步长，将特征图单位还原为输入图像像素单位。
                reg_dist = self.rtm_reg[idx](reg_feat) * stride[0]
            # 结果仍按尺度保存，后处理时再展平、解码并执行 NMS。
            cls_scores.append(cls_score)
            # 保存当前尺度的边界框距离预测。
            bbox_preds.append(reg_dist)
        # 将列表转换为不可变元组，以符合 MMDetection 检测头接口约定。
        return tuple(cls_scores), tuple(bbox_preds)
