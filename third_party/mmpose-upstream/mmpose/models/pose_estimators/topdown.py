"""自顶向下姿态估计器。

“自顶向下”表示先由手部检测器得到边界框，再把每个手框裁剪成固定大小图像，
最后由本模型预测框内 21 个关键点。本文件负责组织模块调用，本身不定义卷积层。
"""
# 导入可对长度不一致序列进行并行遍历的工具。
from itertools import zip_longest
# 导入可选类型标注。
from typing import Optional

# 导入 PyTorch 张量类型标注。
from torch import Tensor

# 导入 MMPose 模型注册表。
from mmpose.registry import MODELS
# 导入配置、实例、像素结果和姿态样本类型标注。
from mmpose.utils.typing import (ConfigType, InstanceList, OptConfigType,
                                 OptMultiConfig, PixelDataList, SampleList)
# 导入姿态估计器统一基类。
from .base import BasePoseEstimator


# 将自顶向下姿态估计器注册到模型注册表。
@MODELS.register_module()
# 定义 RTMPose 所使用的自顶向下总装模型。
class TopdownPoseEstimator(BasePoseEstimator):
    """自顶向下姿态模型的正式总装类。

    这里把配置继续交给 BasePoseEstimator，后者真正构建 backbone、neck 和 head。
    """

    # 把各模块配置交给基类完成实际网络构建。
    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 metainfo: Optional[dict] = None):
        # 复用基类的模块构建、权重加载兼容和三种 forward 模式。
        super().__init__(
            backbone=backbone,
            neck=neck,
            head=head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
            metainfo=metainfo)

    # 执行骨干网络和预测头的训练前向并生成损失字典。
    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:
        """计算一个 mini-batch 的训练损失。

        输入图像形状为 ``[N, C, H, W]``；data_samples 保存 SimCC 标签和权重。
        返回值仍然是带计算图的 Tensor，随后由 OptimWrapper 执行反向传播。
        """
        # 正式网络前向第一段：CSPNeXt-M 提取图像特征。
        feats = self.extract_feat(inputs)

        # 用字典保存所有可优化损失和只用于日志的指标。
        losses = dict()

        # 模型存在关键点预测头时计算姿态损失。
        if self.with_head:
            # RTMCCHead.loss() 同时完成姿态头前向、标签拼接和 KL 损失计算。
            losses.update(
                self.head.loss(feats, data_samples, train_cfg=self.train_cfg))

        # 返回给 BaseModel.train_step() 解析和反向传播。
        return losses

    # 执行关键点推理、SimCC 解码和原图坐标恢复。
    def predict(self, inputs: Tensor, data_samples: SampleList) -> SampleList:
        """执行关键点推理并把坐标转换回原始图像空间。

        参数:
            inputs: 形状为 [N, C, H, W] 的批次图像。
            data_samples: 当前批次的姿态数据样本。

        返回:
            写入关键点坐标、关键点分数和可选热图的姿态数据样本列表。
        """
        # 没有预测头就无法产生关键点。
        assert self.with_head, (
            'The model must have head to perform prediction.')

        # 根据测试配置决定是否启用水平翻转增强。
        if self.test_cfg.get('flip_test', False):
            # 翻转测试会让原图和水平翻转图各运行一次，再融合两次预测。
            _feats = self.extract_feat(inputs)
            # 对水平翻转后的输入执行第二次特征提取。
            _feats_flip = self.extract_feat(inputs.flip(-1))
            # 按原图特征、翻转图特征的顺序组成预测头需要的增强输入。
            feats = [_feats, _feats_flip]
        # 普通推理只处理原始图像。
        else:
            # 普通实时推理只执行一次骨干网络。
            feats = self.extract_feat(inputs)

        # 姿态头输出并解码 SimCC 分布。
        preds = self.head.predict(feats, data_samples, test_cfg=self.test_cfg)

        # 同时输出关键点和热图时，预测头返回二元组。
        if isinstance(preds, tuple):
            # 开启 output_heatmaps 时还会返回用于可视化的 PixelData。
            batch_pred_instances, batch_pred_fields = preds
        # 只输出关键点时，预测头直接返回实例列表。
        else:
            # 保存关键点实例列表。
            batch_pred_instances = preds
            # 明确标记当前批次没有像素级热图。
            batch_pred_fields = None

        # 将裁剪图坐标转换回原图坐标，并写入 PoseDataSample。
        results = self.add_pred_to_datasample(batch_pred_instances,
                                              batch_pred_fields, data_samples)

        # 返回已经恢复到原图坐标系的结果。
        return results

    # 将批量预测写回对应姿态数据样本。
    def add_pred_to_datasample(self, batch_pred_instances: InstanceList,
                               batch_pred_fields: Optional[PixelDataList],
                               batch_data_samples: SampleList) -> SampleList:
        """把预测实例和可选热图写入当前批次的数据样本。

        参数:
            batch_pred_instances: 当前批次的关键点预测实例。
            batch_pred_fields: 当前批次的可选像素级预测。
            batch_data_samples: 当前批次的输入姿态样本。

        返回:
            已写入预测字段的姿态样本列表。
        """
        # 每一个输入样本必须恰好对应一份预测。
        assert len(batch_pred_instances) == len(batch_data_samples)
        # 没有像素级结果时准备空序列。
        if batch_pred_fields is None:
            # zip_longest 需要一个可迭代对象；没有热图时使用空列表。
            batch_pred_fields = []
        # 可按配置只输出部分关键点，默认保留全部 21 点。
        output_keypoint_indices = self.test_cfg.get('output_keypoint_indices',
                                                    None)

        # 将每份关键点预测、可选热图和输入样本逐一对应。
        for pred_instances, pred_fields, data_sample in zip_longest(
                batch_pred_instances, batch_pred_fields, batch_data_samples):

            # 检测阶段的手框信息保存在 gt_instances 中。
            gt_instances = data_sample.gt_instances

            # 读取检测框中心，用于将关键点平移回原图位置。
            input_center = data_sample.metainfo['input_center']
            # 读取检测框缩放尺度，用于恢复关键点在原框中的实际跨度。
            input_scale = data_sample.metainfo['input_scale']
            # 读取网络输入尺寸，用于把离散预测坐标归一化。
            input_size = data_sample.metainfo['input_size']

            # 先按输入尺寸归一化，再乘回原框尺度并平移到原框中心。
            pred_instances.keypoints[..., :2] = \
                pred_instances.keypoints[..., :2] / input_size * input_scale \
                + input_center - 0.5 * input_scale
            # 预测头没有独立可见性输出时使用定位置信度代替。
            if 'keypoints_visible' not in pred_instances:
                # 没有独立可见性分支时，用关键点置信度兼作可见性得分。
                pred_instances.keypoints_visible = \
                    pred_instances.keypoint_scores

            # 配置指定关键点子集时裁剪所有关键点相关字段。
            if output_keypoint_indices is not None:
                # 读取裁剪前的关键点数量。
                num_keypoints = pred_instances.keypoints.shape[1]
                # 遍历预测实例中的全部字段。
                for key, value in pred_instances.all_items():
                    # 只处理名称以 keypoint 开头的字段。
                    if key.startswith('keypoint'):
                        # 按指定索引裁剪字段并写回实例。
                        pred_instances.set_field(
                            value[:, output_keypoint_indices], key)

            # 把上游检测器的手框及其分数附加到最终姿态结果。
            pred_instances.bboxes = gt_instances.bboxes
            # 复制检测框置信度，使下游能够同时判断检测与关键点结果质量。
            pred_instances.bbox_scores = gt_instances.bbox_scores

            # 保存该样本的最终预测实例。
            data_sample.pred_instances = pred_instances

            # 当前样本存在像素级热图时一并保存。
            if pred_fields is not None:
                # 指定关键点子集时尝试同步裁剪热图通道。
                if output_keypoint_indices is not None:
                    # 遍历像素级结果中的全部字段。
                    for key, value in pred_fields.all_items():
                        # 通道数不等于关键点数的字段不能按关键点索引裁剪。
                        if value.shape[0] != num_keypoints:
                            # 跳过不匹配字段。
                            continue
                        # 按指定关键点索引裁剪热图通道。
                        pred_fields.set_field(value[output_keypoint_indices],
                                              key)
                # 将处理后的像素级结果写入当前数据样本。
                data_sample.pred_fields = pred_fields

        # 返回已写入预测的完整批次。
        return batch_data_samples
