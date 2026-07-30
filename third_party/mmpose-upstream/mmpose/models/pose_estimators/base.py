"""姿态估计器的统一基类。

这个文件不定义 CSPNeXt 或 RTMCC 的具体网络层，而是规定整套姿态模型怎样被调用：

* ``mode='tensor'``：只执行网络前向传播，返回原始张量；
* ``mode='predict'``：执行前向传播并把输出解码成关键点；
* ``mode='loss'``：执行训练前向传播并返回损失字典。

需要特别注意：本文件负责把训练请求送到 ``loss()``，但真正的
``loss.backward()`` 和 ``optimizer.step()`` 由 MMEngine 的 OptimWrapper 执行。
"""
# 导入抽象类元类和抽象方法装饰器。
from abc import ABCMeta, abstractmethod
# 导入元组与联合类型标注。
from typing import Tuple, Union

# 导入 PyTorch。
import torch
# 导入当前分布式任务的进程总数查询函数。
from mmengine.dist import get_world_size
# 导入 MMEngine 日志输出函数。
from mmengine.logging import print_log
# 导入统一训练、验证和测试入口基类。
from mmengine.model import BaseModel
# 导入 PyTorch 张量类型标注。
from torch import Tensor

# 导入姿态数据集元信息解析函数。
from mmpose.datasets.datasets.utils import parse_pose_metainfo
# 导入旧版 neck 和 head 配置兼容函数。
from mmpose.models.utils import check_and_update_config
# 导入 MMPose 模型注册表。
from mmpose.registry import MODELS
# 导入姿态模型常用的配置、输出和样本类型标注。
from mmpose.utils.typing import (ConfigType, ForwardResults, OptConfigType,
                                 Optional, OptMultiConfig, OptSampleList,
                                 SampleList)


# 定义所有姿态估计模型共同继承的抽象基类。
class BasePoseEstimator(BaseModel, metaclass=ABCMeta):
    """所有姿态估计器共同继承的基类。

    参数:
        backbone: 骨干网络配置，本项目中会据此构建 CSPNeXt-M。
        neck: 可选的特征融合网络配置；当前 RTMPose-M Hand5 没有使用 neck。
        head: 关键点预测头配置，本项目中构建 RTMCCHead。
        train_cfg: 训练阶段额外配置。
        test_cfg: 推理阶段额外配置。
        data_preprocessor: 图像归一化、补边和批处理配置。
        use_syncbn: 多卡训练时是否把普通 BatchNorm 转成同步 BatchNorm。
        init_cfg: 权重初始化配置。
        metainfo: 数据集关键点定义、左右翻转索引等元信息。
    """
    # 标记当前权重字段格式版本，用于加载旧检查点时判断是否需要迁移。
    _version = 2

    # 根据配置构建骨干网络、可选 neck、预测头和数据预处理器。
    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 use_syncbn: bool = False,
                 init_cfg: OptMultiConfig = None,
                 metainfo: Optional[dict] = None):
        # BaseModel 保存数据预处理器并负责通用 train_step/test_step 逻辑。
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        # 数据集元信息可覆盖样本自带的默认定义。
        self.metainfo = self._load_metainfo(metainfo)
        # 没有显式配置时使用空字典，避免后续不断判断 None。
        self.train_cfg = train_cfg if train_cfg else {}
        # 保存测试配置；空配置统一转换为空字典。
        self.test_cfg = test_cfg if test_cfg else {}

        # 注册器根据配置中的 type 字段构建正式骨干网络。
        self.backbone = MODELS.build(backbone)

        # 自动识别旧版 neck 和 head 接口配置，并转换成当前格式。
        neck, head = check_and_update_config(neck, head)

        # 配置提供了 neck 时才构建特征融合模块。
        if neck is not None:
            # 只有配置了 neck 才创建多尺度特征融合模块。
            self.neck = MODELS.build(neck)

        # 配置提供了预测头时才构建关键点输出模块。
        if head is not None:
            # 构建 RTMCCHead，并把推理配置复制给预测头。
            self.head = MODELS.build(head)
            # 使用独立副本避免预测头修改估计器自身保存的测试配置。
            self.head.test_cfg = self.test_cfg.copy()

        # 加载旧权重前自动修正历史版本的参数名称。
        self._register_load_state_dict_pre_hook(self._load_state_dict_pre_hook)

        # 多卡训练且显式启用同步批归一化时转换整个模型。
        if use_syncbn and get_world_size() > 1:
            # 把普通批归一化层递归转换成同步批归一化层。
            torch.nn.SyncBatchNorm.convert_sync_batchnorm(self)
            # 在当前日志中记录已经启用同步批归一化。
            print_log('正在使用同步批归一化。', 'current')

    # 将支持结构重参数化的子模块切换为部署形式。
    def switch_to_deploy(self):
        """让支持部署融合的子模块切换到部署模式。"""
        # named_modules() 会递归枚举模型自身和所有子模块。
        for name, layer in self.named_modules():
            # 跳过最外层模型，避免递归调用自己。
            if layer == self:
                # 继续检查下一个子模块。
                continue
            # 某些卷积块可把训练期分支融合为单个部署分支。
            if callable(getattr(layer, 'switch_to_deploy', None)):
                # 记录被转换的子模块名称。
                print_log(f'子模块 {name} 已切换到部署模式。', 'current')
                # 调用子模块自身的部署转换实现。
                layer.switch_to_deploy(self.test_cfg)

    # 暴露当前模型是否包含 neck 的只读属性。
    @property
    # 检查 neck 属性是否存在且不为空。
    def with_neck(self) -> bool:
        """返回当前模型是否真正包含 neck。"""
        # 返回检查结果。
        return hasattr(self, 'neck') and self.neck is not None

    # 暴露当前模型是否包含预测头的只读属性。
    @property
    # 检查 head 属性是否存在且不为空。
    def with_head(self) -> bool:
        """返回当前模型是否真正包含关键点预测头。"""
        # 返回检查结果。
        return hasattr(self, 'head') and self.head is not None

    # 定义不依赖实例状态的元信息加载函数。
    @staticmethod
    # 读取并规范化数据集关键点元信息。
    def _load_metainfo(metainfo: dict = None) -> dict:
        """读取并规范化数据集元信息。

        元信息不参与神经网络数值计算，但决定关键点名称、连接关系和翻转索引。
        """

        # 未提供元信息时直接返回空值。
        if metainfo is None:
            # 保持默认行为，不覆盖样本自带元信息。
            return None

        # 元信息必须以字典形式传入。
        if not isinstance(metainfo, dict):
            # 类型不正确时抛出明确异常。
            raise TypeError(
                f'metainfo should be a dict, but got {type(metainfo)}')

        # 把配置文件路径或原始字典解析成统一字段格式。
        metainfo = parse_pose_metainfo(metainfo)
        # 返回规范化后的元信息字典。
        return metainfo

    # 根据 mode 参数分派训练损失、推理预测或原始张量前向。
    def forward(self,
                inputs: torch.Tensor,
                data_samples: OptSampleList,
                mode: str = 'tensor') -> ForwardResults:
        """训练、推理和普通前向传播共用的总入口。

        参数:
            inputs: 通常为 ``[N, C, H, W]`` 的批次图像张量。
            data_samples: 每张图对应的标注、边界框和元信息。
            mode: ``loss``、``predict`` 或 ``tensor``。

        注意：``mode='loss'`` 只计算并返回损失，不在这里反向传播。
        """
        # 某些数据管线给出 Tensor 列表，骨干网络需要单个批次张量。
        if isinstance(inputs, list):
            # 沿批次维度堆叠图像。
            inputs = torch.stack(inputs)
        # 损失模式用于训练阶段。
        if mode == 'loss':
            # 训练路径：返回可求导的损失张量字典。
            return self.loss(inputs, data_samples)
        # 预测模式用于验证、测试和实时推理。
        elif mode == 'predict':
            # 推理路径：必要时用模型配置中的元信息覆盖样本元信息。
            if self.metainfo is not None:
                # 遍历当前批次的每个姿态样本。
                for data_sample in data_samples:
                    # 写入统一关键点定义和翻转索引。
                    data_sample.set_metainfo(self.metainfo)
            # 调用子类实现的推理流程。
            return self.predict(inputs, data_samples)
        # 张量模式用于查看未经解码的网络输出。
        elif mode == 'tensor':
            # 调试路径：只返回未经解码和后处理的网络输出。
            return self._forward(inputs)
        # 其他模式不属于模型支持的调用协议。
        else:
            # 抛出包含非法模式名称的异常。
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode.')

    # 要求具体姿态估计器实现训练损失计算。
    @abstractmethod
    # 声明图像和姿态样本到损失字典的接口。
    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:
        """子类必须实现：根据图像和训练标签计算损失。"""

    # 要求具体姿态估计器实现推理解码。
    @abstractmethod
    # 声明图像和姿态样本到预测样本的接口。
    def predict(self, inputs: Tensor, data_samples: SampleList) -> SampleList:
        """子类必须实现：执行推理、解码并返回关键点结果。"""

    # 执行不含损失计算和坐标解码的网络前向。
    def _forward(self,
                 inputs: Tensor,
                 data_samples: OptSampleList = None
                 ) -> Union[Tensor, Tuple[Tensor]]:
        """执行 ``backbone -> 可选 neck -> head``，不计算损失或解码。"""
        # CSPNeXt 提取多层视觉特征。
        x = self.extract_feat(inputs)
        # 模型包含预测头时继续生成关键点分布。
        if self.with_head:
            # RTMCCHead 输出 X/Y 两组原始 SimCC logits。
            x = self.head.forward(x)

        # 返回原始网络输出张量。
        return x

    # 使用骨干网络和可选 neck 提取图像特征。
    def extract_feat(self, inputs: Tensor) -> Tuple[Tensor]:
        """用骨干网络和可选 neck 提取图像特征。"""
        # nn.Module.__call__ 最终进入 CSPNeXt.forward()。
        x = self.backbone(inputs)
        # 模型包含 neck 时继续融合多尺度特征。
        if self.with_neck:
            # 有 neck 时进一步做多尺度特征融合。
            x = self.neck(x)

        # 返回供姿态预测头使用的特征元组。
        return x

    # 在加载检查点前修正旧版本字段名称。
    def _load_state_dict_pre_hook(self, state_dict, prefix, local_meta, *args,
                                  **kwargs):
        """加载权重前执行兼容处理。

        该函数删除由配置重新初始化的预处理均值和方差，并把旧版
        ``keypoint_head`` 权重字段改名为当前使用的 ``head``。
        """

        # 复制键列表，因为后面会原地删除或改名 state_dict 中的键。
        keys = list(state_dict.keys())

        # 均值和方差由配置重新初始化，不从旧权重文件中恢复。
        # 遍历检查点中的全部字段名。
        for k in keys:
            # 检测无需从检查点恢复的预处理统计量。
            if k in ('data_preprocessor.mean', 'data_preprocessor.std'):
                # 删除对应字段，避免加载时出现意外键警告。
                del state_dict[k]

        # 读取检查点保存的字段格式版本。
        version = local_meta.get('version', None)
        # 当前或更新版本不需要执行旧字段迁移。
        if version and version >= self._version:
            # 提前结束兼容处理。
            return

        # 兼容旧版把姿态头命名为 keypoint_head 的权重文件。
        for k in keys:
            # 查找包含旧姿态头名称的字段。
            if 'keypoint_head' in k:
                # 取出旧字段对应的参数张量。
                v = state_dict.pop(k)
                # 将旧字段名替换为当前 head 字段名。
                k = k.replace('keypoint_head', 'head')
                # 以新字段名重新写入参数张量。
                state_dict[k] = v
