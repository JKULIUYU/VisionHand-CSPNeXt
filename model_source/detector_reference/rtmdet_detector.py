"""RTMDet 单阶段检测器的总装类。

本文件只负责组装模型，不直接实现卷积计算。实际前向流程由父类依次调用
骨干网络、特征金字塔和检测头，在本项目中分别是 CSPNeXt、
CSPNeXtPAFPN 和 RTMDetSepBNHead。
"""

# 导入 PyTorch，用于访问同步批归一化层。
import torch
# 导入分布式训练的进程数量查询函数。
from mmengine.dist import get_world_size
# 导入 MMEngine 的统一日志输出函数。
from mmengine.logging import print_log

# 导入模型注册器，使配置文件能够通过名称创建本类。
from mmdet.registry import MODELS
# 导入配置类型别名，约束构造函数参数的类型。
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
# 导入单阶段检测器父类，复用训练、推理和特征提取流程。
from .single_stage import SingleStageDetector


# 把 RTMDet 类登记到 MMDetection 的模型注册表中。
@MODELS.register_module()
class RTMDet(SingleStageDetector):
    """RTMDet 总装类：连接主干、特征金字塔和检测头。

    参数说明：
        backbone：骨干网络配置。
        neck：多尺度特征融合网络配置。
        bbox_head：检测头配置。
        train_cfg：标签分配等训练策略配置。
        test_cfg：阈值和非极大值抑制等推理策略配置。
        data_preprocessor：输入归一化和批处理配置。
        init_cfg：模型参数初始化配置。
        use_syncbn：多卡训练时是否启用同步批归一化。
    """

    # 初始化 RTMDet 的三个核心子网络及其训练、推理配置。
    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 use_syncbn: bool = True) -> None:
        # 交给父类根据配置创建骨干网络、特征金字塔和检测头。
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        # 仅在多进程分布式训练时才需要跨设备同步批归一化统计量。
        if use_syncbn and get_world_size() > 1:
            # 递归地把模型中的普通批归一化层替换为同步批归一化层。
            torch.nn.SyncBatchNorm.convert_sync_batchnorm(self)
            # 在日志中明确记录模型已经完成同步批归一化转换。
            print_log('Using SyncBatchNorm()', 'current')
