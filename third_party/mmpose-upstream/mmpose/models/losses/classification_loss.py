# 导入偏函数工具，用于预先固定损失函数的归约方式。
from functools import partial

# 导入 PyTorch 张量运算接口。
import torch
# 导入 PyTorch 神经网络模块接口。
import torch.nn as nn
# 导入 PyTorch 无状态损失和归一化函数。
import torch.nn.functional as F

# 导入 MMPose 模型注册表。
from mmpose.registry import MODELS


# 将二元交叉熵损失注册到模型注册表。
@MODELS.register_module()
# 定义支持关键点权重的二元交叉熵损失。
class BCELoss(nn.Module):
    """二元交叉熵损失。

    参数:
        use_target_weight: 是否使用不同标签的目标权重。
        reduction: 损失归约方式，可选择不归约、求均值或求和。
        loss_weight: 最终损失的整体倍率。
        use_sigmoid: 输入是否已经经过 Sigmoid。
    """

    # 初始化损失配置并选择具体交叉熵函数。
    def __init__(self,
                 use_target_weight=False,
                 loss_weight=1.,
                 reduction='mean',
                 use_sigmoid=False):
        # 初始化 PyTorch 模块基类。
        super().__init__()

        # 确保归约方式属于支持的三种模式。
        assert reduction in ('mean', 'sum', 'none'), f'the argument ' \
            f'`reduction` should be either \'mean\', \'sum\' or \'none\', ' \
            f'but got {reduction}'

        # 保存归约方式。
        self.reduction = reduction
        # 保存输入是否已经经过 Sigmoid。
        self.use_sigmoid = use_sigmoid
        # 已经过 Sigmoid 时使用普通二元交叉熵，否则使用数值更稳定的带 logits 版本。
        criterion = F.binary_cross_entropy if use_sigmoid \
            else F.binary_cross_entropy_with_logits
        # 固定为逐元素输出，以便稍后施加目标权重。
        self.criterion = partial(criterion, reduction='none')
        # 保存是否使用目标权重。
        self.use_target_weight = use_target_weight
        # 保存整体损失倍率。
        self.loss_weight = loss_weight

    # 计算当前批次的二元交叉熵损失。
    def forward(self, output, target, target_weight=None):
        """计算形状为 [N, K] 的预测与标签之间的损失。

        参数:
            output: 分类预测。
            target: 分类标签。
            target_weight: 每个标签或每个样本的权重。
        """

        # 根据配置决定是否施加目标权重。
        # 启用目标权重时，使用可见性与有效性权重控制每个关键点的损失。
        if self.use_target_weight:
            # 启用权重时调用者必须提供权重张量。
            assert target_weight is not None
            # 先计算逐元素交叉熵。
            loss = self.criterion(output, target)
            # 一维样本权重需要增加标签维度才能广播。
            if target_weight.dim() == 1:
                # 将 [N] 调整为 [N, 1]。
                target_weight = target_weight[:, None]
            # 把目标权重乘到逐元素损失上。
            loss = (loss * target_weight)
        # 未启用权重时直接计算逐元素损失。
        else:
            # 计算未加权交叉熵。
            loss = self.criterion(output, target)

        # 求和模式把所有元素累加成标量。
        if self.reduction == 'sum':
            # 对损失张量求和。
            loss = loss.sum()
        # 均值模式把所有元素平均成标量。
        elif self.reduction == 'mean':
            # 对损失张量求均值。
            loss = loss.mean()

        # 乘整体倍率并返回。
        return loss * self.loss_weight


# 将离散 JS 散度损失注册到模型注册表。
@MODELS.register_module()
# 定义支持高斯热图和目标权重的 JS 散度损失。
class JSDiscretLoss(nn.Module):
    """用于高斯热图坐标表示的离散 JS 散度损失。

    参数:
        use_target_weight: 是否使用不同关键点的目标权重。
        size_average: 是否按批量大小平均损失。
    """

    # 初始化权重配置和逐元素 KL 散度模块。
    def __init__(
        self,
        use_target_weight=True,
        size_average: bool = True,
    ):
        # 初始化 PyTorch 模块基类。
        super(JSDiscretLoss, self).__init__()
        # 保存是否使用目标权重。
        self.use_target_weight = use_target_weight
        # 保存是否按批量大小平均。
        self.size_average = size_average
        # 创建不做归约的 KL 散度层。
        self.kl_loss = nn.KLDivLoss(reduction='none')

    # 计算概率分布 p 到 q 的逐元素 KL 散度。
    def kl(self, p, q):
        """计算逐元素 Kullback-Leibler 散度。"""

        # 设置极小正数，防止对零取对数。
        eps = 1e-24
        # KLDivLoss 的第一个输入需要是对数概率。
        kl_values = self.kl_loss((q + eps).log(), p)
        # 返回未归约的散度张量。
        return kl_values

    # 计算两个概率分布之间对称的 JS 散度。
    def js(self, pred_hm, gt_hm):
        """计算 Jensen-Shannon 散度。"""

        # 取预测分布与真实分布的平均分布。
        m = 0.5 * (pred_hm + gt_hm)
        # 分别计算两者到平均分布的 KL 散度并取平均。
        js_values = 0.5 * (self.kl(pred_hm, m) + self.kl(gt_hm, m))
        # 返回逐元素 JS 散度。
        return js_values

    # 计算预测热图和真实热图之间的 JS 损失。
    def forward(self, pred_hm, gt_hm, target_weight=None):
        """计算热图预测损失。

        参数:
            pred_hm: 形状为 [N, K, H, W] 的预测热图。
            gt_hm: 形状为 [N, K, H, W] 的目标热图。
            target_weight: 每个关键点或样本的权重。

        返回:
            求和后的标量损失。
        """

        # 根据配置决定是否施加目标权重。
        if self.use_target_weight:
            # 启用权重时必须提供权重张量。
            assert target_weight is not None
            # 热图维度数量必须不少于权重张量。
            assert pred_hm.ndim >= target_weight.ndim

            # 在权重末尾补充空间维度，使其能够与热图广播相乘。
            for i in range(pred_hm.ndim - target_weight.ndim):
                # 每次增加一个末尾单例维度。
                target_weight = target_weight.unsqueeze(-1)

            # 对加权后的预测和目标计算 JS 散度。
            loss = self.js(pred_hm * target_weight, gt_hm * target_weight)
        # 未使用权重时直接计算 JS 散度。
        else:
            # 计算原始预测与目标之间的 JS 散度。
            loss = self.js(pred_hm, gt_hm)

        # 根据配置决定是否按批量大小平均。
        if self.size_average:
            # 用样本数量归一化损失。
            loss /= len(gt_hm)

        # 累加所有维度并返回标量。
        return loss.sum()


# 将 RTMPose 正式使用的 KL 离散损失注册到模型注册表。
@MODELS.register_module()
class KLDiscretLoss(nn.Module):
    """RTMPose 正式使用的 SimCC 离散 KL 散度损失。

    模型不会直接回归 ``x=123.4`` 这样的坐标，而是在 X/Y 两条离散坐标轴上
    分别输出 logits。标签则由 SimCCLabel 编码为一维高斯分布。本损失让预测
    分布逐渐逼近标签分布。

    参数:
        beta: 预测 logits 的温度系数，越大则 softmax 分布越尖锐。
        label_softmax: 是否再对输入标签执行 softmax。
        label_beta: 标签 softmax 的温度系数。
        use_target_weight: 是否使用每个关键点的可见性/有效性权重。
        mask: 需要额外调整权重的关键点索引。
        mask_weight: mask 中关键点的额外倍率。
    """

    # 初始化 SimCC 两轴 KL 损失的温度、权重和掩码配置。
    def __init__(self,
                 beta=1.0,
                 label_softmax=False,
                 label_beta=10.0,
                 use_target_weight=True,
                 mask=None,
                 mask_weight=1.0):
        # 初始化 nn.Module 内部状态；自定义模块都必须调用父类构造函数。
        super(KLDiscretLoss, self).__init__()
        # 保存配置，forward() 会根据这些参数决定具体计算方式。
        # 保存预测分布温度系数。
        self.beta = beta
        # 保存是否对标签重新执行 Softmax。
        self.label_softmax = label_softmax
        # 保存标签分布温度系数。
        self.label_beta = label_beta
        # 保存是否使用关键点有效性权重。
        self.use_target_weight = use_target_weight
        # 保存需要额外加权的关键点索引。
        self.mask = mask
        # 保存指定关键点的额外权重倍率。
        self.mask_weight = mask_weight

        # dim=1 表示沿每个关键点的一维坐标轴计算 log-softmax。
        self.log_softmax = nn.LogSoftmax(dim=1)
        # reduction='none' 保留每个位置的 KL 值，以便随后施加关键点权重。
        self.kl_loss = nn.KLDivLoss(reduction='none')

    # 计算一条离散坐标轴上的逐关键点 KL 损失。
    def criterion(self, dec_outs, labels):
        """计算一条坐标轴上每个关键点的 KL 损失。

        输入已整理为 ``[N*K, 坐标类别数]``，输出形状为 ``[N*K]``。
        """
        # 先缩放 logits，再变成对数概率；KLDivLoss 要求第一个输入是 log 概率。
        log_pt = self.log_softmax(dec_outs * self.beta)
        # 根据配置决定是否把标签 logits 重新归一化为概率。
        if self.label_softmax:
            # 某些配置传入未归一化标签，此时先将其变成概率分布。
            labels = F.softmax(labels * self.label_beta, dim=1)
        # 逐坐标位置算 KL，再对整条坐标轴取平均，得到每个关键点一个损失值。
        loss = torch.mean(self.kl_loss(log_pt, labels), dim=1)
        # 返回每个关键点对应的损失向量。
        return loss

    # 同时计算 X/Y 两条 SimCC 坐标轴的加权损失。
    def forward(self, pred_simcc, gt_simcc, target_weight):
        """同时计算 X 轴和 Y 轴的 SimCC 损失。

        参数:
            pred_simcc: ``(pred_x, pred_y)``，形状分别为 ``[N,K,Wx/Wy]``。
            gt_simcc: ``(gt_x, gt_y)``，由 SimCCLabel 生成的目标分布。
            target_weight: ``[N,K]``，不可见、越界或无标注点通常为 0。

        返回:
            一个标量 Tensor。它仍连接着完整计算图，可以执行 backward()。
        """
        # N 是批量大小，K 是关键点数量，本项目 K=21。
        N, K, _ = pred_simcc[0].shape
        # 从 Python 数值 0 开始累加；第一次相加后会成为带梯度的 Tensor。
        loss = 0

        # 启用目标权重时，使用可见性与有效性权重控制每个关键点的损失。
        if self.use_target_weight:
            # [N,K] 拉平成 [N*K]，与后面的逐关键点损失一一对应。
            weight = target_weight.reshape(-1)
        # 不使用关键点权重时统一乘一。
        else:
            # 使用浮点常数一作为广播权重。
            weight = 1.

        # zip 依次处理 X 轴分布和 Y 轴分布，两条轴共用同一套损失逻辑。
        for pred, target in zip(pred_simcc, gt_simcc):
            # 合并 batch 与关键点维度，使每个关键点成为一个分类样本。
            pred = pred.reshape(-1, pred.size(-1))
            # 以相同方式整理目标分布，保证它与预测分布逐项对应。
            target = target.reshape(-1, target.size(-1))

            # 得到 [N*K] 损失，并用可见性/有效性权重屏蔽无效标签。
            t_loss = self.criterion(pred, target).mul(weight)

            # 存在特殊关键点掩码时，对指定关键点追加权重。
            if self.mask is not None:
                # 恢复 [N,K] 后，只对指定关键点施加额外权重。
                t_loss = t_loss.reshape(N, K)
                # 将特殊关键点对应的损失乘以配置中的掩码权重。
                t_loss[:, self.mask] = t_loss[:, self.mask] * self.mask_weight

            # 将当前轴所有样本、所有关键点的损失加入总损失。
            loss = loss + t_loss.sum()

        # 按关键点数归一化；X/Y 两条轴的损失已经在上面的循环中相加。
        # 按关键点数量归一化并返回可反向传播的标量损失。
        return loss / K


# 将对比学习使用的 InfoNCE 损失注册到模型注册表。
@MODELS.register_module()
# 定义用于判别式表示学习的 InfoNCE 损失。
class InfoNCELoss(nn.Module):
    """通过对比学习训练判别式特征空间的 InfoNCE 损失。

    参数:
        temperature: Softmax 温度，数值越高分布越平缓。
        loss_weight: 最终损失的整体倍率。
    """

    # 初始化温度系数和损失倍率。
    def __init__(self, temperature: float = 1.0, loss_weight=1.0) -> None:
        # 初始化 PyTorch 模块基类。
        super(InfoNCELoss, self).__init__()
        # 温度必须为正数。
        assert temperature > 0, f'the argument `temperature` must be ' \
                                f'positive, but got {temperature}'
        # 保存 Softmax 温度。
        self.temp = temperature
        # 保存整体损失倍率。
        self.loss_weight = loss_weight

    # 根据一个批次的特征计算 InfoNCE 损失。
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """计算 InfoNCE 损失。

        参数:
            features: 不同样本的特征表示。

        返回:
            包含对比损失的标量张量。
        """
        # 读取批次样本数量。
        n = features.size(0)
        # 将每个样本特征归一化到单位长度。
        features_norm = F.normalize(features, dim=1)
        # 计算样本两两余弦相似度并除以温度系数。
        logits = features_norm.mm(features_norm.t()) / self.temp
        # 把每个样本自身索引设为正样本标签。
        targets = torch.arange(n, dtype=torch.long, device=features.device)
        # 计算相似度分类交叉熵并对批次求和。
        loss = F.cross_entropy(logits, targets, reduction='sum')
        # 乘整体倍率并返回。
        return loss * self.loss_weight


# 将变焦损失注册到模型注册表。
@MODELS.register_module()
# 定义支持目标权重的变焦损失。
class VariFocalLoss(nn.Module):
    """变焦损失。

    参数:
        use_target_weight: 是否使用不同标签的目标权重。
        reduction: 损失归约方式。
        loss_weight: 最终损失的整体倍率。
        alpha: 负样本部分的平衡系数。
        gamma: 困难样本调制指数。
    """

    # 初始化损失权重、归约方式和平衡参数。
    def __init__(self,
                 use_target_weight=False,
                 loss_weight=1.,
                 reduction='mean',
                 alpha=0.75,
                 gamma=2.0):
        # 初始化 PyTorch 模块基类。
        super().__init__()

        # 确保归约方式属于支持的三种模式。
        assert reduction in ('mean', 'sum', 'none'), f'the argument ' \
            f'`reduction` should be either \'mean\', \'sum\' or \'none\', ' \
            f'but got {reduction}'

        # 保存归约方式。
        self.reduction = reduction
        # 保存是否使用目标权重。
        self.use_target_weight = use_target_weight
        # 保存整体损失倍率。
        self.loss_weight = loss_weight
        # 保存负样本平衡系数。
        self.alpha = alpha
        # 保存困难样本调制指数。
        self.gamma = gamma

    # 计算未归约的变焦损失。
    def criterion(self, output, target):
        # 将大于极小阈值的目标视为正样本。
        label = (target > 1e-4).to(target)
        # 根据预测置信度、正负类别和目标分数构造逐元素权重。
        weight = self.alpha * output.sigmoid().pow(
            self.gamma) * (1 - label) + target
        # 限制 logits 范围，避免指数运算出现数值溢出。
        output = output.clip(min=-10, max=10)
        # 计算带 logits 的二元交叉熵并乘逐元素变焦权重。
        vfl = (
            F.binary_cross_entropy_with_logits(
                output, target, reduction='none') * weight)
        # 返回未归约损失。
        return vfl

    # 计算加权和归约后的变焦损失。
    def forward(self, output, target, target_weight=None):
        """计算形状为 [N, K] 的分类预测损失。

        参数:
            output: 分类预测 logits。
            target: 分类目标。
            target_weight: 每个标签或样本的权重。
        """

        # 根据配置决定是否施加目标权重。
        if self.use_target_weight:
            # 启用权重时必须提供权重张量。
            assert target_weight is not None
            # 计算逐元素变焦损失。
            loss = self.criterion(output, target)
            # 一维样本权重需要增加标签维度才能广播。
            if target_weight.dim() == 1:
                # 将 [N] 调整为 [N, 1]。
                target_weight = target_weight.unsqueeze(1)
            # 把目标权重乘到逐元素损失上。
            loss = (loss * target_weight)
        # 未启用目标权重时直接计算损失。
        else:
            # 计算未加权变焦损失。
            loss = self.criterion(output, target)

        # 将无穷大损失替换为零，避免污染反向传播。
        loss[torch.isinf(loss)] = 0.0
        # 将非数损失替换为零，避免污染反向传播。
        loss[torch.isnan(loss)] = 0.0

        # 求和模式把所有元素累加成标量。
        if self.reduction == 'sum':
            # 对损失张量求和。
            loss = loss.sum()
        # 均值模式把所有元素平均成标量。
        elif self.reduction == 'mean':
            # 对损失张量求均值。
            loss = loss.mean()

        # 乘整体倍率并返回。
        return loss * self.loss_weight
