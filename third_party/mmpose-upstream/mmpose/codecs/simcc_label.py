"""SimCC 坐标编码与解码。

SimCC 不是卷积网络块，而是 RTMPose 的坐标表示方法。它把二维坐标预测拆成
两个一维分类问题：X 轴选一个位置类别，Y 轴再选一个位置类别。训练时把真实
坐标编码成一维高斯标签；推理时分别取 X/Y 分布峰值并组合为二维关键点。
"""
# 导入笛卡尔积工具，用于遍历批次中的每个实例和关键点。
from itertools import product
# 导入类型标注工具。
from typing import Optional, Tuple, Union

# 导入 NumPy，负责标签生成和坐标解码阶段的数组运算。
import numpy as np

# 导入 SimCC 两轴分布峰值提取函数。
from mmpose.codecs.utils import get_simcc_maximum
# 导入 DARK 亚像素坐标精修函数。
from mmpose.codecs.utils.refinement import refine_simcc_dark
# 导入关键点编解码器注册表。
from mmpose.registry import KEYPOINT_CODECS
# 导入关键点编解码器基类。
from .base import BaseKeypointCodec


# 将本类注册到关键点编解码器注册表。
@KEYPOINT_CODECS.register_module()
# 定义 SimCC 标签编码器和坐标解码器。
class SimCCLabel(BaseKeypointCodec):
    r"""使用 SimCC 表示关键点坐标。
    详细方法参见 Li 等人在 2022 年发表的 SimCC 论文，旧名称为 SimDR。

    记号:
        N 为实例数，K 为关键点数，D 为坐标维度，输入图像尺寸为 [w, h]。

    编码结果:
        keypoint_x_labels: X 轴的一维标签，形状通常为 [N, K, Wx]。
        keypoint_y_labels: Y 轴的一维标签，形状通常为 [N, K, Wy]。
        keypoint_weights: 每个关键点的训练权重，形状为 [N, K]。

    参数:
        input_size: 输入图像尺寸 [w, h]。
        smoothing_type: 标签生成方式，可选 ``gaussian`` 或 ``standard``。
        sigma: 高斯 SimCC 标签的标准差。
        simcc_split_ratio: 离散坐标轴长度相对输入尺寸的放大比例。
        label_smooth_weight: 标准标签平滑权重。
        normalize: 是否归一化高斯标签。
        use_dark: 解码时是否使用 DARK 坐标精修。
        decode_visibility: 是否额外解码关键点可见性。
        decode_beta: 可见性解码所用缩放系数。

    """

    # 声明编码结果字段与数据样本标签字段之间的对应关系。
    label_mapping_table = dict(
        keypoint_x_labels='keypoint_x_labels',
        keypoint_y_labels='keypoint_y_labels',
        keypoint_weights='keypoint_weights',
    )

    # 初始化坐标轴长度、标签平滑方式和解码精修参数。
    def __init__(
        self,
        input_size: Tuple[int, int],
        smoothing_type: str = 'gaussian',
        sigma: Union[float, int, Tuple[float]] = 6.0,
        simcc_split_ratio: float = 2.0,
        label_smooth_weight: float = 0.0,
        normalize: bool = True,
        use_dark: bool = False,
        decode_visibility: bool = False,
        decode_beta: float = 150.0,
    ) -> None:
        # 初始化关键点编解码器基类。
        super().__init__()

        # 保存输入图像的宽高。
        self.input_size = input_size
        # 保存标签平滑方式。
        self.smoothing_type = smoothing_type
        # 保存坐标轴离散化放大比例。
        self.simcc_split_ratio = simcc_split_ratio
        # 保存标准标签平滑权重。
        self.label_smooth_weight = label_smooth_weight
        # 保存是否归一化高斯标签。
        self.normalize = normalize
        # 保存是否使用 DARK 亚像素精修。
        self.use_dark = use_dark
        # 保存是否额外解码关键点可见性。
        self.decode_visibility = decode_visibility
        # 保存可见性解码的缩放系数。
        self.decode_beta = decode_beta

        # 标量标准差表示 X/Y 两个方向使用相同数值。
        if isinstance(sigma, (float, int)):
            # 将标量复制成 X/Y 两轴标准差数组。
            self.sigma = np.array([sigma, sigma])
        # 序列输入允许 X/Y 两轴使用不同标准差。
        else:
            # 将输入序列转换成 NumPy 数组。
            self.sigma = np.array(sigma)

        # 仅允许高斯标签和标准离散标签两种生成方式。
        if self.smoothing_type not in {'gaussian', 'standard'}:
            # 配置非法时立即抛出错误。
            raise ValueError(
                f'{self.__class__.__name__} got invalid `smoothing_type` value'
                f'{self.smoothing_type}. Should be one of '
                '{"gaussian", "standard"}')

        # 高斯模式本身已经平滑，不能再使用标准标签平滑权重。
        if self.smoothing_type == 'gaussian' and self.label_smooth_weight > 0:
            # 提示该参数只适用于标准标签模式。
            raise ValueError('Attribute `label_smooth_weight` is only '
                             'used for `standard` mode.')

        # 标签平滑权重必须是零到一之间的概率值。
        if self.label_smooth_weight < 0.0 or self.label_smooth_weight > 1.0:
            # 数值越界时抛出错误。
            raise ValueError('`label_smooth_weight` should be in range [0, 1]')

    # 将二维关键点坐标编码成 X/Y 两条离散坐标轴标签。
    def encode(self,
               keypoints: np.ndarray,
               keypoints_visible: Optional[np.ndarray] = None) -> dict:
        """把输入图像坐标系中的关键点编码成 X/Y 两组一维训练标签。

        参数:
            keypoints: 形状为 [N, K, D] 的关键点坐标。
            keypoints_visible: 形状为 [N, K] 的关键点可见性。

        返回:
            包含 X 轴标签、Y 轴标签和关键点训练权重的字典。
        """
        # 未提供可见性时默认所有关键点都有效。
        if keypoints_visible is None:
            # 创建与实例数和关键点数相同的全一权重矩阵。
            keypoints_visible = np.ones(keypoints.shape[:2], dtype=np.float32)

        # 高斯模式为每个真实坐标生成一维高斯概率分布。
        if self.smoothing_type == 'gaussian':
            # 调用高斯标签生成函数。
            x_labels, y_labels, keypoint_weights = self._generate_gaussian(
                keypoints, keypoints_visible)
        # 标准模式生成独热或平滑后的离散标签。
        elif self.smoothing_type == 'standard':
            # 调用标准标签生成函数。
            x_labels, y_labels, keypoint_weights = self._generate_standard(
                keypoints, keypoints_visible)
        # 防御性处理运行期间被错误修改的配置。
        else:
            # 对未知标签生成方式抛出异常。
            raise ValueError(
                f'{self.__class__.__name__} got invalid `smoothing_type` value'
                f'{self.smoothing_type}. Should be one of '
                '{"gaussian", "standard"}')

        # 按 MMPose 数据管线约定的字段名组装编码结果。
        encoded = dict(
            keypoint_x_labels=x_labels,
            keypoint_y_labels=y_labels,
            keypoint_weights=keypoint_weights)

        # 返回给数据变换流程写入训练样本。
        return encoded

    # 将 X/Y 两条离散坐标轴分布解码成二维关键点坐标。
    def decode(self, simcc_x: np.ndarray,
               simcc_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """把 X/Y 一维分类分布解码回输入图像坐标。

        参数:
            simcc_x: X 轴的 SimCC 预测分布。
            simcc_y: Y 轴的 SimCC 预测分布。

        返回:
            形状为 [N, K, 2] 的关键点坐标和形状为 [N, K] 的置信度。
        """

        # 分别寻找 X/Y 分布峰值，并组合成二维关键点。
        keypoints, scores = get_simcc_maximum(simcc_x, simcc_y)

        # 单实例结果补回实例维度，统一输出为 [N, K, 2]。
        if keypoints.ndim == 2:
            # 增加实例维度。
            keypoints = keypoints[None, :]
            # 为对应置信度增加实例维度。
            scores = scores[None, :]

        # 根据配置决定是否进行 DARK 亚像素坐标修正。
        if self.use_dark:
            # 根据 X 轴标准差计算合法的奇数平滑核尺寸。
            x_blur = int((self.sigma[0] * 20 - 7) // 3)
            # 根据 Y 轴标准差计算合法的奇数平滑核尺寸。
            y_blur = int((self.sigma[1] * 20 - 7) // 3)
            # X 轴核尺寸为偶数时减一改成奇数。
            x_blur -= int((x_blur % 2) == 0)
            # Y 轴核尺寸为偶数时减一改成奇数。
            y_blur -= int((y_blur % 2) == 0)
            # 使用 X 轴分布局部形状修正 X 坐标。
            keypoints[:, :, 0] = refine_simcc_dark(keypoints[:, :, 0], simcc_x,
                                                   x_blur)
            # 使用 Y 轴分布局部形状修正 Y 坐标。
            keypoints[:, :, 1] = refine_simcc_dark(keypoints[:, :, 1], simcc_y,
                                                   y_blur)

        # 从放大后的 SimCC 网格坐标还原到 256x256 输入图坐标。
        keypoints /= self.simcc_split_ratio

        # 根据配置决定是否额外输出关键点可见性。
        if self.decode_visibility:
            # 对缩放后的分布做 Softmax 并提取可见性分数。
            _, visibility = get_simcc_maximum(
                simcc_x * self.decode_beta * self.sigma[0],
                simcc_y * self.decode_beta * self.sigma[1],
                apply_softmax=True)
            # 返回坐标、定位置信度和可见性分数。
            return keypoints, (scores, visibility)
        # 不解码可见性时只返回坐标和定位置信度。
        else:
            # 返回标准解码结果。
            return keypoints, scores

    # 将输入图像坐标映射到放大后的 SimCC 离散网格。
    def _map_coordinates(
        self,
        keypoints: np.ndarray,
        keypoints_visible: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """把原图坐标映射到放大后的 SimCC 离散坐标轴。"""

        # 复制输入，避免原地修改数据集中的真实坐标。
        keypoints_split = keypoints.copy()
        # 乘离散化倍率并四舍五入到最近网格位置。
        keypoints_split = np.around(keypoints_split * self.simcc_split_ratio)
        # 转换为整数索引，便于写入离散标签数组。
        keypoints_split = keypoints_split.astype(np.int64)
        # 复制可见性作为后续可修改的训练权重。
        keypoint_weights = keypoints_visible.copy()

        # 返回离散坐标和关键点训练权重。
        return keypoints_split, keypoint_weights

    # 生成独热或标签平滑形式的标准 SimCC 标签。
    def _generate_standard(
        self,
        keypoints: np.ndarray,
        keypoints_visible: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """使用标准标签平滑生成 SimCC 标签。

        当标签平滑权重为零时，结果就是独热向量。
        """

        # 读取实例数和关键点数。
        N, K, _ = keypoints.shape
        # 读取输入图像宽高。
        w, h = self.input_size
        # 计算 X 轴离散类别数。
        W = np.around(w * self.simcc_split_ratio).astype(int)
        # 计算 Y 轴离散类别数。
        H = np.around(h * self.simcc_split_ratio).astype(int)

        # 将真实坐标映射到离散网格并复制关键点权重。
        keypoints_split, keypoint_weights = self._map_coordinates(
            keypoints, keypoints_visible)

        # 创建初始全零的 X 轴标签数组。
        target_x = np.zeros((N, K, W), dtype=np.float32)
        # 创建初始全零的 Y 轴标签数组。
        target_y = np.zeros((N, K, H), dtype=np.float32)

        # 逐个遍历所有实例和关键点。
        for n, k in product(range(N), range(K)):
            # 不可见或未标注关键点不产生训练标签。
            if keypoints_visible[n, k] < 0.5:
                # 跳过当前无效关键点。
                continue

            # 读取该关键点在离散坐标轴上的中心。
            mu_x, mu_y = keypoints_split[n, k].astype(np.int64)

            # 超出图像范围的点不参与损失。
            if mu_x >= W or mu_y >= H or mu_x < 0 or mu_y < 0:
                # 将越界点的训练权重清零。
                keypoint_weights[n, k] = 0
                # 跳过当前越界关键点。
                continue

            # 启用标签平滑时先为所有非目标位置分配小概率。
            if self.label_smooth_weight > 0:
                # 填充 X 轴非目标类别的平滑概率。
                target_x[n, k] = self.label_smooth_weight / (W - 1)
                # 填充 Y 轴非目标类别的平滑概率。
                target_y[n, k] = self.label_smooth_weight / (H - 1)

            # 将 X 轴真实位置设置为主要概率。
            target_x[n, k, mu_x] = 1.0 - self.label_smooth_weight
            # 将 Y 轴真实位置设置为主要概率。
            target_y[n, k, mu_y] = 1.0 - self.label_smooth_weight

        # 返回两轴标签和最终有效权重。
        return target_x, target_y, keypoint_weights

    # 生成一维高斯形式的 SimCC 训练标签。
    def _generate_gaussian(
        self,
        keypoints: np.ndarray,
        keypoints_visible: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """使用一维高斯分布生成 X/Y 两组 SimCC 标签。"""

        # 读取实例数和关键点数。
        N, K, _ = keypoints.shape
        # 读取输入图像宽高。
        w, h = self.input_size
        # 计算 X 轴离散类别数。
        W = np.around(w * self.simcc_split_ratio).astype(int)
        # 计算 Y 轴离散类别数。
        H = np.around(h * self.simcc_split_ratio).astype(int)

        # 将真实坐标映射到离散网格并复制关键点权重。
        keypoints_split, keypoint_weights = self._map_coordinates(
            keypoints, keypoints_visible)

        # 创建初始全零的 X 轴高斯标签数组。
        target_x = np.zeros((N, K, W), dtype=np.float32)
        # 创建初始全零的 Y 轴高斯标签数组。
        target_y = np.zeros((N, K, H), dtype=np.float32)

        # 三倍标准差之外的高斯响应近似为零。
        radius = self.sigma * 3

        # 构造 X 轴的一维离散坐标序列。
        x = np.arange(0, W, 1, dtype=np.float32)
        # 构造 Y 轴的一维离散坐标序列。
        y = np.arange(0, H, 1, dtype=np.float32)

        # 逐个遍历所有实例和关键点。
        for n, k in product(range(N), range(K)):
            # 不可见或未标注关键点不产生训练标签。
            if keypoints_visible[n, k] < 0.5:
                # 跳过当前无效关键点。
                continue

            # 读取当前关键点的离散 X/Y 中心位置。
            mu = keypoints_split[n, k]

            # 计算高斯窗口的左边界和上边界。
            left, top = mu - radius
            # 计算高斯窗口的右边界和下边界，并包含最后一个离散位置。
            right, bottom = mu + radius + 1

            # 高斯窗口完全落在图像外时不计算该点损失。
            if left >= W or top >= H or right < 0 or bottom < 0:
                # 将越界关键点的训练权重清零。
                keypoint_weights[n, k] = 0
                # 跳过当前越界关键点。
                continue

            # 拆出高斯中心的 X/Y 坐标。
            mu_x, mu_y = mu

            # 根据一维高斯公式生成 X 轴目标分布。
            target_x[n, k] = np.exp(-((x - mu_x)**2) / (2 * self.sigma[0]**2))
            # 根据一维高斯公式生成 Y 轴目标分布。
            target_y[n, k] = np.exp(-((y - mu_y)**2) / (2 * self.sigma[1]**2))

        # 根据配置决定是否把高斯函数除以理论积分值。
        if self.normalize:
            # 计算两轴高斯分布的归一化系数。
            norm_value = self.sigma * np.sqrt(np.pi * 2)
            # 归一化 X 轴标签。
            target_x /= norm_value[0]
            # 归一化 Y 轴标签。
            target_y /= norm_value[1]

        # 返回两轴高斯标签和最终有效权重。
        return target_x, target_y, keypoint_weights
