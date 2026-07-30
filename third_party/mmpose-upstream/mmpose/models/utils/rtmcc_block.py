"""RTMCCHead 使用的门控注意力单元。

这里是 RTMPose 中负责“关键点之间相互关联”的核心 PyTorch 模块。输入形状为
[批量 B, 关键点 K, 特征维度 C]。与标准多头注意力不同，RTMCCBlock 使用
GAU（Gated Attention Unit）：先生成门控分支 u、内容分支 v 与查询/键 q/k，
再计算 KxK 的关键点关系矩阵，最后用门控乘法融合注意力结果。
"""
# 导入数学模块，用于计算注意力维度的平方根缩放因子。
import math

# 导入 PyTorch 张量运算接口。
import torch
# 导入 PyTorch 神经网络层接口。
import torch.nn as nn
# 导入无状态激活、填充等函数接口。
import torch.nn.functional as F
# 导入随机深度层，用于训练阶段的正则化。
from mmcv.cnn.bricks import DropPath
# 导入版本号比较函数。
from mmengine.utils import digit_version
# 导入当前 PyTorch 版本字符串。
from mmengine.utils.dl_utils import TORCH_VERSION

# 导入尺度归一化层，使每个关键点特征具有稳定数值尺度。
from .transformer import ScaleNorm


# 定义旋转位置编码函数，为 token 注入相对位置信息。
def rope(x, dim):
    """对输入施加旋转位置编码 RoPE。

    参数:
        x: 待编码的输入张量。
        dim: 需要施加旋转位置编码的空间维度。

    返回:
        注入旋转位置信息后的张量。
    """
    # 读取输入张量各个维度的长度。
    shape = x.shape
    # 允许调用者用单个整数表示一个空间维度。
    if isinstance(dim, int):
        # 将单个维度转换成列表，统一后续处理逻辑。
        dim = [dim]

    # 提取所有待编码空间维度的长度。
    spatial_shape = [shape[i] for i in dim]
    # 初始化所有空间位置的总数量。
    total_len = 1
    # 遍历每个空间维度长度。
    for i in spatial_shape:
        # 连乘得到展平后的总位置数。
        total_len *= i

    # 创建从零开始的位置编号，并恢复成原空间形状。
    position = torch.reshape(
        torch.arange(total_len, dtype=torch.int, device=x.device),
        spatial_shape)

    # 为未参与编码的后续维度补充单例轴，便于广播计算。
    for i in range(dim[-1] + 1, len(shape) - 1, 1):
        # 在末尾插入一个长度为一的维度。
        position = torch.unsqueeze(position, dim=-1)

    # 将最后一个特征维度平均分成正弦和余弦两半。
    half_size = shape[-1] // 2
    # 创建不同特征通道对应的频率指数。
    freq_seq = -torch.arange(
        half_size, dtype=torch.int, device=x.device) / float(half_size)
    # 根据固定底数一万生成逆频率序列。
    inv_freq = 10000**-freq_seq

    # 将位置编号与逆频率相乘，得到每个位置的旋转角度。
    sinusoid = position[..., None] * inv_freq[None, None, :]

    # 计算每个旋转角度的正弦值。
    sin = torch.sin(sinusoid)
    # 计算每个旋转角度的余弦值。
    cos = torch.cos(sinusoid)
    # 将输入特征沿最后一维平均拆成两部分。
    x1, x2 = torch.chunk(x, 2, dim=-1)

    # 按二维旋转公式组合两部分特征并返回。
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


# 定义一个可学习的逐通道缩放层。
class Scale(nn.Module):
    """对残差分支逐通道缩放。

    参数:
        dim: 缩放向量的长度。
        init_value: 缩放向量的初始值。
        trainable: 缩放向量是否参与梯度更新。
    """

    # 创建逐通道缩放参数。
    def __init__(self, dim, init_value=1., trainable=True):
        # 初始化 PyTorch 模块基类。
        super().__init__()
        # 用指定初值创建可学习或固定的缩放向量。
        self.scale = nn.Parameter(
            init_value * torch.ones(dim), requires_grad=trainable)

    # 对输入张量执行逐元素缩放。
    def forward(self, x):
        """将输入逐元素乘以可学习缩放参数。"""

        # 利用广播机制把缩放向量乘到输入最后一个维度。
        return x * self.scale


# 定义 RTMCC 使用的门控注意力单元。
class RTMCCBlock(nn.Module):
    """RTMCC 中的门控注意力单元 GAU。

    对本项目而言，token 数量就是 21 个手部关键点。该模块的作用不是检测手，
    也不是直接输出坐标，而是让每个关键点利用其他关键点的信息更新自身特征。

    参数:
        num_token: token 数量，在手部模型中通常等于关键点数量。
        in_token_dims: 输入 token 的特征维度。
        out_token_dims: 输出 token 的特征维度。
        expansion_factor: 门控分支和内容分支的通道扩展倍率。
        s: 查询和键使用的注意力特征维度。
        eps: 尺度归一化时防止除零的最小值。
        dropout_rate: 注意力核的随机失活概率。
        drop_path: 主分支的随机深度概率。
        attn_type: 注意力类型，可选择自注意力或交叉注意力。
        act_fn: 线性投影后使用的激活函数。
        bias: 线性层是否使用偏置。
        use_rel_bias: 是否加入 token 相对位置偏置。
        pos_enc: 是否使用旋转位置编码。
    """

    # 创建门控、内容、注意力和输出投影所需的全部网络层。
    def __init__(self,
                 num_token,
                 in_token_dims,
                 out_token_dims,
                 expansion_factor=2,
                 s=128,
                 eps=1e-5,
                 dropout_rate=0.,
                 drop_path=0.,
                 attn_type='self-attn',
                 act_fn='SiLU',
                 bias=False,
                 use_rel_bias=True,
                 pos_enc=False):

        # 初始化 PyTorch 模块基类。
        super(RTMCCBlock, self).__init__()
        # 保存查询和键的特征维度。
        self.s = s
        # 保存 token 数量。
        self.num_token = num_token
        # 保存是否使用相对位置偏置。
        self.use_rel_bias = use_rel_bias
        # 保存注意力类型。
        self.attn_type = attn_type
        # 保存是否使用旋转位置编码。
        self.pos_enc = pos_enc
        # 随机深度只在训练时生效；推理时等价于恒等映射。
        self.drop_path = DropPath(drop_path) \
            if drop_path > 0. else nn.Identity()

        # 门控与内容分支使用的扩展维度。
        self.e = int(in_token_dims * expansion_factor)
        # 根据配置决定是否创建相对位置偏置参数。
        if use_rel_bias:
            # 自注意力使用一维相对距离参数表。
            if attn_type == 'self-attn':
                # 创建覆盖所有相对位置的可学习偏置向量。
                self.w = nn.Parameter(
                    torch.rand([2 * num_token - 1], dtype=torch.float))
            # 交叉注意力使用两组可学习位置基础向量。
            else:
                # 创建查询侧的位置基础向量。
                self.a = nn.Parameter(torch.rand([1, s], dtype=torch.float))
                # 创建键侧的位置基础向量。
                self.b = nn.Parameter(torch.rand([1, s], dtype=torch.float))
        # 将注意力融合后的扩展特征投影回输出维度。
        self.o = nn.Linear(self.e, out_token_dims, bias=bias)

        # 自注意力和交叉注意力需要不同的输入投影结构。
        if attn_type == 'self-attn':
            # 一次线性映射同时生成门控 u、内容 v 和注意力基础特征 base。
            self.uv = nn.Linear(in_token_dims, 2 * self.e + self.s, bias=bias)
            # 创建查询和键的逐通道缩放参数。
            self.gamma = nn.Parameter(torch.rand((2, self.s)))
            # 创建查询和键的逐通道平移参数。
            self.beta = nn.Parameter(torch.rand((2, self.s)))
        # 交叉注意力分别从不同输入构造查询、键和值。
        else:
            # 从查询输入同时生成门控分支和查询特征。
            self.uv = nn.Linear(in_token_dims, self.e + self.s, bias=bias)
            # 将外部键输入投影到注意力特征维度。
            self.k_fc = nn.Linear(in_token_dims, self.s, bias=bias)
            # 将外部值输入投影到扩展特征维度。
            self.v_fc = nn.Linear(in_token_dims, self.e, bias=bias)
            # 使用 Xavier 均匀分布初始化键投影权重。
            nn.init.xavier_uniform_(self.k_fc.weight)
            # 使用 Xavier 均匀分布初始化值投影权重。
            nn.init.xavier_uniform_(self.v_fc.weight)

        # 注意力前归一化，稳定不同关键点 token 的数值尺度。
        self.ln = ScaleNorm(in_token_dims, eps=eps)

        # 使用 Xavier 均匀分布初始化主输入投影权重。
        nn.init.xavier_uniform_(self.uv.weight)

        # 根据配置创建 SiLU 或 ReLU 激活函数。
        if act_fn == 'SiLU' or act_fn == nn.SiLU:
            # 确认当前 PyTorch 版本支持 SiLU。
            assert digit_version(TORCH_VERSION) >= digit_version('1.7.0'), \
                'SiLU activation requires PyTorch version >= 1.7'

            # 创建原地计算的 SiLU 激活层。
            self.act_fn = nn.SiLU(True)
        # 配置为 ReLU 时创建 ReLU 激活层。
        elif act_fn == 'ReLU' or act_fn == nn.ReLU:
            # 创建原地计算的 ReLU 激活层。
            self.act_fn = nn.ReLU(True)
        # 其他激活函数不在当前实现支持范围内。
        else:
            # 抛出异常，防止模型以未定义激活方式运行。
            raise NotImplementedError

        # 仅当输入输出维度相同时才能直接建立残差连接。
        if in_token_dims == out_token_dims:
            # 标记当前模块启用残差连接。
            self.shortcut = True
            # 创建残差分支的可学习缩放层。
            self.res_scale = Scale(in_token_dims)
        # 输入输出维度不一致时关闭残差连接。
        else:
            # 标记当前模块不使用捷径分支。
            self.shortcut = False

        # 预先计算注意力缩放因子，避免每次前向传播重复开方。
        self.sqrt_s = math.sqrt(s)

        # 保存注意力核随机失活概率。
        self.dropout_rate = dropout_rate

        # 只有失活概率大于零时才创建随机失活层。
        if dropout_rate > 0.:
            # 创建用于注意力核的随机失活层。
            self.dropout = nn.Dropout(dropout_rate)

    # 根据 token 相对距离构造注意力偏置矩阵。
    def rel_pos_bias(self, seq_len, k_len=None):
        """构造 token 间的相对位置偏置。"""

        # 自注意力从一维相对距离表展开出二维偏置矩阵。
        # 自注意力模式直接从当前输入中同时构造门控、内容和注意力基础特征。
        if self.attn_type == 'self-attn':
            # 截取当前序列需要的偏置并填充，再复制到每个查询位置。
            t = F.pad(self.w[:2 * seq_len - 1], [0, seq_len]).repeat(seq_len)
            # 调整形状，使每行能够提取对应查询位置的相对距离窗口。
            t = t[..., :-seq_len].reshape(-1, seq_len, 3 * seq_len - 2)
            # 计算中间窗口需要裁去的长度。
            r = (2 * seq_len - 1) // 2
            # 截取最终的方形相对位置偏置矩阵。
            t = t[..., r:-r]
        # 交叉注意力通过两组旋转位置向量的乘积生成偏置。
        else:
            # 扩展并编码查询侧位置向量。
            a = rope(self.a.repeat(seq_len, 1), dim=0)
            # 扩展并编码键侧位置向量。
            b = rope(self.b.repeat(k_len, 1), dim=0)
            # 计算查询位置与键位置之间的批量矩阵乘积。
            t = torch.bmm(a, b.permute(0, 2, 1))
        # 返回可直接加到注意力分数上的偏置矩阵。
        return t

    # 执行不含外层残差连接的门控注意力主分支。
    def _forward(self, inputs):
        """执行 GAU 主分支前向传播。"""

        # 自注意力的查询、键和值都来自同一个输入。
        if self.attn_type == 'self-attn':
            # 直接把输入保存为当前 token 特征。
            x = inputs
        # 交叉注意力分别接收查询输入、键输入和值输入。
        else:
            # 将三组输入张量拆开。
            x, k, v = inputs

        # Pre-Norm：先归一化，再进入门控注意力。
        x = self.ln(x)

        # [B, K, in_token_dims] -> [B, K, e + e + s]
        # 同时生成后续门控、内容和注意力所需特征。
        uv = self.uv(x)
        # 对联合投影结果施加非线性激活。
        uv = self.act_fn(uv)

        # 自注意力模式直接从当前输入中构造门控、内容和注意力基础特征。
        if self.attn_type == 'self-attn':
            # [B, K, e + e + s] -> [B, K, e], [B, K, e], [B, K, s]
            u, v, base = torch.split(uv, [self.e, self.e, self.s], dim=2)
            # [B, K, 1, s] * [1, 1, 2, s] + [2, s] -> [B, K, 2, s]
            base = base.unsqueeze(2) * self.gamma[None, None, :] + self.beta

            # 启用位置编码时，为查询和键的基础特征注入 token 位置信息。
            if self.pos_enc:
                # 沿 token 维度执行旋转位置编码。
                base = rope(base, dim=1)
            # [B, K, 2, s] -> [B, K, s], [B, K, s]
            q, k = torch.unbind(base, dim=2)

        else:
            # [B, K, e + s] -> [B, K, e], [B, K, s]
            u, q = torch.split(uv, [self.e, self.s], dim=2)

            # 把外部键输入投影到注意力特征空间。
            k = self.k_fc(k)
            # 把外部值输入投影到扩展内容空间。
            v = self.v_fc(v)

            # 启用位置编码时，同时编码查询和键。
            if self.pos_enc:
                # 为查询特征注入位置编码。
                q = rope(q, 1)
                # 为键特征注入位置编码。
                k = rope(k, 1)

        # [B, K, s].permute() -> [B, s, K]
        # [B, K, s] x [B, s, K] -> [B, K, K]
        # 计算每对关键点之间的相关性，得到 [B, K, K] 关系矩阵。
        qk = torch.bmm(q, k.permute(0, 2, 1))

        # 根据配置决定是否加入相对位置偏置。
        if self.use_rel_bias:
            # 自注意力只需要当前查询序列长度。
            if self.attn_type == 'self-attn':
                # 构造方形自注意力偏置矩阵。
                bias = self.rel_pos_bias(q.size(1))
            # 交叉注意力需要分别提供查询长度和键长度。
            else:
                # 构造可能为非方形的交叉注意力偏置矩阵。
                bias = self.rel_pos_bias(q.size(1), k.size(1))
            # 将有效区域的偏置加到查询键相关性分数上。
            qk += bias[:, :q.size(1), :k.size(1)]
        # [B, K, K]
        # GAU 不使用标准 softmax，而使用 ReLU 平方形成注意力核。
        kernel = torch.square(F.relu(qk / self.sqrt_s))

        # 训练配置启用随机失活时，对注意力核做正则化。
        if self.dropout_rate > 0.:
            # 随机丢弃部分关键点关系。
            kernel = self.dropout(kernel)
        # [B, K, K] x [B, K, e] -> [B, K, e]
        # 先用关系矩阵聚合其他关键点的内容，再由门控分支 u 控制通过量。
        x = u * torch.bmm(kernel, v)
        # [B, K, e] -> [B, K, out_token_dims]
        x = self.o(x)

        # 返回主分支更新后的 token 特征。
        return x

    # 执行完整门控注意力计算，并按条件加入残差连接。
    def forward(self, x):
        """执行 GAU，并在维度匹配时加入可学习缩放的残差连接。"""

        # 输入输出维度一致时使用残差结构。
        if self.shortcut:
            # 交叉注意力的残差只取查询侧输入。
            if self.attn_type == 'cross-attn':
                # 保存查询输入作为捷径分支。
                res_shortcut = x[0]
            # 自注意力直接使用完整输入作为捷径分支。
            else:
                # 保存原始 token 特征作为捷径分支。
                res_shortcut = x
            # 计算主分支并施加随机深度。
            main_branch = self.drop_path(self._forward(x))
            # 将缩放后的残差分支与主分支相加。
            return self.res_scale(res_shortcut) + main_branch
        # 维度不匹配时只返回主分支结果。
        else:
            # 计算主分支并施加随机深度。
            return self.drop_path(self._forward(x))
