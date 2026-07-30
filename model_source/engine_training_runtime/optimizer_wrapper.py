"""MMEngine 单精度优化器包装器的同版本正式源码阅读副本。

RTMPose 计算出 ``loss_kpt`` 后，真正的反向传播和参数更新发生在这里：
``update_params -> backward -> step -> zero_grad``。本文件的代码与当前环境所用
MMEngine 版本对应，中文注释不会改变原有执行逻辑。
"""
# 导入日志级别常量，用于输出梯度累积风险提示。
import logging
# 导入上下文管理器装饰器，用于封装分布式梯度同步控制。
from contextlib import contextmanager
# 导入类型标注。
from typing import Dict, List, Optional

# 导入 PyTorch 张量与梯度工具。
import torch
# 导入神经网络模块基类。
import torch.nn as nn
# 导入 PyTorch 优化器基类。
from torch.optim import Optimizer

# 导入训练消息中心和日志输出函数。
from mmengine.logging import MessageHub, print_log
# 导入优化器包装器注册表。
from mmengine.registry import OPTIM_WRAPPERS
# 导入 BatchNorm 检测工具，用于提示梯度累积风险。
from mmengine.utils.dl_utils import has_batch_norm
# 导入优化器包装器公共基类。
from .base import BaseOptimWrapper


# 将该包装器注册到 MMEngine 配置系统。
@OPTIM_WRAPPERS.register_module()
# 定义单精度训练使用的优化器包装器。
class OptimWrapper(BaseOptimWrapper):
    """为 PyTorch optimizer 提供统一的反向传播与参数更新接口。

    它在原生 torch.optim.Optimizer 外增加梯度累积、梯度裁剪和统一训练上下文。
    普通单精度训练直接使用本类，混合精度子类会重写 backward 或 step。

    参数：
        optimizer：真正修改模型参数的 PyTorch 优化器。
        accumulative_counts：累计多少个批次的梯度后更新一次参数。
        clip_grad：梯度范数裁剪或数值裁剪配置。
    """

    def __init__(self,
                 optimizer: Optimizer,
                 accumulative_counts: int = 1,
                 clip_grad: Optional[dict] = None):
        # 梯度至少每 1 次迭代更新一次，不能设为 0 或负数。
        assert accumulative_counts > 0, (
            '_accumulative_counts at least greater than or equal to 1')
        # 大于 1 时启用梯度累积：多次 backward 后才 optimizer.step。
        self._accumulative_counts = accumulative_counts
        # 保存真正执行参数更新的 torch.optim.Optimizer。
        self.optimizer = optimizer

        # 提供裁剪配置时，解析裁剪方式及其参数。
        if clip_grad is not None:
            # 裁剪配置必须是非空字典，否则无法确定裁剪阈值。
            assert isinstance(clip_grad, dict) and clip_grad, (
                'If `clip_grad` is not None, it should be a `dict` '
                'which is the arguments of `torch.nn.utils.clip_grad_norm_` '
                'or clip_grad_value_`.')
            # 取出裁剪类型；未指定时默认按梯度范数裁剪。
            clip_type = clip_grad.pop('type', 'norm')
            # 选择整体范数裁剪实现。
            if clip_type == 'norm':
                # 按整体梯度范数裁剪，常用于防止梯度爆炸。
                self.clip_func = torch.nn.utils.clip_grad_norm_
                # 设置写入日志时使用的梯度指标名称。
                self.grad_name = 'grad_norm'
            # 选择逐元素数值裁剪实现。
            elif clip_type == 'value':
                # 把每个梯度元素直接限制在给定数值范围。
                self.clip_func = torch.nn.utils.clip_grad_value_
                # 设置写入日志时使用的梯度指标名称。
                self.grad_name = 'grad_value'
            # 其他字符串没有对应的 PyTorch 裁剪函数。
            else:
                # 抛出异常并显示无法识别的裁剪类型。
                raise ValueError('type of clip_grad should be "norm" or '
                                 f'"value" but got {clip_type}')
            # 除 type 外还必须提供 max_norm、clip_value 等实际阈值参数。
            assert clip_grad, ('`clip_grad` should contain other arguments '
                               'besides `type`. The arguments should match '
                               'with the `torch.nn.utils.clip_grad_norm_` or '
                               'clip_grad_value_`')
        # None 表示不裁剪，否则保存裁剪函数所需参数。
        self.clip_grad_kwargs = clip_grad
        # 记录梯度范数等训练日志。
        self.message_hub = MessageHub.get_current_instance()
        # 已完成 backward 的内部迭代计数。
        self._inner_count = 0
        # 保存训练总迭代数，确保末尾不足一个累积周期的梯度也能更新。
        self._max_counts = -1
        # 保存末尾剩余批次数，用于重新计算最后一个累积周期的损失缩放系数。
        self._remainder_counts = -1

        # 多参数组时建立基础参数设置，供学习率调度器记录未缩放的基准值。
        if len(optimizer.param_groups) > 1:
            # 创建占位参数，使基础设置保持与优化器参数组相同的数据结构。
            self.base_param_settings = {
                'params': torch.tensor([0.0], dtype=torch.float)
            }
            # 复制优化器默认超参数，如学习率、动量和权重衰减。
            self.base_param_settings.update(**self.optimizer.defaults)
        else:
            # 单参数组不需要额外保存基础设置。
            self.base_param_settings = None  # type: ignore

    def update_params(  # type: ignore
            self,
            loss: torch.Tensor,
            step_kwargs: Optional[Dict] = None,
            zero_kwargs: Optional[Dict] = None) -> None:
        """完成一次“损失 -> 梯度 -> 参数更新”的完整流程。

        参数：
            loss：需要反向传播的标量总损失。
            step_kwargs：传给 optimizer.step 的可选参数。
            zero_kwargs：传给 optimizer.zero_grad 的可选参数。
        """
        # 没有额外参数时使用空字典，后面可统一用 **kwargs 展开。
        if step_kwargs is None:
            # 为优化器更新阶段创建空参数字典。
            step_kwargs = {}
        # 没有清梯度参数时也使用空字典。
        if zero_kwargs is None:
            # 为清理梯度阶段创建空参数字典。
            zero_kwargs = {}
        # 梯度累积时要先缩小 loss，避免累积后的梯度被无意放大。
        loss = self.scale_loss(loss)
        # 内部最终执行 loss.backward()，梯度写入每个 Parameter.grad。
        self.backward(loss)
        # 仅在达到梯度累积次数或到达最后一轮时更新参数。
        if self.should_update():
            # 根据梯度修改模型参数。
            self.step(**step_kwargs)
            # 参数更新后清空旧梯度，防止下一轮继续无意累加。
            self.zero_grad(**zero_kwargs)

    def backward(self, loss: torch.Tensor, **kwargs) -> None:
        """执行 PyTorch 自动微分的反向传播。

        混合精度子类可以在这里加入 GradScaler，但仍必须更新内部迭代计数。

        参数：
            loss：当前批次经过缩放后的总损失。
            kwargs：继续传给 Tensor.backward 的参数。
        """
        # 从标量损失沿计算图反向应用链式法则，计算所有可训练参数的梯度。
        loss.backward(**kwargs)
        # 记录已经反向传播的次数，供梯度累积逻辑判断是否该更新参数。
        self._inner_count += 1

    def zero_grad(self, **kwargs) -> None:
        """清除优化器所管理参数的旧梯度。

        参数：
            kwargs：继续传给 optimizer.zero_grad 的参数。
        """
        # 常见配置 set_to_none=True 会把 grad 设为 None，通常更省内存。
        self.optimizer.zero_grad(**kwargs)

    def step(self, **kwargs) -> None:
        """根据当前梯度执行一次参数更新。

        如果启用了梯度裁剪，则先限制梯度，再调用底层优化器修改参数。

        参数：
            kwargs：继续传给 optimizer.step 的参数。
        """
        # 只有配置了有效裁剪参数时才执行梯度裁剪。
        if self.clip_grad_kwargs:
            # 在更新前裁剪过大的梯度。
            self._clip_grad()
        # SGD/Adam/AdamW 等优化算法真正修改 Parameter.data 的位置。
        self.optimizer.step(**kwargs)

    @contextmanager
    def optim_context(self, model: nn.Module):
        """为梯度累积和混合精度提供统一计算上下文。

        普通单精度训练只利用该上下文减少分布式梯度同步；混合精度子类可在此
        额外开启自动类型转换。
        """
        # 尚未到参数更新时机且模型支持 no_sync 时，暂时关闭分布式梯度同步。
        if not self.should_sync() and hasattr(model, 'no_sync'):
            # 进入 DDP 的 no_sync 上下文，只在本机累积当前批次梯度。
            with model.no_sync():
                # 把上下文控制权交还给 train_step 中的前向计算。
                yield
        else:
            # 单卡训练或需要同步时使用空上下文，不改变前向计算。
            yield

    def _clip_grad(self) -> None:
        """收集有效梯度并按配置执行梯度裁剪。"""
        # 一个 optimizer 可以有多个参数组，例如骨干网络和预测头使用不同学习率。
        params: List[torch.Tensor] = []
        # 逐参数组收集优化器当前管理的全部参数。
        for param_group in self.optimizer.param_groups:
            # 将该参数组中的 Parameter 追加到统一列表。
            params.extend(param_group['params'])

        # 只保留需要训练且本轮确实得到梯度的参数。
        params = list(
            filter(lambda p: p.requires_grad and p.grad is not None, params))
        # 至少存在一个有效梯度时才调用裁剪函数。
        if len(params) > 0:
            # clip_func 可能是 clip_grad_norm_ 或 clip_grad_value_。
            grad = self.clip_func(params, **self.clip_grad_kwargs)
            # 按数值裁剪时返回 None，按范数裁剪时返回裁剪前的总范数。
            if grad is not None:
                # 把梯度范数写入消息中心，供训练日志和可视化工具读取。
                self.message_hub.update_scalar(f'train/{self.grad_name}',
                                               float(grad))

    def initialize_count_status(self, model: nn.Module, init_counts: int,
                                max_counts: int) -> None:
        """初始化梯度累积计数，保证最后不足一个周期的梯度不会丢失。"""
        # 恢复训练时从已完成的反向传播次数继续计数。
        self._inner_count = init_counts
        # 保存本次训练最多执行多少次反向传播。
        self._max_counts = max_counts
        # 恢复点不在累积周期边界时，之前未更新的梯度无法从检查点恢复。
        if self._inner_count % self._accumulative_counts != 0:
            # 输出警告，提示恢复位置可能造成轻微结果差异。
            print_log(
                'Resumed iteration number is not divisible by '
                '`_accumulative_counts` in `GradientCumulativeOptimizerHook`, '
                'which means the gradient of some iterations is lost and the '
                'result may be influenced slightly.',
                logger='current',
                level=logging.WARNING)

        # BatchNorm 的批统计量不会随梯度累积合并，因此可能影响训练结果。
        if has_batch_norm(model) and self._accumulative_counts > 1:
            # 输出风险提示，但不阻止训练继续。
            print_log(
                'Gradient accumulative may slightly decrease '
                'performance because the model has BatchNorm layers.',
                logger='current',
                level=logging.WARNING)
        # 计算最后一个不完整累积周期包含多少个批次。
        self._remainder_counts = self._max_counts % self._accumulative_counts

    def should_update(self) -> bool:
        """判断当前迭代是否已经积累了足够梯度，可以更新参数。

        达到完整累积周期或已经到达训练末尾时返回真。
        """
        # 两个条件分别覆盖正常累积周期和最后一个不完整周期。
        return (self._inner_count % self._accumulative_counts == 0
                or self._inner_count == self._max_counts)

    def should_sync(self) -> bool:
        """判断下一次反向传播是否需要执行分布式梯度同步。"""
        # optim_context 发生在 backward 之前，因此用 inner_count 加一预测下一步。
        return ((self._inner_count + 1) % self._accumulative_counts == 0
                or (self._inner_count + 1) == self._max_counts)

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """按梯度累积次数缩放损失。

        参数：
            loss：模型计算出的原始总损失。

        返回：
            按当前梯度累积周期缩放后的损失。
        """
        # 累积次数为一表示每个批次立即更新参数。
        if self._accumulative_counts == 1:
            # 不使用梯度累积时保持原始损失不变。
            loss_factor = 1
        # 未知训练总迭代数时无法单独计算最后一个不完整周期。
        elif self._max_counts == -1:
            # 未知总迭代数时，默认按固定累积次数缩放。
            loss_factor = self._accumulative_counts
        else:
            # 完整累积周期按设定次数缩放，最后不足一个周期时按实际剩余批次数缩放。
            if self._inner_count < self._max_counts - self._remainder_counts:
                # 当前仍位于完整累积周期。
                loss_factor = self._accumulative_counts
            else:
                # 当前位于最后一个不完整累积周期。
                loss_factor = self._remainder_counts
            # 缩放因子必须为正，否则初始化的总迭代数或起始计数不合法。
            assert loss_factor > 0, (
                'loss_factor should be larger than zero! This error could '
                'happened when initialize_iter_status called with an '
                'error `init_counts` or `max_counts`')

        # 除以累积批次数，使多次 backward 的梯度和保持与大批次均值一致。
        loss = loss / loss_factor
        # 返回仍保留计算图的缩放损失。
        return loss

    # 把内部反向传播计数暴露为只读属性。
    @property
    def inner_count(self):
        """返回优化器包装器已经执行的反向传播次数。"""
        # 外部只能读取，不能绕过累积逻辑直接修改计数。
        return self._inner_count

    def __repr__(self):
        """生成包含包装器类型、累积次数和底层优化器的可读文本。"""
        # 先拼接包装器自身的关键信息。
        wrapper_info = (f'Type: {type(self).__name__}\n'
                        f'_accumulative_counts: {self._accumulative_counts}\n'
                        'optimizer: \n')
        # 再获取底层优化器及其参数组配置。
        optimizer_str = repr(self.optimizer) + '\n'
        # 合并两部分文本供日志或交互式调试显示。
        return wrapper_info + optimizer_str
