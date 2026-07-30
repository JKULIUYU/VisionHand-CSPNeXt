"""MMEngine 训练循环的同版本正式源码阅读副本。

本项目默认使用 EpochBasedTrainLoop。它只负责“何时取数据、何时训练、何时验证”，
网络前向和反向传播分别由模型 train_step 与 OptimWrapper 完成。
"""
# 导入二分查找工具，用于选择当前阶段的验证间隔。
import bisect
# 导入日志级别常量。
import logging
# 导入休眠函数，重建 DataLoader 迭代器时避免工作进程死锁。
import time
# 导入类型标注。
from typing import Dict, List, Optional, Sequence, Tuple, Union

# 导入 PyTorch，用于关闭验证梯度和标注返回模型类型。
import torch
# 导入 DataLoader 类型。
from torch.utils.data import DataLoader

# 导入评价器，汇总关键点精度等验证指标。
from mmengine.evaluator import Evaluator
# 导入历史缓冲区和日志输出函数。
from mmengine.logging import HistoryBuffer, print_log
# 导入训练循环注册表。
from mmengine.registry import LOOPS
# 导入统一数据元素类型，用于识别预测结果中附带的损失。
from mmengine.structures import BaseDataElement
# 导入张量列表检查工具。
from mmengine.utils import is_list_of
# 导入自动精度转换上下文。
from .amp import autocast
# 导入训练循环公共基类。
from .base_loop import BaseLoop
# 导入动态验证周期计算函数。
from .utils import calc_dynamic_intervals


# 把按 epoch 训练循环注册到配置系统。
@LOOPS.register_module()
# 定义按完整数据集轮次组织训练的循环。
class EpochBasedTrainLoop(BaseLoop):
    """以 epoch 为单位组织训练的主循环。

    参数：
        runner：持有模型、优化器、Hook 和验证循环的总控制器。
        dataloader：训练 DataLoader 或其配置字典。
        max_epochs：总训练轮数。
        val_begin：从第几轮开始验证。
        val_interval：每隔多少轮验证一次。
        dynamic_intervals：里程碑与新验证间隔组成的列表。
    """

    def __init__(
            self,
            runner,
            dataloader: Union[DataLoader, Dict],
            max_epochs: int,
            val_begin: int = 1,
            val_interval: int = 1,
            dynamic_intervals: Optional[List[Tuple[int, int]]] = None) -> None:
        # 初始化基类并构造或保存 DataLoader。
        super().__init__(runner, dataloader)
        # 用户配置的总训练轮数。
        self._max_epochs = int(max_epochs)
        # 验证总轮数没有在整数转换时丢失小数。
        assert self._max_epochs == max_epochs, \
            f'`max_epochs` should be a integer number, but get {max_epochs}.'
        # 一个 epoch 的迭代数等于 DataLoader 中 mini-batch 的数量。
        self._max_iters = self._max_epochs * len(self.dataloader)
        # 当前 epoch 从 0 开始计数。
        self._epoch = 0
        # 全局 iteration 也从 0 开始计数。
        self._iter = 0
        # 保存开始验证的轮次。
        self.val_begin = val_begin
        # 保存当前验证间隔。
        self.val_interval = val_interval
        # 提前停止 Hook 可以把该标志设为真，从而终止主循环。
        self.stop_training = False
        # 数据集提供元信息时，将关键点定义等信息交给可视化器。
        if hasattr(self.dataloader.dataset, 'metainfo'):
            # 保存数据集元信息，保证绘图时使用正确骨架连接关系。
            self.runner.visualizer.dataset_meta = \
                self.dataloader.dataset.metainfo
        else:
            # 缺少元信息时输出警告，可视化仍可继续但无法使用数据集定义。
            print_log(
                f'Dataset {self.dataloader.dataset.__class__.__name__} has no '
                'metainfo. ``dataset_meta`` in visualizer will be '
                'None.',
                logger='current',
                level=logging.WARNING)

        # 根据固定间隔和动态配置生成可用二分查找选择的阶段表。
        self.dynamic_milestones, self.dynamic_intervals = \
            calc_dynamic_intervals(
                self.val_interval, dynamic_intervals)

    # 将总训练轮数作为只读属性提供给 Runner 和 Hook。
    @property
    def max_epochs(self):
        """返回总训练轮数。"""
        # 返回初始化时保存的最大轮数。
        return self._max_epochs

    # 将总训练迭代数作为只读属性提供给学习率调度器。
    @property
    def max_iters(self):
        """返回总训练迭代数。"""
        # 返回最大轮数乘每轮批次数得到的总迭代数。
        return self._max_iters

    # 暴露当前已完成轮数。
    @property
    def epoch(self):
        """返回当前训练轮次计数。"""
        # 计数从零开始，并在每轮结束后增加。
        return self._epoch

    # 暴露当前已完成批次数。
    @property
    def iter(self):
        """返回当前全局迭代计数。"""
        # 计数跨 epoch 连续累加。
        return self._iter

    def run(self) -> torch.nn.Module:
        """启动完整训练任务。"""
        # Hook 可在训练开始前初始化日志、计时器或学习率调度状态。
        self.runner.call_hook('before_train')

        # 逐 epoch 训练，达到最大轮数或提前停止条件后退出。
        while self._epoch < self._max_epochs and not self.stop_training:
            # 完整执行当前训练轮次。
            self.run_epoch()

            # 根据动态验证策略决定当前 epoch 是否执行验证。
            self._decide_current_val_interval()
            # 已配置验证循环且达到验证时间点时执行一次完整验证。
            if (self.runner.val_loop is not None
                    and self._epoch >= self.val_begin
                    and (self._epoch % self.val_interval == 0
                         or self._epoch == self._max_epochs)):
                # 调用 Runner 中已经构建好的验证循环。
                self.runner.val_loop.run()

        # 通知各 Hook 训练已经完成。
        self.runner.call_hook('after_train')
        # 返回完成训练后的模型，方便上层继续保存或评价。
        return self.runner.model

    def run_epoch(self) -> None:
        """完整遍历一次 DataLoader。"""
        # epoch 开始前执行 Hook。
        self.runner.call_hook('before_train_epoch')
        # 把 Dropout 和 BatchNorm 等模块切换到训练模式。
        self.runner.model.train()
        # 每次循环得到一个 mini-batch。
        for idx, data_batch in enumerate(self.dataloader):
            # 使用当前批次编号和数据执行一次训练迭代。
            self.run_iter(idx, data_batch)

        # epoch 结束后执行 Hook。
        self.runner.call_hook('after_train_epoch')
        # 当前轮次完成后递增 epoch 计数。
        self._epoch += 1

    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """训练一个 mini-batch。

        参数：
            data_batch：DataLoader 产生的一个批次。
        """
        # 计时、学习率更新等 Hook 可以在本次迭代前运行。
        self.runner.call_hook(
            'before_train_iter', batch_idx=idx, data_batch=data_batch)
        # train_step 内部会：
        # 1. 调用数据预处理器；
        # 2. 以 mode='loss' 执行姿态模型；
        # 3. 汇总损失；
        # 4. 调用 optim_wrapper.update_params() 完成 backward 和 step。
        outputs = self.runner.model.train_step(
            data_batch, optim_wrapper=self.runner.optim_wrapper)

        # 把损失和指标交给日志、可视化等 Hook。
        self.runner.call_hook(
            'after_train_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)
        # mini-batch 完成后增加全局迭代计数。
        self._iter += 1

    def _decide_current_val_interval(self) -> None:
        """根据当前轮次动态调整验证间隔。"""
        # 在里程碑表中查找下一轮所属的验证阶段。
        step = bisect.bisect(self.dynamic_milestones, (self.epoch + 1))
        # 使用该阶段对应的间隔覆盖当前验证周期。
        self.val_interval = self.dynamic_intervals[step - 1]


# 定义可在数据耗尽后自动重启的迭代器。
class _InfiniteDataloaderIterator:
    """为按 iteration 训练循环提供不会永久耗尽的数据迭代器。"""

    def __init__(self, dataloader: DataLoader) -> None:
        # 保存原始 DataLoader，数据耗尽时用它重建迭代器。
        self._dataloader = dataloader
        # 创建第一轮数据迭代器。
        self._iterator = iter(self._dataloader)
        # 记录内部数据轮次，供分布式采样器重新打乱数据。
        self._epoch = 0

    def __iter__(self):
        """返回迭代器自身。"""
        # 该对象同时实现可迭代对象和迭代器协议。
        return self

    def __next__(self) -> Sequence[dict]:
        """返回下一个批次，耗尽时自动开启新一轮。"""
        # 优先尝试从当前 DataLoader 迭代器取出一个批次。
        try:
            # 获取当前内部迭代器的下一个批次。
            data = next(self._iterator)
        # 当前数据轮次耗尽时重建内部迭代器。
        except StopIteration:
            # 输出提示，建议正式训练使用 InfiniteSampler 降低重启开销。
            print_log(
                'Reach the end of the dataloader, it will be '
                'restarted and continue to iterate. It is '
                'recommended to use '
                '`mmengine.dataset.InfiniteSampler` to enable the '
                'dataloader to iterate infinitely.',
                logger='current',
                level=logging.WARNING)
            # 增加内部数据轮次计数。
            self._epoch += 1
            # 分布式 sampler 支持 set_epoch 时更新轮次以改变随机顺序。
            if hasattr(self._dataloader, 'sampler') and hasattr(
                    self._dataloader.sampler, 'set_epoch'):
                # 直接调用 DataLoader 顶层采样器的轮次设置接口。
                self._dataloader.sampler.set_epoch(self._epoch)

            # 某些 DataLoader 把真实 sampler 包装在 batch_sampler 内。
            elif hasattr(self._dataloader, 'batch_sampler') and hasattr(
                    self._dataloader.batch_sampler.sampler, 'set_epoch'):
                # 更新 batch_sampler 内部采样器的轮次。
                self._dataloader.batch_sampler.sampler.set_epoch(self._epoch)
            # 短暂停顿，让上一轮 DataLoader 工作进程安全结束，降低死锁概率。
            time.sleep(2)
            # 从原 DataLoader 创建新一轮迭代器。
            self._iterator = iter(self._dataloader)
            # 取出新一轮的第一个批次。
            data = next(self._iterator)
        # 返回本次成功取得的批数据。
        return data


# 把按 iteration 训练循环注册到配置系统。
@LOOPS.register_module()
# 定义按固定批次数而非完整 epoch 组织训练的循环。
class IterBasedTrainLoop(BaseLoop):
    """按固定迭代次数组织训练。

    参数：
        runner：训练总控制器。
        dataloader：训练 DataLoader 或其配置字典。
        max_iters：总训练迭代数。
        val_begin：从第几次迭代开始验证。
        val_interval：每隔多少次迭代验证一次。
        dynamic_intervals：里程碑与新验证间隔组成的列表。
    """

    def __init__(
            self,
            runner,
            dataloader: Union[DataLoader, Dict],
            max_iters: int,
            val_begin: int = 1,
            val_interval: int = 1000,
            dynamic_intervals: Optional[List[Tuple[int, int]]] = None) -> None:
        # 初始化循环基类并构造或保存 DataLoader。
        super().__init__(runner, dataloader)
        # 把总迭代次数转换为整数保存。
        self._max_iters = int(max_iters)
        # 验证配置没有在整数转换时丢失小数。
        assert self._max_iters == max_iters, \
            f'`max_iters` should be a integer number, but get {max_iters}'
        # 迭代式循环视作一个大 epoch，以兼容按 epoch 查询状态的 Hook。
        self._max_epochs = 1
        # 初始化当前 epoch 计数。
        self._epoch = 0
        # 初始化全局迭代计数。
        self._iter = 0
        # 保存开始验证的迭代位置。
        self.val_begin = val_begin
        # 保存当前验证间隔。
        self.val_interval = val_interval
        # 提前停止 Hook 可以修改该标志并终止训练。
        self.stop_training = False
        # 数据集提供元信息时同步给可视化器。
        if hasattr(self.dataloader.dataset, 'metainfo'):
            # 保存关键点名称和骨架连接关系等数据集定义。
            self.runner.visualizer.dataset_meta = \
                self.dataloader.dataset.metainfo
        else:
            # 缺少元信息时输出提示，但不阻止数值训练。
            print_log(
                f'Dataset {self.dataloader.dataset.__class__.__name__} has no '
                'metainfo. ``dataset_meta`` in visualizer will be '
                'None.',
                logger='current',
                level=logging.WARNING)
        # 创建耗尽后可自动重启的 DataLoader 迭代器。
        self.dataloader_iterator = _InfiniteDataloaderIterator(self.dataloader)

        # 生成动态验证间隔的里程碑表。
        self.dynamic_milestones, self.dynamic_intervals = \
            calc_dynamic_intervals(
                self.val_interval, dynamic_intervals)

    # 暴露兼容用的总 epoch 数。
    @property
    def max_epochs(self):
        """返回兼容按 epoch 接口所需的总轮数。"""
        # 迭代式训练整体被视作一个 epoch。
        return self._max_epochs

    # 暴露总训练迭代数。
    @property
    def max_iters(self):
        """返回总训练迭代数。"""
        # 返回用户配置的最大批次数。
        return self._max_iters

    # 暴露当前兼容 epoch 计数。
    @property
    def epoch(self):
        """返回当前兼容轮次。"""
        # 迭代式训练期间通常保持为零。
        return self._epoch

    # 暴露当前全局迭代计数。
    @property
    def iter(self):
        """返回当前全局迭代计数。"""
        # 每完成一个批次后增加一次。
        return self._iter

    def run(self) -> None:
        """启动按 iteration 组织的完整训练任务。"""
        # 通知 Hook 整体训练即将开始。
        self.runner.call_hook('before_train')
        # 把整个迭代训练视作一个大 epoch，并触发对应 Hook。
        self.runner.call_hook('before_train_epoch')
        # 从检查点恢复时，需要跳过已经训练过的批次。
        if self._iter > 0:
            # 输出将要跳过的数据步数。
            print_log(
                f'Advance dataloader {self._iter} steps to skip data '
                'that has already been trained',
                logger='current',
                level=logging.WARNING)
            # 逐批推进无限迭代器，恢复到检查点对应的数据位置。
            for _ in range(self._iter):
                # 丢弃已经训练过的一个批次。
                next(self.dataloader_iterator)
        # 在达到最大迭代数或收到提前停止信号前持续训练。
        while self._iter < self._max_iters and not self.stop_training:
            # 把 Dropout 和 BatchNorm 等模块切到训练模式。
            self.runner.model.train()

            # 从无限迭代器取得下一个训练批次。
            data_batch = next(self.dataloader_iterator)
            # 完成该批次的前向、反向和参数更新。
            self.run_iter(data_batch)

            # 根据当前迭代位置更新验证间隔。
            self._decide_current_val_interval()
            # 达到验证起点和间隔时运行验证循环。
            if (self.runner.val_loop is not None
                    and self._iter >= self.val_begin
                    and (self._iter % self.val_interval == 0
                         or self._iter == self._max_iters)):
                # 调用已构建的验证循环。
                self.runner.val_loop.run()

        # 整个大 epoch 结束后通知 Hook。
        self.runner.call_hook('after_train_epoch')
        # 通知 Hook 整体训练结束。
        self.runner.call_hook('after_train')
        # 返回训练后的模型供上层保存或部署。
        return self.runner.model

    def run_iter(self, data_batch: Sequence[dict]) -> None:
        """训练一个 mini-batch。"""
        # 在前向传播前触发计时、学习率调度等 Hook。
        self.runner.call_hook(
            'before_train_iter', batch_idx=self._iter, data_batch=data_batch)
        # 调用模型训练入口，内部完成预处理、损失计算、反向传播和参数更新。
        outputs = self.runner.model.train_step(
            data_batch, optim_wrapper=self.runner.optim_wrapper)

        # 将当前批次损失和指标交给日志与可视化 Hook。
        self.runner.call_hook(
            'after_train_iter',
            batch_idx=self._iter,
            data_batch=data_batch,
            outputs=outputs)
        # 当前批次完成后增加全局迭代计数。
        self._iter += 1

    def _decide_current_val_interval(self) -> None:
        """根据当前迭代数动态调整验证间隔。"""
        # 在里程碑表中查找下一次迭代所属阶段。
        step = bisect.bisect(self.dynamic_milestones, (self._iter + 1))
        # 更新当前阶段应采用的验证间隔。
        self.val_interval = self.dynamic_intervals[step - 1]


# 把验证循环注册到配置系统。
@LOOPS.register_module()
# 定义不更新参数、只计算预测和指标的验证循环。
class ValLoop(BaseLoop):
    """遍历验证集并汇总评价指标。

    参数：
        runner：验证所依附的总控制器。
        dataloader：验证 DataLoader 或其配置字典。
        evaluator：评价器实例或构建配置。
        fp16：是否使用半精度执行验证前向计算。
    """

    def __init__(self,
                 runner,
                 dataloader: Union[DataLoader, Dict],
                 evaluator: Union[Evaluator, Dict, List],
                 fp16: bool = False) -> None:
        # 初始化循环基类并构造或保存验证 DataLoader。
        super().__init__(runner, dataloader)

        # 配置字典或列表需要由 Runner 构建成评价器。
        if isinstance(evaluator, (dict, list)):
            self.evaluator = runner.build_evaluator(evaluator)  # type: ignore
        else:
            # 已构造对象必须是 Evaluator，防止后续缺少 evaluate 接口。
            assert isinstance(evaluator, Evaluator), (
                'evaluator must be one of dict, list or Evaluator instance, '
                f'but got {type(evaluator)}.')
            # 直接保存调用者提供的评价器实例。
            self.evaluator = evaluator  # type: ignore
        # 数据集提供元信息时同步给评价器和可视化器。
        if hasattr(self.dataloader.dataset, 'metainfo'):
            # 评价器据此解释关键点顺序和数据集定义。
            self.evaluator.dataset_meta = self.dataloader.dataset.metainfo
            # 可视化器据此绘制骨架。
            self.runner.visualizer.dataset_meta = \
                self.dataloader.dataset.metainfo
        else:
            # 缺少元信息时输出警告。
            print_log(
                f'Dataset {self.dataloader.dataset.__class__.__name__} has no '
                'metainfo. ``dataset_meta`` in evaluator, metric and '
                'visualizer will be None.',
                logger='current',
                level=logging.WARNING)
        # 保存验证前向是否开启半精度。
        self.fp16 = fp16
        # 为各验证损失建立历史缓冲区字典。
        self.val_loss: Dict[str, HistoryBuffer] = dict()

    def run(self) -> dict:
        """执行一次完整验证并返回指标字典。"""
        # 通知 Hook 验证阶段开始。
        self.runner.call_hook('before_val')
        # 通知 Hook 本轮验证开始。
        self.runner.call_hook('before_val_epoch')
        # 切换到推理模式，关闭 Dropout 并固定 BatchNorm 统计量。
        self.runner.model.eval()

        # 清空上一次验证留下的损失历史。
        self.val_loss.clear()
        # 逐批遍历验证 DataLoader。
        for idx, data_batch in enumerate(self.dataloader):
            # 对当前验证批次执行预测和指标收集。
            self.run_iter(idx, data_batch)

        # 根据全部预测计算数据集级评价指标。
        metrics = self.evaluator.evaluate(len(self.dataloader.dataset))

        # 模型若额外返回验证损失，则计算其全数据集均值。
        if self.val_loss:
            # 把历史缓冲区整理成普通浮点数字典。
            loss_dict = _parse_losses(self.val_loss, 'val')
            # 将验证损失并入评价指标。
            metrics.update(loss_dict)

        # 把最终指标交给验证结束 Hook。
        self.runner.call_hook('after_val_epoch', metrics=metrics)
        # 通知 Hook 验证阶段结束。
        self.runner.call_hook('after_val')
        # 返回可用于保存最佳检查点的指标字典。
        return metrics

    # 禁用自动微分，减少验证阶段显存和计算开销。
    @torch.no_grad()
    def run_iter(self, idx, data_batch: Sequence[dict]):
        """验证一个 mini-batch。"""
        # 在验证前向前触发计时和可视化等 Hook。
        self.runner.call_hook(
            'before_val_iter', batch_idx=idx, data_batch=data_batch)
        # 根据配置开启或关闭半精度自动类型转换。
        with autocast(enabled=self.fp16):
            # 执行数据预处理和 predict 模式前向。
            outputs = self.runner.model.val_step(data_batch)

        # 从预测列表末尾提取可选损失，并更新历史缓冲区。
        outputs, self.val_loss = _update_losses(outputs, self.val_loss)

        # 把预测和原始批数据交给评价器累计。
        self.evaluator.process(data_samples=outputs, data_batch=data_batch)
        # 将当前批次结果交给验证迭代结束 Hook。
        self.runner.call_hook(
            'after_val_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)


# 把测试循环注册到配置系统。
@LOOPS.register_module()
# 定义不更新参数、只计算最终测试指标的循环。
class TestLoop(BaseLoop):
    """遍历测试集并汇总最终评价指标。

    参数：
        runner：测试所依附的总控制器。
        dataloader：测试 DataLoader 或其配置字典。
        evaluator：评价器实例或构建配置。
        fp16：是否使用半精度执行测试前向计算。
    """

    def __init__(self,
                 runner,
                 dataloader: Union[DataLoader, Dict],
                 evaluator: Union[Evaluator, Dict, List],
                 fp16: bool = False):
        # 初始化循环基类并构造或保存测试 DataLoader。
        super().__init__(runner, dataloader)

        # 配置字典或列表需要由 Runner 构建成评价器。
        if isinstance(evaluator, dict) or isinstance(evaluator, list):
            self.evaluator = runner.build_evaluator(evaluator)  # type: ignore
        else:
            # 已经构造完成的评价器直接保存。
            self.evaluator = evaluator  # type: ignore
        # 数据集提供元信息时同步给评价器和可视化器。
        if hasattr(self.dataloader.dataset, 'metainfo'):
            # 评价器据此解释关键点和数据集定义。
            self.evaluator.dataset_meta = self.dataloader.dataset.metainfo
            # 可视化器据此绘制正确的关键点连接关系。
            self.runner.visualizer.dataset_meta = \
                self.dataloader.dataset.metainfo
        else:
            # 缺少元信息时输出警告，但测试流程仍可执行。
            print_log(
                f'Dataset {self.dataloader.dataset.__class__.__name__} has no '
                'metainfo. ``dataset_meta`` in evaluator, metric and '
                'visualizer will be None.',
                logger='current',
                level=logging.WARNING)
        # 保存测试前向是否开启半精度。
        self.fp16 = fp16
        # 为各测试损失建立历史缓冲区字典。
        self.test_loss: Dict[str, HistoryBuffer] = dict()

    def run(self) -> dict:
        """执行一次完整测试并返回指标字典。"""
        # 通知 Hook 测试阶段开始。
        self.runner.call_hook('before_test')
        # 通知 Hook 本轮测试开始。
        self.runner.call_hook('before_test_epoch')
        # 切换到推理模式。
        self.runner.model.eval()

        # 清空上一次测试留下的损失历史。
        self.test_loss.clear()
        # 逐批遍历测试 DataLoader。
        for idx, data_batch in enumerate(self.dataloader):
            # 对当前测试批次执行预测和指标收集。
            self.run_iter(idx, data_batch)

        # 根据全部预测计算数据集级测试指标。
        metrics = self.evaluator.evaluate(len(self.dataloader.dataset))

        # 模型若额外返回测试损失，则计算其全数据集均值。
        if self.test_loss:
            # 把历史缓冲区整理成普通浮点数字典。
            loss_dict = _parse_losses(self.test_loss, 'test')
            # 将测试损失并入最终指标。
            metrics.update(loss_dict)

        # 把最终测试指标交给 Hook。
        self.runner.call_hook('after_test_epoch', metrics=metrics)
        # 通知 Hook 测试阶段结束。
        self.runner.call_hook('after_test')
        # 返回最终测试指标。
        return metrics

    # 禁用自动微分，减少测试阶段显存和计算开销。
    @torch.no_grad()
    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """测试一个 mini-batch。"""
        # 在测试前向前触发计时等 Hook。
        self.runner.call_hook(
            'before_test_iter', batch_idx=idx, data_batch=data_batch)
        # 根据配置开启或关闭半精度自动类型转换。
        with autocast(enabled=self.fp16):
            # 执行数据预处理和 predict 模式前向。
            outputs = self.runner.model.test_step(data_batch)

        # 从预测列表末尾提取可选损失，并更新历史缓冲区。
        outputs, self.test_loss = _update_losses(outputs, self.test_loss)

        # 把预测和原始批数据交给评价器累计。
        self.evaluator.process(data_samples=outputs, data_batch=data_batch)
        # 将当前批次结果交给测试迭代结束 Hook。
        self.runner.call_hook(
            'after_test_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)


def _parse_losses(losses: Dict[str, HistoryBuffer],
                  stage: str) -> Dict[str, float]:
    """把验证或测试损失历史整理为均值字典。"""
    # 初始化所有名称含 loss 的项目之和。
    all_loss = 0
    # 初始化普通浮点数结果字典。
    loss_dict: Dict[str, float] = dict()

    # 逐项处理每一种损失的历史缓冲区。
    for loss_name, loss_value in losses.items():
        # 计算该项在全部验证或测试批次上的平均值。
        avg_loss = loss_value.mean()
        # 使用原损失名称保存平均值。
        loss_dict[loss_name] = avg_loss
        # 只有名称含 loss 的项目才计入阶段总损失。
        if 'loss' in loss_name:
            # 累加当前损失均值。
            all_loss += avg_loss

    # 按 val_loss 或 test_loss 名称保存阶段总损失。
    loss_dict[f'{stage}_loss'] = all_loss
    # 返回可直接并入评价指标的浮点数字典。
    return loss_dict


def _update_losses(outputs: list, losses: dict) -> Tuple[list, dict]:
    """从预测结果末尾提取可选损失并更新历史缓冲区。"""
    # 约定最后一个数据元素仅含 loss 键时，它是附加损失而非普通预测。
    if isinstance(outputs[-1],
                  BaseDataElement) and outputs[-1].keys() == ['loss']:
        # 取出该数据元素内部的损失字典。
        loss = outputs[-1].loss  # type: ignore
        # 从预测列表中移除附加损失元素，避免评价器把它当作样本预测。
        outputs = outputs[:-1]
    else:
        # 没有附加损失时使用空字典。
        loss = dict()

    # 逐项把当前批次损失写入对应历史缓冲区。
    for loss_name, loss_value in loss.items():
        # 首次遇到该损失名称时创建历史缓冲区。
        if loss_name not in losses:
            # 为该损失创建独立的滑动统计缓冲区。
            losses[loss_name] = HistoryBuffer()
        # 单张量损失转为 Python 数值后写入缓冲区。
        if isinstance(loss_value, torch.Tensor):
            # 使用 item() 取出标量并更新历史统计。
            losses[loss_name].update(loss_value.item())
        # 一项损失由多个张量组成时逐个记录。
        elif is_list_of(loss_value, torch.Tensor):
            # 遍历该损失包含的每个张量。
            for loss_value_i in loss_value:
                # 脱离计算图并把数值写入历史缓冲区。
                losses[loss_name].update(loss_value_i.item())
    # 返回纯预测列表和已经更新的损失缓冲区。
    return outputs, losses
