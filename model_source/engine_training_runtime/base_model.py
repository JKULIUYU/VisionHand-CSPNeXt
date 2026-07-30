"""MMEngine 正式 BaseModel 源码阅读副本。

这个文件负责把“一个 mini-batch 的数据”送入模型，并把模型返回的各项损失
交给优化器包装器。它本身不定义 CSPNeXt、RTMCCHead 或 KL 损失，而是训练
框架中连接数据预处理、前向传播、损失汇总和参数更新的总入口。

注意：项目实际运行时导入的是虚拟环境中的 MMEngine。本文件是完全同版本的
源码阅读副本，新增中文注释不改变上游代码的计算行为。
"""

# 导入抽象方法装饰器，要求具体模型必须实现 forward。
from abc import abstractmethod
# 导入有序字典，保证训练日志中的指标顺序稳定。
from collections import OrderedDict
# 导入类型标注，明确各接口允许的数据结构。
from typing import Dict, Optional, Tuple, Union

# 导入 PyTorch 张量与设备相关接口。
import torch
# 导入神经网络模块基类。
import torch.nn as nn

# 导入优化器包装器类型，训练步骤会通过它触发反向传播。
from mmengine.optim import OptimWrapper
# 导入模型注册表，用配置字典构造数据预处理器。
from mmengine.registry import MODELS
# 导入列表类型检查工具，用于识别由多个张量组成的损失。
from mmengine.utils import is_list_of
# 导入带权重初始化能力的模型基类。
from ..base_module import BaseModule
# 导入数据预处理器基类，用于同步模型与预处理器的设备。
from .data_preprocessor import BaseDataPreprocessor


# 定义所有 MMEngine 算法模型共享的训练接口。
class BaseModel(BaseModule):
    """所有算法模型的公共基类。

    BaseModel 提供权重初始化、批数据预处理、损失汇总和参数更新等公共逻辑。
    RTMPose 的 TopdownPoseEstimator 最终会沿继承关系使用这里的
    :meth:`train_step`。子类主要实现 ``forward``，并根据 ``mode`` 决定返回
    原始张量、预测结果或损失字典。

    参数：
        data_preprocessor：数据预处理器实例或用于构造它的配置字典。
        init_cfg：模型权重的初始化配置。

    成员：
        data_preprocessor：把 DataLoader 输出整理为 forward 可接收格式的模块。
        init_cfg：由 BaseModule 保存的权重初始化配置。
    """

    def __init__(self,
                 data_preprocessor: Optional[Union[dict, nn.Module]] = None,
                 init_cfg: Optional[dict] = None):
        # 先初始化 BaseModule，保存权重初始化配置等公共状态。
        super().__init__(init_cfg)

        # 没有显式配置时，使用 MMEngine 最基础的数据预处理器。
        if data_preprocessor is None:
            # 用注册表配置形式表示默认数据预处理器。
            data_preprocessor = dict(type='BaseDataPreprocessor')

        # 调用者也可以直接传入一个已经构造完成的 nn.Module。
        if isinstance(data_preprocessor, nn.Module):
            # 直接保存外部创建的预处理模块，不重复构建。
            self.data_preprocessor = data_preprocessor

        # 配置字典则通过注册表创建对应的数据预处理器。
        elif isinstance(data_preprocessor, dict):
            # 根据配置中的 type 和参数实例化预处理器。
            self.data_preprocessor = MODELS.build(data_preprocessor)

        # 其他类型无法被框架识别，立即报错，避免训练到中途才失败。
        else:
            # 报告实际输入类型，方便定位错误配置。
            raise TypeError('data_preprocessor should be a `dict` or '
                            f'`nn.Module` instance, but got '
                            f'{type(data_preprocessor)}')

    def train_step(self, data: Union[dict, tuple, list],
                   optim_wrapper: OptimWrapper) -> Dict[str, torch.Tensor]:
        """执行一个 mini-batch 的完整训练步骤。

        若姿态模型没有覆盖这个方法，EpochBasedTrainLoop 的每次 ``run_iter``
        都会调用它。调用顺序如下：

        1. 数据预处理器整理图像和 PoseDataSample 标签；
        2. 以 ``mode='loss'`` 执行模型前向传播；
        3. 将 ``loss_kpt`` 等损失项汇总成一个标量总损失；
        4. OptimWrapper 执行反向传播和优化器更新。

        参数：
            data：DataLoader 产生的一个批次。
            optim_wrapper：负责反向传播和参数更新的优化器包装器。

        返回：
            用于日志记录的损失与评价指标字典。
        """
        # 进入优化器提供的计算上下文。使用混合精度训练时，这里会启用
        # autocast；普通 FP32 训练时，这个上下文基本不改变计算。
        with optim_wrapper.optim_context(self):
            # 第二个参数 True 表示当前处于训练模式。预处理器会把图像和标签
            # 搬到模型所在设备，并执行归一化、补边和批增强等操作。
            data = self.data_preprocessor(data, True)

            # _run_forward 会从 data 中拆出 inputs 和 data_samples，再调用：
            # self(inputs, data_samples, mode='loss')。
            # 对 RTMPose 而言，最终进入 TopdownPoseEstimator.loss()，
            # 返回形如 {'loss_kpt': Tensor, 'acc_pose': Tensor} 的字典。
            losses = self._run_forward(data, mode='loss')  # type: ignore

        # 把多个损失项变成一个可求导的标量 parsed_losses；log_vars 则保留
        # 各项数值供训练日志显示。准确率等指标不会被加进总损失。
        parsed_losses, log_vars = self.parse_losses(losses)  # type: ignore

        # 这里把总损失交给 OptimWrapper。其内部顺序是：
        # backward() -> 可选梯度裁剪 -> optimizer.step() -> zero_grad()。
        # 真正调用 PyTorch loss.backward() 的位置在 optimizer_wrapper.py。
        optim_wrapper.update_params(parsed_losses)

        # Runner 使用该字典记录 loss、loss_kpt、acc_pose 等训练指标。
        return log_vars

    def val_step(self, data: Union[tuple, dict, list]) -> list:
        """对一个验证批次执行预处理和预测。

        参数：
            data：验证 DataLoader 产生的一个批次。

        返回：
            交给验证评价器的预测结果列表。
        """
        # False 表示验证模式，不执行训练专用的批增强。
        data = self.data_preprocessor(data, False)

        # predict 模式返回关键点坐标、置信度等预测结果，不计算梯度损失。
        return self._run_forward(data, mode='predict')  # type: ignore

    def test_step(self, data: Union[dict, tuple, list]) -> list:
        """对一个测试批次执行与验证阶段相同的预测流程。

        参数：
            data：测试 DataLoader 产生的一个批次。

        返回：
            交给测试评价器的预测结果列表。
        """
        # 测试模式关闭训练增强，并将张量移动到模型所在设备。
        data = self.data_preprocessor(data, False)
        # 以 predict 模式调用模型，返回可计算测试指标的姿态结果。
        return self._run_forward(data, mode='predict')  # type: ignore

    def parse_losses(
        self, losses: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """把模型返回的损失字典整理成总损失和日志字典。

        参数：
            losses：模型损失模式输出的原始字典。

        返回：
            第一个元素是用于反向传播的总损失，第二个元素是日志指标字典。
        """
        # 临时保存 [名称, 标量张量]。此时仍保留计算图，不能调用 .item()。
        log_vars = []

        # 模型可能同时返回损失和评价指标，例如：
        # {'loss_kpt': Tensor, 'acc_pose': Tensor}。
        for loss_name, loss_value in losses.items():
            # 单个张量可能仍含 batch 维，因此求均值得到标量。
            if isinstance(loss_value, torch.Tensor):
                # 保存损失名称及其批次均值，并保留反向传播计算图。
                log_vars.append([loss_name, loss_value.mean()])

            # 某些任务的一项损失由多个张量构成：先分别求均值，再相加。
            elif is_list_of(loss_value, torch.Tensor):
                # 将同名的多个损失分量合并为一个标量日志项。
                log_vars.append(
                    [loss_name,
                     sum(_loss.mean() for _loss in loss_value)])

            # 不接受数字、字符串等无法追踪梯度的类型。
            else:
                # 明确拒绝无法按张量规则归约的损失类型。
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        # MMEngine 的约定是：名称中含有字符串“loss”的项才参与反向传播。
        # 因而 loss_kpt 会计入，acc_pose 不会计入。
        # 相加操作不会切断计算图，总损失仍能沿各分支反向传播。
        loss = sum(value for key, value in log_vars if 'loss' in key)

        # 把汇总后的总损失放在日志字典第一项，名称统一为 loss。
        log_vars.insert(0, ['loss', loss])

        # OrderedDict 保留稳定显示顺序，便于日志和可视化工具读取。
        log_vars = OrderedDict(log_vars)  # type: ignore

        # 第一个返回值交给 OptimWrapper.backward()；
        # 第二个返回值仅用于记录和显示训练状态。
        return loss, log_vars  # type: ignore

    def to(self, *args, **kwargs) -> nn.Module:
        """迁移模型时同步迁移数据预处理器记录的设备。"""

        # 检查位置参数中是否使用了尚未被 PyTorch 统一解析的 NPU 名称。
        if args and isinstance(args[0], str) and 'npu' in args[0]:
            # 延迟导入 NPU 扩展，避免普通 CPU、CUDA 环境产生额外依赖。
            import torch_npu
            # 将通用 npu 名称替换为当前 torch_npu 实际注册的设备名称。
            args = tuple([
                list(args)[0].replace(
                    'npu', torch_npu.npu.native_device if hasattr(
                        torch_npu.npu, 'native_device') else 'privateuseone')
            ])
        # 检查关键字参数中的 device 是否指向 NPU。
        if kwargs and 'npu' in str(kwargs.get('device', '')):
            # 仅在确实使用 NPU 时导入对应扩展。
            import torch_npu
            # 把关键字设备名转换成 PyTorch 能识别的底层名称。
            kwargs['device'] = kwargs['device'].replace(
                'npu', torch_npu.npu.native_device if hasattr(
                    torch_npu.npu, 'native_device') else 'privateuseone')

        # 复用 PyTorch 内部解析器，从 to 的多种调用形式中提取目标设备。
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        # 只有明确给出设备时才更新数据预处理器的设备记录。
        if device is not None:
            # 递归把目标设备写入所有 BaseDataPreprocessor 实例。
            self._set_device(torch.device(device))
        # 调用 nn.Module.to 真正迁移参数和缓冲区。
        return super().to(*args, **kwargs)

    def cuda(
        self,
        device: Optional[Union[int, str, torch.device]] = None,
    ) -> nn.Module:
        """把模型和数据预处理器共同迁移到 CUDA 设备。"""
        # 未给出完整设备对象时，根据编号构造 CUDA 设备。
        if device is None or isinstance(device, int):
            # 把空值或显卡编号转换成标准 torch.device。
            device = torch.device('cuda', index=device)
        # 先更新预处理器，保证后续输入会被送到同一块显卡。
        self._set_device(torch.device(device))
        # 再调用父类方法迁移模型参数和缓冲区。
        return super().cuda(device)

    def musa(
        self,
        device: Optional[Union[int, str, torch.device]] = None,
    ) -> nn.Module:
        """把模型和数据预处理器共同迁移到 MUSA 设备。"""
        # 未给出完整设备对象时，根据编号构造 MUSA 设备。
        if device is None or isinstance(device, int):
            # 把空值或设备编号转换成标准 MUSA 设备对象。
            device = torch.device('musa', index=device)
        # 更新预处理器使用的输入设备。
        self._set_device(torch.device(device))
        # 迁移模型本身。
        return super().musa(device)

    def mlu(
        self,
        device: Union[int, str, torch.device, None] = None,
    ) -> nn.Module:
        """把模型和数据预处理器共同迁移到当前 MLU 设备。"""
        # 读取当前 MLU 编号并构造设备对象。
        device = torch.device('mlu', torch.mlu.current_device())
        # 更新预处理器使用的输入设备。
        self._set_device(device)
        # 迁移模型本身。
        return super().mlu()

    def npu(
        self,
        device: Union[int, str, torch.device, None] = None,
    ) -> nn.Module:
        """把模型和数据预处理器共同迁移到当前 NPU 设备。"""
        # Ascend 910 单进程使用当前默认 NPU，因此直接读取当前设备编号。
        device = torch.npu.current_device()
        # 更新预处理器使用的输入设备。
        self._set_device(device)
        # 迁移模型本身。
        return super().npu()

    def cpu(self, *args, **kwargs) -> nn.Module:
        """把模型和数据预处理器共同迁移到 CPU。"""
        # 先让预处理器把后续输入放到 CPU。
        self._set_device(torch.device('cpu'))
        # 再迁移模型参数和缓冲区。
        return super().cpu()

    def _set_device(self, device: torch.device) -> None:
        """递归更新模型内部所有数据预处理器的目标设备。"""

        # 定义供 Module.apply 递归调用的局部函数。
        def apply_fn(module):
            # 非数据预处理器模块不需要修改，直接跳过。
            if not isinstance(module, BaseDataPreprocessor):
                # 结束当前子模块的处理并交回 Module.apply。
                return
            # 目标设备有效时写入预处理器的内部设备字段。
            if device is not None:
                # 记录后续输入张量应迁移到的目标设备。
                module._device = device

        # 遍历当前模型及所有子模块并执行设备同步函数。
        self.apply(apply_fn)

    @abstractmethod
    def forward(self,
                inputs: torch.Tensor,
                data_samples: Optional[list] = None,
                mode: str = 'tensor') -> Union[Dict[str, torch.Tensor], list]:
        """定义具体模型必须实现的统一前向接口。

        inputs 是预处理后的批图像，data_samples 保存标签或样本元数据。
        loss 模式返回训练损失，predict 模式返回评价结果，tensor 模式返回原始
        网络张量。分布式训练仍会经由该接口建立计算图并同步梯度。
        """

    def _run_forward(self, data: Union[dict, tuple, list],
                     mode: str) -> Union[Dict[str, torch.Tensor], list]:
        """按批数据的容器类型解包参数并调用 forward。"""
        # 字典批数据按关键字展开，典型键为 inputs 和 data_samples。
        if isinstance(data, dict):
            # 将字典键值作为 forward 的命名参数传入。
            results = self(**data, mode=mode)
        # 列表或元组批数据按位置参数展开。
        elif isinstance(data, (list, tuple)):
            # 将序列元素作为 forward 的位置参数传入。
            results = self(*data, mode=mode)
        # 其他容器无法与统一 forward 接口对应，立即终止。
        else:
            # 输出预处理器实际返回的错误容器类型。
            raise TypeError('Output of `data_preprocessor` should be '
                            f'list, tuple or dict, but got {type(data)}')
        # 返回当前模式产生的损失字典、预测列表或原始张量。
        return results
