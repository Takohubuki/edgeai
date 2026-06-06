"""
装饰器模块

本模块实现了 AI 工程中常用的装饰器工具，用于：
- 自动重试失败的操作（如网络调用、模型加载）
- 测量函数执行时间（如推理延迟分析）
- 记录函数调用信息（如调试模型管线）

每个装饰器都是独立的——先阅读 docstring 和测试用例，
然后补全标记为 TODO 的核心逻辑。

提示：
- 使用 functools.wraps 保留被装饰函数的元数据
- 装饰器可以带参数（装饰器工厂模式）
- 考虑线程安全：多个线程同时调用被装饰函数时应该正确工作

参考资料：
- Python 官方文档: https://docs.python.org/3/library/functools.html
- Real Python 装饰器教程: https://realpython.com/primer-on-python-decorators/
"""

import functools
import time
import logging
from typing import Callable, Any, TypeVar, ParamSpec

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    自动重试装饰器（装饰器工厂）

    当被装饰函数抛出指定异常时，自动重试。
    每次重试之间等待指数递增的时间（指数退避）。

    Args:
        max_attempts: 最大尝试次数（含首次调用）
        delay: 首次重试前的等待时间（秒）
        backoff: 退避因子，每次重试将 delay 乘以该值
        exceptions: 需要重试的异常类型元组，默认捕获所有异常

    Returns:
        装饰后的函数，自动进行重试

    Example:
        >>> @retry(max_attempts=3, delay=0.1)
        ... def unstable_call():
        ...     # 可能因网络问题失败的 API 调用
        ...     return requests.get("https://api.example.com")

    实现提示：
        1. 使用 functools.wraps 保留原函数的 __name__ 和 __doc__
        2. 定义 decorator(func) 内部函数接收被装饰函数
        3. 在 decorator 中定义 wrapper(*args, **kwargs) 实现重试逻辑
        4. 使用 nonlocal 或闭包捕获 max_attempts, delay, backoff, exceptions
        5. 用循环 + try/except + time.sleep 实现指数退避
        6. 超过 max_attempts 后将最后一次异常重新抛出
        7. 使用 logger.warning 记录每次重试的异常信息

    参数：
        - max_attempts: 包含首次调用，所以实际重试次数 = max_attempts - 1
        - delay: 基础等待时间，每次重试后乘以 backoff
        - backoff: 退避乘数，设为 1.0 为固定间隔重试
        - exceptions: 只有这些异常类型会触发重试，其他异常直接抛出
    """
    # TODO: 实现装饰器工厂
    # 1. 定义 decorator(func) 内部函数
    # 2. 在 decorator 中定义 wrapper(*args, **kwargs) 实现重试逻辑
    # 3. wrapper 使用 nonlocal 或闭包访问 max_attempts, delay, backoff, exceptions
    # 4. 用循环 + try/except + time.sleep 实现指数退避
    # 5. 使用 @functools.wraps(func) 保留元数据
    # 6. 返回 wrapper
    raise NotImplementedError("TODO: 实现 retry 装饰器")


def timer(func: Callable[P, R]) -> Callable[P, R]:
    """
    计时装饰器

    测量并打印被装饰函数的执行时间。适用于：
    - 分析模型推理延迟
    - 对比不同优化策略的性能
    - 定位数据处理管道中的瓶颈

    Args:
        func: 需要计时的函数

    Returns:
        装饰后的函数，执行时会自动打印耗时

    Example:
        >>> @timer
        ... def inference(model, image):
        ...     return model(image)
        >>> result = inference(model, img)
        inference took 0.0234s

    实现提示：
        1. 使用 time.perf_counter() 获取高精度时间（优于 time.time()）
        2. 在调用 func 前后各获取一次时间点
        3. 计算时间差并用 logger.info 输出 "{func_name} took {elapsed:.4f}s"
        4. 不修改函数的返回值，直接返回 func 的返回值
        5. 使用 @functools.wraps(func) 保留元数据
    """
    # TODO: 实现计时装饰器
    # 1. 使用 @functools.wraps(func) 装饰 wrapper
    # 2. 在 wrapper 中：记录开始时间 → 调用 func → 记录结束时间 → 打印耗时
    # 3. 返回 func 的原始返回值
    raise NotImplementedError("TODO: 实现 timer 装饰器")


def profile(
    log_args: bool = False,
    log_return: bool = False,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    函数调用分析装饰器（装饰器工厂）

    记录函数的调用信息，可选择记录参数和返回值。
    适用于调试模型管道和验证数据流。

    Args:
        log_args: 是否记录调用参数（默认 False，避免日志过多）
        log_return: 是否记录返回值（默认 False，对大张量慎用）

    Returns:
        装饰后的函数

    Example:
        >>> @profile(log_args=True)
        ... def preprocess(image, size=(224, 224)):
        ...     return transform(image, size)

    实现提示：
        1. 使用 logger.info 或 logger.debug 记录信息
        2. 如果 log_args=True，将 *args 和 **kwargs 格式化为字符串记录
        3. 如果 log_return=True，将返回值格式化后记录
        4. 始终记录执行时间（使用 time.perf_counter()）
        5. 异常发生时也记录异常信息，然后重新抛出
        6. 使用 @functools.wraps(func) 保留原函数元数据
    """
    # TODO: 实现调用分析装饰器
    # 1. 定义 decorator(func)
    # 2. 在 wrapper 中：可选记录参数 → 调用 func → 可选记录返回值 → 始终记录耗时
    # 3. 使用 try/except/finally 确保异常情况下也记录信息
    # 4. 返回 wrapper
    raise NotImplementedError("TODO: 实现 profile 装饰器")
