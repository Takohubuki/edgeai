"""
异步编程工具模块

为后续阶段的推理管道和并发处理提供基础工具：
- AsyncPipeline: 异步数据处理管道（多阶段流水线）
- RateLimiter: 异步速率限制器（保护 API 调用或推理服务）

提示：
- 使用 asyncio.Semaphore 控制并发
- 使用 asyncio.Queue 在阶段之间传递数据
- 理解 await vs asyncio.create_task 的区别

参考资料：
- Python asyncio 文档: https://docs.python.org/3/library/asyncio.html
- Real Python asyncio 教程: https://realpython.com/async-io-python/
"""

import asyncio
from typing import (
    Any,
    Callable,
    Awaitable,
    TypeVar,
)

T = TypeVar("T")
U = TypeVar("U")


class AsyncPipeline:
    """
    异步数据处理管道

    将多个异步处理阶段串联起来，每个阶段消费上游数据并产生新数据。
    在 AI 推理场景中，典型的管道是：
        preprocess（图像缩放/归一化）→ inference（模型推理）→ postprocess（后处理）

    Example:
        >>> pipeline = AsyncPipeline()
        >>> pipeline.add_stage(lambda x: x * 2)
        >>> pipeline.add_stage(lambda x: x + 1)
        >>> results = await pipeline.run([1, 2, 3])
        >>> results
        [3, 5, 7]

    实现提示：
        1. stages 是一个列表，存储 (func) 元组
        2. stage 是 Callable[[Any], Awaitable[Any]] 类型的异步函数
        3. 如果传入同步函数，可以用 asyncio.to_thread 包装，
           但最简单的做法是假设所有 stage 都是 async 函数
        4. add_stage 将 stage 追加到内部列表，返回 self 以支持链式调用
        5. run() 方法：对每个 item，按顺序依次通过所有 stage
        6. 可选的并发优化：用 asyncio.gather 对多个 item 并行处理
           （注意：如果 stage 之间有状态依赖，不要并发）
    """

    def __init__(self) -> None:
        # TODO: 初始化 stages 列表
        raise NotImplementedError("TODO: 实现 AsyncPipeline.__init__")

    def add_stage(
        self, func: Callable[[Any], Awaitable[Any]]
    ) -> "AsyncPipeline":
        """
        添加一个处理阶段到管道末尾

        Args:
            func: 异步处理函数，接收上游数据并返回处理结果

        Returns:
            self（支持链式调用: pipeline.add_stage(a).add_stage(b)）

        Example:
            >>> pipeline.add_stage(async_preprocess).add_stage(async_inference)
        """
        # TODO: 实现 add_stage——将 func 追加到 stages 列表，返回 self
        raise NotImplementedError("TODO: 实现 AsyncPipeline.add_stage")

    async def run(self, items: list[Any]) -> list[Any]:
        """
        运行管道，处理所有输入数据

        Args:
            items: 输入数据列表（如待处理的图像路径列表）

        Returns:
            经过所有阶段处理后的结果列表，保持输入顺序

        实现提示：
            1. 对每个 item 依次应用所有 stage
            2. 可以使用列表推导式收集结果
            3. 对于同步辅助函数，使用 await 调用
            4. 可选：使用 asyncio.gather 并发处理多个 item 时用 asyncio.Semaphore 限流
        """
        # TODO: 实现 run 方法
        # 1. 对 items 中的每个元素，依次通过所有 stage
        # 2. 收集并返回结果列表
        raise NotImplementedError("TODO: 实现 AsyncPipeline.run")


class RateLimiter:
    """
    异步速率限制器

    使用信号量(semaphore)限制并发操作的数量。典型场景：
    - 限制同时运行的 GPU 推理请求数量（避免 OOM）
    - 控制对有限资源的并发访问
    - 模拟边缘设备的算力限制

    Example:
        >>> limiter = RateLimiter(max_concurrent=2)
        >>> async with limiter:
        ...     await run_inference(model, image)
        ...     # 最多 2 个协程同时执行此代码块

    实现提示：
        1. asyncio.Semaphore 已经实现了所需的限流逻辑
        2. 你只需要在 __aenter__ 中 await semaphore.acquire()
        3. 在 __aexit__ 中调用 semaphore.release()
        4. 注意：Semaphore 的 acquire 是协程，需要 await
    """

    def __init__(self, max_concurrent: int = 1) -> None:
        """
        Args:
            max_concurrent: 最大并发数。设为 1 时相当于串行执行
        """
        # TODO: 创建 asyncio.Semaphore(max_concurrent)
        raise NotImplementedError("TODO: 实现 RateLimiter.__init__")

    async def __aenter__(self) -> "RateLimiter":
        """进入上下文时获取信号量许可"""
        # TODO: await self._semaphore.acquire()
        raise NotImplementedError("TODO: 实现 RateLimiter.__aenter__")

    async def __aexit__(self, *args: Any) -> None:
        """退出上下文时释放信号量许可"""
        # TODO: self._semaphore.release()
        raise NotImplementedError("TODO: 实现 RateLimiter.__aexit__")
