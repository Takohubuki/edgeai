"""
异步工具模块测试

运行方式:
    pytest tests/test_core/test_async_utils.py -v

提示：这些测试使用 pytest-asyncio，需要 pytest 自动检测 async 测试函数。
注意 asyncio.sleep 模拟异步操作的延迟。
"""

import asyncio
import pytest
from edgeai.core.async_utils import AsyncPipeline, RateLimiter


class TestAsyncPipeline:
    """测试 AsyncPipeline 的阶段串联和数据转换"""

    @pytest.mark.asyncio
    async def test_single_stage(self):
        """单个阶段的管道应该正确转换数据"""
        pipeline = AsyncPipeline()

        async def double(x):
            return x * 2

        pipeline.add_stage(double)
        results = await pipeline.run([1, 2, 3])
        assert results == [2, 4, 6]

    @pytest.mark.asyncio
    async def test_async_stage_with_sleep(self):
        """支持异步处理函数（含 await）"""
        pipeline = AsyncPipeline()

        async def delayed_increment(x):
            await asyncio.sleep(0.01)
            return x + 1

        pipeline.add_stage(delayed_increment)
        results = await pipeline.run([1, 2])
        assert results == [2, 3]

    @pytest.mark.asyncio
    async def test_chained_stages(self):
        """多个阶段应该按添加顺序依次处理每个数据项"""
        pipeline = AsyncPipeline()

        async def multiply_by_2(x):
            return x * 2

        async def add_10(x):
            return x + 10

        async def to_string(x):
            return str(x)

        pipeline.add_stage(multiply_by_2)
        pipeline.add_stage(add_10)
        pipeline.add_stage(to_string)

        results = await pipeline.run([1, 5])
        # 1*2+10=12 → "12", 5*2+10=20 → "20"
        assert results == ["12", "20"]

    @pytest.mark.asyncio
    async def test_empty_input(self):
        """空输入应该返回空列表"""
        pipeline = AsyncPipeline()

        async def double(x):
            return x * 2

        pipeline.add_stage(double)
        results = await pipeline.run([])
        assert results == []

    @pytest.mark.asyncio
    async def test_maintains_order(self):
        """输出结果应该保持输入顺序"""
        pipeline = AsyncPipeline()

        async def process(x):
            await asyncio.sleep(0.01 * (10 - x))  # 不同元素不同耗时
            return x * 10

        pipeline.add_stage(process)
        results = await pipeline.run([1, 2, 3, 4, 5])
        assert results == [10, 20, 30, 40, 50]


class TestRateLimiter:
    """测试 RateLimiter 的并发控制"""

    @pytest.mark.asyncio
    async def test_allows_up_to_max_concurrent(self):
        """应该允许多达 max_concurrent 个协程同时运行"""
        max_concurrent = 2
        limiter = RateLimiter(max_concurrent=max_concurrent)
        running = 0
        max_running = 0

        async def limited_task():
            nonlocal running, max_running
            async with limiter:
                running += 1
                max_running = max(max_running, running)
                await asyncio.sleep(0.05)
                running -= 1

        # 启动 5 个任务，但最多 2 个同时运行
        tasks = [limited_task() for _ in range(5)]
        await asyncio.gather(*tasks)

        assert max_running <= max_concurrent
        assert max_running > 1  # 确实使用了并发（而非全串行）

    @pytest.mark.asyncio
    async def test_sequential_with_limit_one(self):
        """max_concurrent=1 时应该完全串行执行"""
        limiter = RateLimiter(max_concurrent=1)
        running = 0
        max_running = 0

        async def sequential_task():
            nonlocal running, max_running
            async with limiter:
                running += 1
                max_running = max(max_running, running)
                await asyncio.sleep(0.02)
                running -= 1

        tasks = [sequential_task() for _ in range(3)]
        await asyncio.gather(*tasks)

        assert max_running == 1

    @pytest.mark.asyncio
    async def test_context_manager_releases_on_exception(self):
        """即使代码块中抛出异常，也应该正确释放信号量"""
        limiter = RateLimiter(max_concurrent=1)

        async def failing_task():
            async with limiter:
                raise ValueError("task failed")

        with pytest.raises(ValueError):
            await failing_task()

        # 验证信号量被释放：另一个任务可以获取它
        async def success_task():
            async with limiter:
                return "ok"

        result = await success_task()
        assert result == "ok"
