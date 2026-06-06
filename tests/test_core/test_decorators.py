"""
装饰器模块测试

运行方式:
    pytest tests/test_core/test_decorators.py -v

提示：先阅读测试用例理解预期行为，再实现对应的装饰器。
每个测试类对应一个装饰器，测试方法名描述了验证的具体行为。
"""

import time
import pytest
from edgeai.core.decorators import retry, timer, profile


class TestRetry:
    """测试 retry 装饰器的重试逻辑、异常处理和元数据保留"""

    def test_retry_success_on_first_attempt(self):
        """函数第一次就成功时应该正常返回，不重试"""
        call_count = 0

        @retry(max_attempts=3, delay=0.01)
        def succeed_first_time():
            nonlocal call_count
            call_count += 1
            return "success"

        result = succeed_first_time()
        assert result == "success"
        assert call_count == 1  # 只调用了一次

    def test_retry_success_after_failures(self):
        """函数失败几次后成功，应该重试并最终返回正确结果"""
        call_count = 0

        @retry(max_attempts=5, delay=0.01, backoff=1.0)
        def succeed_after_three():
            nonlocal call_count
            call_count += 1
            if call_count < 4:
                raise ValueError("temporary error")
            return "finally"

        result = succeed_after_three()
        assert result == "finally"
        assert call_count == 4  # 3次失败 + 1次成功

    def test_retry_exhausted_raises(self):
        """超过最大重试次数后，应该抛出最后一次的异常"""
        @retry(max_attempts=2, delay=0.01)
        def always_fails():
            raise RuntimeError("persistent error")

        with pytest.raises(RuntimeError, match="persistent error"):
            always_fails()

    def test_retry_does_not_catch_unlisted_exception(self):
        """不在 exceptions 参数中的异常不应该被捕获重试"""
        @retry(max_attempts=3, delay=0.01, exceptions=(ValueError,))
        def raises_type_error():
            raise TypeError("not caught")

        with pytest.raises(TypeError):
            raises_type_error()

    def test_retry_preserves_function_metadata(self):
        """装饰后函数名和 docstring 应该保持不变"""
        @retry(max_attempts=2)
        def my_function():
            """This is my function."""
            return 42

        assert my_function.__name__ == "my_function"
        assert "This is my function" in (my_function.__doc__ or "")


class TestTimer:
    """测试 timer 装饰器的计时和返回值"""

    def test_timer_returns_correct_value(self):
        """计时装饰器不应该修改函数的返回值"""
        @timer
        def add(a, b):
            return a + b

        result = add(3, 4)
        assert result == 7

    def test_timer_preserves_metadata(self):
        """计时装饰器应该保留原函数名"""
        @timer
        def slow_function():
            """A slow function."""
            time.sleep(0.01)
            return True

        assert slow_function.__name__ == "slow_function"
        assert slow_function() is True


class TestProfile:
    """测试 profile 装饰器的日志记录和异常处理"""

    def test_profile_basic(self):
        """profile 装饰器应该正常返回函数结果"""
        @profile()
        def identity(x):
            return x

        result = identity(42)
        assert result == 42

    def test_profile_with_args_logging(self):
        """log_args=True 时应该记录参数（不抛异常即可验证）"""
        @profile(log_args=True)
        def preprocess(data, scale=1.0):
            return [x * scale for x in data]

        result = preprocess([1, 2, 3], scale=2.0)
        assert result == [2.0, 4.0, 6.0]

    def test_profile_preserves_exception(self):
        """函数抛异常时，profile 应该重新抛出该异常"""
        @profile()
        def will_fail():
            raise ValueError("expected error")

        with pytest.raises(ValueError, match="expected error"):
            will_fail()
