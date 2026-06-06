"""
阶段1: Python 进阶核心工具

本阶段覆盖装饰器、元类、异步编程和性能分析，
为后续阶段的 AI 工程化打下坚实的 Python 语言基础。

提示：所有模块都采用「骨架+TODO」模式——你需要根据 docstring 和测试用例完成实现。

快速验证：
    pytest tests/test_core/ -v
"""

from edgeai.core.decorators import retry, timer, profile
from edgeai.core.metaclasses import ModelRegistry, Singleton
from edgeai.core.async_utils import AsyncPipeline, RateLimiter
from edgeai.core.profiling import Profiler

__all__ = [
    "retry",
    "timer",
    "profile",
    "ModelRegistry",
    "Singleton",
    "AsyncPipeline",
    "RateLimiter",
    "Profiler",
]
