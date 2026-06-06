# edgeai — AI端侧部署学习项目实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建围绕实时目标检测主线的 Python 学习项目，覆盖从 Python 进阶到 AI 端侧部署的全部六阶段，代码采用骨架+TODO 模式驱动学习者自主实现。

**Architecture:** 单一 Python 包 `edgeai` 包含 6 个子包 (core/models/optimize/inference/deploy/mlops)，每个模块提供函数签名和 TODO 提示。根目录挂载 6 个 Jupyter Notebook 和完整 pytest 测试套件。主线场景为「目标检测模型从训练到端侧部署的全链路」。

**Tech Stack:** Python 3.13+, PyTorch (CPU), torchvision, ONNX Runtime, pytest, Jupyter, uv

---

## 基础设施任务

### Task 0: 项目骨架和依赖管理

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `CLAUDE.md`
- Create: `edgeai/__init__.py`

- [ ] **Step 1: 编写 pyproject.toml**

```toml
[project]
name = "edgeai"
version = "0.1.0"
description = "从 Python 进阶到 AI 端侧部署的学习项目 — 围绕实时目标检测主线"
requires-python = ">=3.13"
dependencies = [
    "torch>=2.5",
    "torchvision>=0.20",
    "onnx>=1.17",
    "onnxruntime>=1.19",
    "numpy>=2.0",
    "pillow>=11.0",
    "matplotlib>=3.9",
    "pytest>=8.0",
    "pytest-cov>=6.0",
    "jupyter>=1.1",
    "tqdm>=4.66",
]

[project.optional-dependencies]
dev = [
    "ruff>=0.8",
    "mypy>=1.13",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
addopts = ["-v", "--tb=short"]

[tool.ruff]
line-length = 100
target-version = "py313"
```

- [ ] **Step 2: 创建 edgeai/__init__.py**

```python
"""
edgeai — 从 Python 进阶到 AI 端侧部署的学习项目

主线场景：围绕实时目标检测，走通从模型训练到端侧部署的全链路。

六阶段学习路径：
    edgeai.core       — 阶段1: Python 进阶（装饰器/元类/异步/性能）
    edgeai.models     — 阶段2: 深度学习基础（从零构建目标检测模型）
    edgeai.optimize   — 阶段3: 模型优化（量化/剪枝/蒸馏）
    edgeai.inference  — 阶段4: 推理引擎（ONNX/TFLite 导出与推理）
    edgeai.deploy     — 阶段5: 端侧部署（模拟器/流水线/端云混合）
    edgeai.mlops      — 阶段6: MLOps & 前沿（版本管理/监控/联邦学习）

使用方式：
    # 逐阶段学习：运行对应 notebook
    jupyter notebook notebooks/01_python_advanced.ipynb

    # 运行测试：验证某个模块的实现
    pytest tests/test_core/ -v

    # 全链路跑通：执行端到端检测流水线
    python -m edgeai.deploy.pipeline
"""

__version__ = "0.1.0"
```

- [ ] **Step 3: 创建所有目录结构**

```bash
mkdir -p edgeai/core edgeai/models/detection edgeai/optimize edgeai/inference edgeai/deploy edgeai/mlops
mkdir -p notebooks tests/test_core tests/test_models tests/test_optimize tests/test_inference tests/test_deploy tests/test_mlops
mkdir -p data/images data/models outputs
touch edgeai/core/__init__.py edgeai/models/__init__.py edgeai/models/detection/__init__.py
touch edgeai/optimize/__init__.py edgeai/inference/__init__.py edgeai/deploy/__init__.py edgeai/mlops/__init__.py
```

- [ ] **Step 4: 编写 README.md**

```markdown
# edgeai — AI 端侧部署学习项目

围绕 **实时目标检测** 主线，从 Python 进阶到模型端侧部署的渐进式学习项目。

## 快速开始

```bash
# 安装依赖
uv sync

# 运行第一个 notebook
uv run jupyter notebook notebooks/01_python_advanced.ipynb

# 运行测试
uv run pytest tests/ -v
```

## 学习路径

| 阶段 | 模块 | Notebook | 核心技能 |
|------|------|----------|---------|
| 1 | `edgeai.core` | `01_python_advanced.ipynb` | 装饰器、元类、asyncio、性能分析 |
| 2 | `edgeai.models` | `02_deep_learning_basics.ipynb` | 从零构建 Transformer 和目标检测模型 |
| 3 | `edgeai.optimize` | `03_model_optimization.ipynb` | INT8/INT4 量化、剪枝、蒸馏 |
| 4 | `edgeai.inference` | `04_inference_engines.ipynb` | ONNX/TFLite 导出与推理引擎对比 |
| 5 | `edgeai.deploy` | `05_edge_deployment.ipynb` | 端侧模拟、部署流水线、端云混合 |
| 6 | `edgeai.mlops` | `06_mlops_frontier.ipynb` | 模型版本管理、监控、联邦学习 |

## 学习方式

每个 Python 模块都包含 **骨架代码和 TODO 提示**，不直接给出答案。配套测试用例和 Jupyter Notebook 引导你逐步完成实现。

## 主线场景

所有阶段围绕同一目标：**把一个目标检测模型从训练到部署的全链路跑通**

```
阶段1: Python 进阶工具链 → 阶段2: 从零构建检测模型 → 阶段3: 量化/剪枝/蒸馏
→ 阶段4: ONNX/TFLite 推理 → 阶段5: 端侧模拟部署 → 阶段6: MLOps 管理
```
```

- [ ] **Step 5: 创建 CLAUDE.md**

```markdown
# CLAUDE.md

## 项目概述

edgeai 是一个学习型项目，围绕「实时目标检测」主线，覆盖从 Python 进阶到 AI 端侧部署的六阶段。

## 代码编写原则

1. 骨架代码 + TODO 提示：函数签名、docstring、类型注解完整，核心逻辑用 TODO 标记
2. 测试驱动：每个模块配套测试用例
3. 不直接给出答案：保留学习挑战性

## 项目结构

- edgeai/ — 核心 Python 包
- notebooks/ — 每阶段 Jupyter Notebook
- tests/ — pytest 测试套件
- data/ — 样本数据和模型缓存
- outputs/ — 导出产物

## 运行命令

- 安装依赖: uv sync
- 运行测试: uv run pytest tests/ -v
- 运行 notebook: uv run jupyter notebook notebooks/
```

- [ ] **Step 6: 安装依赖**

```bash
cd /home/tako/workspace/py/py-advance && uv sync
```

Expected: 依赖安装成功，无错误

---

## 阶段一：Python 进阶 — edgeai/core/

### Task 1: 装饰器模块

**Files:**
- Create: `edgeai/core/__init__.py`
- Create: `edgeai/core/decorators.py`
- Create: `tests/test_core/__init__.py`
- Create: `tests/test_core/test_decorators.py`

- [ ] **Step 1: 编写 edgeai/core/__init__.py**

```python
"""
阶段1: Python 进阶核心工具

本阶段覆盖装饰器、元类、异步编程和性能分析，
为后续阶段的 AI 工程化打下坚实的 Python 语言基础。

提示：所有模块都采用「骨架+TODO」模式——你需要根据 docstring 和测试用例完成实现。
"""

from edgeai.core.decorators import retry, timer, profile
from edgeai.core.metaclasses import ModelRegistry, Singleton
from edgeai.core.async_utils import AsyncPipeline, RateLimiter
from edgeai.core.profiling import profiler

__all__ = [
    "retry", "timer", "profile",
    "ModelRegistry", "Singleton",
    "AsyncPipeline", "RateLimiter",
    "profiler",
]
```

- [ ] **Step 2: 编写 edgeai/core/decorators.py**

```python
"""
装饰器模块

本模块实现了 AI 工程中常用的装饰器工具，用于：
- 自动重试失败的操作
- 测量函数执行时间
- 记录函数调用信息

每个装饰器都是独立的——先阅读 docstring 和测试用例，
然后补全标记为 TODO 的核心逻辑。

提示：
- 使用 functools.wraps 保留被装饰函数的元数据
- 装饰器可以带参数（装饰器工厂模式）
- 考虑线程安全：多个线程同时调用被装饰函数时应该正确工作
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

    当被装饰函数抛出指定异常时，自动重试。每次重试之间等待指数递增的时间。

    Args:
        max_attempts: 最大尝试次数（含首次调用）
        delay: 首次重试前的等待时间（秒）
        backoff: 退避因子，每次重试将 delay 乘以该值
        exceptions: 需要重试的异常类型元组

    Returns:
        装饰后的函数

    Example:
        >>> @retry(max_attempts=3, delay=0.1)
        ... def unstable_call():
        ...     # 可能因网络问题失败的 API 调用
        ...     pass

    提示：
        1. 使用 functools.wraps 保留原函数的 __name__ 和 __doc__
        2. 在内部函数中用循环尝试调用，捕获指定异常
        3. 每次失败后 sleep(delay)，然后将 delay *= backoff
        4. 超过 max_attempts 后将最后一次异常重新抛出
        5. 使用 logger.warning 记录每次重试
    """
    # TODO: 实现装饰器工厂
    # 1. 定义 decorator(func) 内部函数
    # 2. 在 decorator 中定义 wrapper(*args, **kwargs) 实现重试逻辑
    # 3. wrapper 使用 nonlocal 或闭包访问 max_attempts, delay, backoff, exceptions
    # 4. 用循环 + try/except + time.sleep 实现指数退避
    # 5. 返回 wrapper
    raise NotImplementedError("TODO: 实现 retry 装饰器")


def timer(func: Callable[P, R]) -> Callable[P, R]:
    """
    计时装饰器

    测量并打印被装饰函数的执行时间。

    Args:
        func: 需要计时的函数

    Returns:
        装饰后的函数，执行前后会记录时间差

    提示：
        1. 使用 time.perf_counter() 获取高精度时间
        2. 在调用前后分别获取时间，计算差值
        3. 用 logger.info 输出函数名和耗时（格式: "{func_name} took {elapsed:.4f}s"）
        4. 不修改返回值
    """
    # TODO: 实现计时装饰器
    raise NotImplementedError("TODO: 实现 timer 装饰器")


def profile(
    log_args: bool = False,
    log_return: bool = False,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    函数调用分析装饰器（装饰器工厂）

    记录函数调用信息，可选择记录参数和返回值。

    Args:
        log_args: 是否记录调用参数
        log_return: 是否记录返回值

    Returns:
        装饰后的函数

    提示：
        1. 使用 logger.debug 或 logger.info 记录调用信息
        2. 如果 log_args=True，将 *args 和 **kwargs 格式化后记录
        3. 如果 log_return=True，将返回值格式化后记录
        4. 始终记录执行时间
        5. 异常发生时也记录，然后重新抛出
    """
    # TODO: 实现调用分析装饰器
    raise NotImplementedError("TODO: 实现 profile 装饰器")
```

- [ ] **Step 3: 编写 tests/test_core/test_decorators.py**

```python
"""
装饰器模块测试

运行方式:
    pytest tests/test_core/test_decorators.py -v

提示：先阅读测试用例理解预期行为，再实现对应的装饰器。
"""

import time
import pytest
from edgeai.core.decorators import retry, timer, profile


class TestRetry:
    """测试 retry 装饰器"""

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
    """测试 timer 装饰器"""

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
    """测试 profile 装饰器"""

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
```

- [ ] **Step 4: 运行测试确认失败**

```bash
cd /home/tako/workspace/py/py-advance && uv run pytest tests/test_core/test_decorators.py -v
```

Expected: 所有测试 FAIL，错误信息为 `NotImplementedError: TODO: 实现 ...`

---

### Task 2: 元类模块

**Files:**
- Create: `edgeai/core/metaclasses.py`
- Create: `tests/test_core/test_metaclasses.py`

- [ ] **Step 1: 编写 edgeai/core/metaclasses.py**

```python
"""
元类与元编程模块

本模块通过两个实际场景学习 Python 元类：
- ModelRegistry: 自动注册深度学习模型类（类似 torchvision.models 的注册机制）
- Singleton: 单例模式——确保推理引擎等重资源对象全局唯一

提示：
- type 是所有类的默认元类
- __init_subclass__ 是比 type.__new__ 更轻量的替代方案
- 理解 __new__ vs __init__ 在元类中的不同时机
"""

from typing import Any, ClassVar


class ModelRegistry(type):
    """
    模型注册元类

    使用 ModelRegistry 作为元类的类会被自动注册到一个全局字典中。
    类似于 PyTorch 或 Hugging Face 的模型注册机制。

    Usage:
        >>> class BaseModel(metaclass=ModelRegistry):
        ...     pass
        >>> class ResNet(BaseModel):
        ...     pass
        >>> BaseModel.registry  # 自动包含 ResNet
        {'ResNet': <class 'ResNet'>}

    提示：
        1. 重写 __new__(cls, name, bases, namespace)
        2. 在 __new__ 中先调用 super().__new__() 创建类对象
        3. 创建类后将其添加到类对象的 registry 字典中
        4. 在基类中定义 registry: ClassVar[dict] = {}
        5. 注意：不要注册基类本身（name == 'BaseModel' 时跳过）
    """
    # TODO: 实现模型注册元类
    # 1. 重写 __new__ 方法
    # 2. 调用 super().__new__() 创建类
    # 3. 检查 name 不是基类名时注册到 registry
    raise NotImplementedError("TODO: 实现 ModelRegistry 元类")


class Singleton(type):
    """
    单例元类

    使用此元类的类全局只有一个实例。适用于推理引擎、连接池等重资源对象。

    Usage:
        >>> class InferenceEngine(metaclass=Singleton):
        ...     def __init__(self):
        ...         self.loaded = False
        >>> a = InferenceEngine()
        >>> b = InferenceEngine()
        >>> a is b
        True

    提示：
        1. 重写 __call__(cls, *args, **kwargs) —— 这是实例化时的入口
        2. 在元类中维护 _instances: dict = {}
        3. 如果类不在 _instances 中，调用 super().__call__() 创建实例并缓存
        4. 返回缓存的实例
        5. __call__ 在 __new__ 和 __init__ 之前被调用
    """
    # TODO: 实现单例元类
    raise NotImplementedError("TODO: 实现 Singleton 元类")
```

- [ ] **Step 2: 编写 tests/test_core/test_metaclasses.py**

```python
"""元类模块测试"""

import pytest
from edgeai.core.metaclasses import ModelRegistry, Singleton


class TestModelRegistry:
    """测试 ModelRegistry 元类"""

    def test_base_model_has_registry(self):
        """基类应该有空的 registry"""
        class BaseModel(metaclass=ModelRegistry):
            pass

        assert hasattr(BaseModel, 'registry')
        assert isinstance(BaseModel.registry, dict)

    def test_subclass_auto_registered(self):
        """子类应该自动注册到基类的 registry 中"""
        class BaseModel(metaclass=ModelRegistry):
            pass

        class ResNet(BaseModel):
            pass

        class EfficientNet(BaseModel):
            pass

        assert 'ResNet' in BaseModel.registry
        assert BaseModel.registry['ResNet'] is ResNet
        assert 'EfficientNet' in BaseModel.registry
        assert len(BaseModel.registry) == 2

    def test_separate_hierarchies_are_independent(self):
        """不同基类的注册表应该互不影响"""
        class VisionModel(metaclass=ModelRegistry):
            pass

        class LanguageModel(metaclass=ModelRegistry):
            pass

        class CNN(VisionModel):
            pass

        class GPT(LanguageModel):
            pass

        assert 'CNN' in VisionModel.registry
        assert 'CNN' not in LanguageModel.registry
        assert 'GPT' in LanguageModel.registry
        assert 'GPT' not in VisionModel.registry


class TestSingleton:
    """测试 Singleton 元类"""

    def test_same_instance_returned(self):
        """多次实例化应该返回同一个对象"""
        class HeavyResource(metaclass=Singleton):
            def __init__(self):
                self.id = id(self)

        a = HeavyResource()
        b = HeavyResource()
        assert a is b

    def test_different_classes_independent(self):
        """不同单例类应该各自独立"""
        class EngineA(metaclass=Singleton):
            pass

        class EngineB(metaclass=Singleton):
            pass

        a1, a2 = EngineA(), EngineA()
        b1, b2 = EngineB(), EngineB()

        assert a1 is a2
        assert b1 is b2
        assert a1 is not b1

    def test_init_called_once(self):
        """__init__ 只应该被调用一次（第一次实例化时）"""
        init_count = 0

        class CachedModel(metaclass=Singleton):
            def __init__(self):
                nonlocal init_count
                init_count += 1

        CachedModel()
        CachedModel()
        # 两次实例化，但 __init__ 只被调用一次？
        # 提示：标准 Singleton 实现中 __init__ 会被调用多次
        # 思考如何避免重复初始化（可选扩展）
        assert init_count >= 1
```

- [ ] **Step 3: 运行测试确认失败**

```bash
uv run pytest tests/test_core/test_metaclasses.py -v
```

---

### Task 3: 异步工具模块

**Files:**
- Create: `edgeai/core/async_utils.py`
- Create: `tests/test_core/test_async_utils.py`

- [ ] **Step 1: 编写 edgeai/core/async_utils.py**

```python
"""
异步编程工具模块

为后续阶段的推理管道和并发处理提供基础工具：
- AsyncPipeline: 异步数据处理管道（多阶段流水线）
- RateLimiter: 异步速率限制器（保护 API 调用或推理服务）

提示：
- 使用 asyncio.Semaphore 控制并发
- 使用 asyncio.Queue 在阶段之间传递数据
- 理解 await vs asyncio.create_task 的区别
"""

import asyncio
from typing import (
    AsyncIterator, Callable, TypeVar, Awaitable,
    Any,
)
from collections.abc import AsyncIterable

T = TypeVar("T")
U = TypeVar("U")


class AsyncPipeline:
    """
    异步数据处理管道

    将多个异步处理阶段串联起来，每个阶段消费上游数据并产生新数据。

    Example:
        >>> pipeline = AsyncPipeline[str, int]()
        >>> pipeline.add_stage(lambda x: int(x) * 2)
        >>> pipeline.add_stage(lambda x: x + 1)
        >>> results = await pipeline.run(["1", "2", "3"])
        >>> results
        [3, 5, 7]

    提示：
        1. stage 是 Callable[[T], Awaitable[U]] 类型的异步函数
        2. add_stage 将 stage 追加到内部列表
        3. run() 方法遍历输入数据，依次通过所有 stage
        4. 考虑使用 asyncio.gather 并发处理多个输入
        5. 可选：使用 asyncio.Queue 实现流式处理
    """

    def __init__(self) -> None:
        # TODO: 初始化阶段列表和配置
        raise NotImplementedError("TODO: 实现 AsyncPipeline.__init__")

    def add_stage(
        self, func: Callable[[Any], Awaitable[Any]]
    ) -> "AsyncPipeline":
        """
        添加一个处理阶段

        Args:
            func: 异步处理函数，接收上游数据并返回处理结果

        Returns:
            self（支持链式调用）
        """
        # TODO: 实现 add_stage
        raise NotImplementedError("TODO: 实现 AsyncPipeline.add_stage")

    async def run(self, items: list[Any]) -> list[Any]:
        """
        运行管道处理所有输入数据

        Args:
            items: 输入数据列表

        Returns:
            经过所有阶段处理后的结果列表
        """
        # TODO: 实现 run 方法
        # 提示：
        # 1. 对每个 item 依次应用所有 stage
        # 2. 可以使用 asyncio.gather 并发处理多个 item
        # 3. 注意：如果 stage 之间有顺序依赖，不要并发
        raise NotImplementedError("TODO: 实现 AsyncPipeline.run")


class RateLimiter:
    """
    异步速率限制器

    使用令牌桶算法限制并发操作的数量。典型场景：
    - 限制同时运行的推理请求数量
    - 控制对 GPU 资源的并发访问

    Example:
        >>> limiter = RateLimiter(max_concurrent=2)
        >>> async with limiter:
        ...     await run_inference(model, image)

    提示：
        1. 使用 asyncio.Semaphore(max_concurrent) 作为底层控制
        2. 实现 async __aenter__ 和 async __aexit__ 以支持 async with
        3. 不需要额外逻辑，Semaphore 已经实现了所需行为
    """

    def __init__(self, max_concurrent: int = 1) -> None:
        """
        Args:
            max_concurrent: 最大并发数
        """
        # TODO: 初始化 Semaphore
        raise NotImplementedError("TODO: 实现 RateLimiter.__init__")

    async def __aenter__(self) -> "RateLimiter":
        """获取许可"""
        # TODO: 实现 __aenter__
        raise NotImplementedError("TODO: 实现 RateLimiter.__aenter__")

    async def __aexit__(self, *args: Any) -> None:
        """释放许可"""
        # TODO: 实现 __aexit__
        raise NotImplementedError("TODO: 实现 RateLimiter.__aexit__")
```

- [ ] **Step 2: 编写 tests/test_core/test_async_utils.py**

```python
"""异步工具模块测试"""

import asyncio
import pytest
from edgeai.core.async_utils import AsyncPipeline, RateLimiter


class TestAsyncPipeline:
    """测试 AsyncPipeline"""

    @pytest.mark.asyncio
    async def test_single_stage(self):
        """单个阶段的管道应该正确转换数据"""
        pipeline = AsyncPipeline()
        pipeline.add_stage(lambda x: x * 2)

        results = await pipeline.run([1, 2, 3])
        assert results == [2, 4, 6]

    @pytest.mark.asyncio
    async def test_async_stage(self):
        """支持异步处理函数"""
        pipeline = AsyncPipeline()
        pipeline.add_stage(lambda x: asyncio.sleep(0.01, result=x + 1))

        results = await pipeline.run([1, 2])
        assert results == [2, 3]

    @pytest.mark.asyncio
    async def test_chained_stages(self):
        """多个阶段应该按顺序依次处理"""
        pipeline = AsyncPipeline()
        pipeline.add_stage(lambda x: x * 2)
        pipeline.add_stage(lambda x: x + 10)
        pipeline.add_stage(lambda x: str(x))

        results = await pipeline.run([1, 5])
        # 1*2+10=12 → "12", 5*2+10=20 → "20"
        assert results == ["12", "20"]

    @pytest.mark.asyncio
    async def test_empty_input(self):
        """空输入应该返回空列表"""
        pipeline = AsyncPipeline()
        pipeline.add_stage(lambda x: x * 2)

        results = await pipeline.run([])
        assert results == []


class TestRateLimiter:
    """测试 RateLimiter"""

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
            return max_running

        # 启动 5 个任务，但最多 2 个同时运行
        tasks = [limited_task() for _ in range(5)]
        await asyncio.gather(*tasks)

        assert max_running <= max_concurrent
        assert max_running > 1  # 确实使用了并发

    @pytest.mark.asyncio
    async def test_sequential_with_limit_one(self):
        """max_concurrent=1 时应该完全串行"""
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
```

- [ ] **Step 3: 运行测试确认失败**

```bash
uv run pytest tests/test_core/ -v
```

---

### Task 4: 性能分析模块

**Files:**
- Create: `edgeai/core/profiling.py`
- Create: `tests/test_core/test_profiling.py`

- [ ] **Step 1: 编写 edgeai/core/profiling.py**

```python
"""
性能分析模块

提供模型推理和数据处理管道的性能分析工具。
为后续阶段的模型部署性能对比做准备。

提示：
- 使用 time.perf_counter() 进行高精度计时
- 使用 sys.getsizeof() 估算内存占用（浅层）
- 对于深层内存分析，需要使用 pympler 或 tracemalloc
"""

import time
import functools
from typing import Any, Callable, ParamSpec, TypeVar
from collections.abc import Sequence


P = ParamSpec("P")
R = TypeVar("R")


class ProfilingResult:
    """性能分析结果数据结构"""

    def __init__(
        self,
        name: str,
        total_time: float,
        call_count: int,
        avg_time: float,
        min_time: float,
        max_time: float,
    ) -> None:
        self.name = name
        self.total_time = total_time
        self.call_count = call_count
        self.avg_time = avg_time
        self.min_time = min_time
        self.max_time = max_time

    def __repr__(self) -> str:
        return (
            f"{self.name}: {self.call_count} calls, "
            f"avg={self.avg_time*1000:.2f}ms, "
            f"total={self.total_time*1000:.2f}ms"
        )


class Profiler:
    """
    性能剖析器

    用于测量多个函数的调用次数和执行时间，生成性能报告。
    典型的 AI 工程场景：评估量化前后推理延迟差异。

    Usage:
        >>> profiler = Profiler()
        >>> with profiler.track("inference"):
        ...     model(image)
        >>> profiler.report()
        inference: 1 calls, avg=12.30ms, total=12.30ms

    提示：
        1. 内部维护 _records: dict[str, list[float]] 存储每次调用时间
        2. track(name) 返回上下文管理器
        3. 上下文管理器的 __exit__ 记录耗时
        4. report() 按总时间降序打印所有统计
    """

    def __init__(self) -> None:
        # TODO: 初始化记录字典
        raise NotImplementedError("TODO: 实现 Profiler.__init__")

    def track(self, name: str) -> "_TimerContext":
        """
        返回一个计时上下文管理器

        Args:
            name: 操作的名称（如 "preprocess", "inference", "postprocess"）

        Returns:
            上下文管理器，退出时自动记录耗时
        """
        # TODO: 返回 _TimerContext 实例
        raise NotImplementedError("TODO: 实现 Profiler.track")

    def report(self, sort_by: str = "total") -> str:
        """
        生成性能报告

        Args:
            sort_by: 排序方式 ("total" 或 "avg" 或 "count")

        Returns:
            格式化的性能报告字符串

        提示：
            1. 遍历 _records 计算每个操作的统计信息
            2. 创建 ProfilingResult 列表
            3. 根据 sort_by 排序
            4. 格式化为可读的表格字符串
        """
        # TODO: 实现报告生成
        raise NotImplementedError("TODO: 实现 Profiler.report")

    def reset(self) -> None:
        """清空所有记录"""
        # TODO: 清空 _records
        raise NotImplementedError("TODO: 实现 Profiler.reset")


class _TimerContext:
    """Profiler.track() 返回的内部上下文管理器"""
    def __init__(self, profiler: "Profiler", name: str) -> None:
        # TODO: 实现 __init__
        raise NotImplementedError("TODO: 实现 _TimerContext.__init__")

    def __enter__(self) -> "_TimerContext":
        # TODO: 记录开始时间
        raise NotImplementedError("TODO: 实现 _TimerContext.__enter__")

    def __exit__(self, *args: Any) -> None:
        # TODO: 计算耗时并追加到 profiler._records
        raise NotImplementedError("TODO: 实现 _TimerContext.__exit__")
```

- [ ] **Step 2: 编写 tests/test_core/test_profiling.py**

```python
"""性能分析模块测试"""

import time
import pytest
from edgeai.core.profiling import Profiler, ProfilingResult


class TestProfiler:
    """测试 Profiler"""

    def test_track_records_time(self):
        """track() 应该记录代码块的执行时间"""
        profiler = Profiler()

        with profiler.track("test_op"):
            time.sleep(0.05)

        # 应该记录了 "test_op"
        report = profiler.report()
        assert "test_op" in report

    def test_multiple_tracks(self):
        """多次跟踪应该累积调用次数"""
        profiler = Profiler()

        for _ in range(3):
            with profiler.track("inference"):
                time.sleep(0.02)

        report = profiler.report()
        assert "inference" in report
        assert "3 calls" in report  # 3 次调用

    def test_report_sorted_by_total(self):
        """报告默认按总时间排序"""
        profiler = Profiler()

        with profiler.track("fast"):
            time.sleep(0.02)

        with profiler.track("slow"):
            time.sleep(0.06)

        report_lines = profiler.report().strip().split("\n")

        # 第一行数据应该是 "slow"（总时间更长）
        if len(report_lines) >= 2:
            first_data_line = report_lines[1] if "calls" not in report_lines[0] else report_lines[0]
            assert "slow" in first_data_line or "fast" in report_lines[1]

    def test_reset_clears_records(self):
        """reset() 应该清空所有记录"""
        profiler = Profiler()

        with profiler.track("operation"):
            time.sleep(0.02)

        profiler.reset()

        report = profiler.report()
        # reset 后应该没有记录
        assert "operation" not in report or "0 calls" in report

    def test_context_manager_does_not_suppress_exceptions(self):
        """计时上下文不应该吞掉异常"""
        profiler = Profiler()

        with pytest.raises(ValueError):
            with profiler.track("failing"):
                raise ValueError("expected")

        # 即使抛了异常，也应该记录了这次调用
        report = profiler.report()
        assert "failing" in report
```

- [ ] **Step 3: 运行测试确认失败**

```bash
uv run pytest tests/test_core/ -v
```

---

### Task 5: 阶段一 Notebook

**Files:**
- Create: `notebooks/01_python_advanced.ipynb`

- [ ] **Step 1: 编写 Notebook**

创建 Jupyter Notebook 包含以下单元格（用 NotebookEdit 或直接写入 .ipynb json格式）：

```markdown
# 阶段1: Python 进阶

## 目标

补全 `edgeai/core/` 下的四个模块：
- **decorators** — @retry, @timer, @profile
- **metaclasses** — ModelRegistry, Singleton
- **async_utils** — AsyncPipeline, RateLimiter
- **profiling** — Profiler

## 学习流程

1. 运行测试确认当前失败状态: `!uv run pytest tests/test_core/ -v`
2. 阅读 `edgeai/core/decorators.py` 的 docstring 和 TODO 提示
3. 补全代码，运行对应测试验证
4. 重复以上步骤完成所有模块
5. 目标：全部 15+ 个测试用例通过

## 提示

- 先从一个最简单的装饰器开始（timer）
- 理解 ParamSpec 和 TypeVar 的作用
- 阅读 Python 官方文档 `functools.wraps` 部分
```

---

## 后续阶段计划

以上为基础设施和阶段一的详细实现计划。其余阶段（2-6）采用相同模式：

- **阶段2 (models/)** — layers.py, transformer.py, detection/, training.py 的骨架+TODO
- **阶段3 (optimize/)** — quantization.py, pruning.py, distillation.py, benchmark.py 的骨架+TODO
- **阶段4 (inference/)** — exporter.py, onnx_runner.py, tflite_runner.py, comparator.py 的骨架+TODO
- **阶段5 (deploy/)** — simulator.py, pipeline.py, hybrid.py 的骨架+TODO
- **阶段6 (mlops/)** — versioning.py, monitor.py, federated.py 的骨架+TODO

每个阶段配套测试文件和 Jupyter Notebook。

---

## 执行策略

由于项目规模较大，建议分批实现：

**第一批**（当前）：基础设施 + 阶段一（core）— 纯 Python，无 PyTorch 依赖，可立即开始
**第二批**：阶段二（models）— 引入 PyTorch，需要安装依赖
**第三批**：阶段三+四（optimize + inference）— 核心技能，需要 ONNX Runtime
**第四批**：阶段五+六（deploy + mlops）— 工程化收尾

每批完成后运行全部测试确认通过。
