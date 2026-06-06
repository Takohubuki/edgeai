"""
元类与元编程模块

本模块通过两个实际场景学习 Python 元类：
- ModelRegistry: 自动注册深度学习模型类（类似 torchvision.models 或 Hugging Face 的注册机制）
- Singleton: 单例模式——确保推理引擎等重资源对象全局唯一

提示：
- type 是所有类的默认元类
- __init_subclass__ 是比 type.__new__ 更轻量的替代方案
- 理解 __new__ vs __init__ 在元类中的不同时机

参考资料：
- Python 官方文档: https://docs.python.org/3/reference/datamodel.html#metaclasses
- Real Python 元类教程: https://realpython.com/python-metaclasses/
"""

from typing import Any, ClassVar


class ModelRegistry(type):
    """
    模型注册元类

    使用 ModelRegistry 作为元类的类会被自动注册到一个全局字典中。
    类似于 PyTorch 的 torchvision.models 注册机制或 Hugging Face 的 AutoModel。

    Usage:
        >>> class BaseModel(metaclass=ModelRegistry):
        ...     pass
        >>> class ResNet(BaseModel):
        ...     pass
        >>> class EfficientNet(BaseModel):
        ...     pass
        >>> BaseModel.registry
        {'ResNet': <class '...ResNet'>, 'EfficientNet': <class '...EfficientNet'>}

    为什么这有用？
        在 AI 项目中，你可能需要根据配置字符串动态选择模型：
            model_cls = BaseModel.registry[config["architecture"]]
            model = model_cls(num_classes=10)

    实现提示：
        1. 重写 __new__(mcs, name, bases, namespace) 方法
        2. 在 __new__ 中先调用 super().__new__() 创建类对象
        3. 创建类后，将类添加到类对象的 registry 字典中
        4. 在基类中需要定义 registry: ClassVar[dict] = {}
        5. 注意：不要注册基类本身（如 name == 'BaseModel' 时跳过）
        6. registry 的类型注解使用 ClassVar 表示类变量

    关键概念：
        - __new__ 是在类创建时调用的（不是实例创建时）
        - mcs 是元类自身（即 ModelRegistry）
        - name 是正在创建的类的名字（字符串）
        - bases 是父类元组
        - namespace 是类的属性字典
    """
    # TODO: 实现 ModelRegistry 元类
    # 1. 重写 __new__ 方法：def __new__(mcs, name, bases, namespace)
    # 2. 调用 super().__new__() 创建类对象 cls
    # 3. 如果 name 不是基类名（如 'BaseModel'），将 cls 注册到 namespace.get('registry', {})
    #    提示：你需要决定如何标记"基类"——可以检查 registry 是否已在 namespace 中
    # 4. 返回创建的类对象
    raise NotImplementedError("TODO: 实现 ModelRegistry 元类")


class Singleton(type):
    """
    单例元类

    使用此元类的类全局只有一个实例。适用于：
    - 推理引擎（只需加载一次模型）
    - 数据库连接池
    - 配置管理器

    Usage:
        >>> class InferenceEngine(metaclass=Singleton):
        ...     def __init__(self, model_path=None):
        ...         self.model_path = model_path
        ...         self.loaded = False
        >>> a = InferenceEngine("model.pt")
        >>> b = InferenceEngine("other.pt")  # 参数被忽略，返回同一实例
        >>> a is b
        True
        >>> b.model_path  # 仍是第一次创建的参数
        'model.pt'

    实现提示：
        1. 重写 __call__(cls, *args, **kwargs) —— 这是实例化时的入口
        2. 在元类中维护 _instances: dict = {}
        3. 如果 cls 不在 _instances 中，调用 super().__call__(*args, **kwargs) 创建实例并缓存
        4. 如果已存在，直接返回缓存的实例
        5. 返回实例

    关键概念：
        - __call__ 在 __new__ 和 __init__ 之前被调用
        - 元类的 __call__ 是每次实例化时的入口点
        - 这是拦截实例创建的最佳位置

    注意：
        标准 Singleton 实现中，__init__ 在每次 Singleton() 调用时都会被调用。
        如果需要避免重复初始化，可以在 __init__ 中使用标志变量，或重写 __new__。
        思考：为什么不能直接在 __init__ 中跳过？
    """
    # TODO: 实现 Singleton 元类
    # 1. 在元类级别定义 _instances: dict = {}
    # 2. 重写 __call__ 方法
    # 3. 如果 cls 不在 _instances 中，调用 super().__call__(*args, **kwargs) 并存入 _instances
    # 4. 返回 _instances[cls]
    raise NotImplementedError("TODO: 实现 Singleton 元类")
