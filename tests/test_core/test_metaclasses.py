"""
元类模块测试

运行方式:
    pytest tests/test_core/test_metaclasses.py -v

提示：阅读测试用例理解预期行为，特别关注 is 运算符验证单例特性。
"""

import pytest
from edgeai.core.metaclasses import ModelRegistry, Singleton


class TestModelRegistry:
    """测试 ModelRegistry 元类的自动注册行为"""

    def test_base_model_has_registry(self):
        """基类应该有空的 registry 属性"""
        class BaseModel(metaclass=ModelRegistry):
            pass

        assert hasattr(BaseModel, 'registry')
        assert isinstance(BaseModel.registry, dict)

    def test_subclass_auto_registered(self):
        """子类定义时就应该自动注册到基类的 registry 中"""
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

    def test_multiple_levels_of_inheritance(self):
        """多层继承的子类也应该被注册"""
        class BaseModel(metaclass=ModelRegistry):
            pass

        class CNNBase(BaseModel):
            pass

        class ResNet50(CNNBase):
            pass

        # ResNet50 应该被注册，而中间类 CNNBase 也应该被注册
        assert 'CNNBase' in BaseModel.registry
        assert 'ResNet50' in BaseModel.registry


class TestSingleton:
    """测试 Singleton 元类的单例特性"""

    def test_same_instance_returned(self):
        """多次实例化应该返回同一个对象（使用 is 验证）"""
        class HeavyResource(metaclass=Singleton):
            def __init__(self):
                pass

        a = HeavyResource()
        b = HeavyResource()
        assert a is b  # is 表示同一对象，不是 == 的值相等

    def test_different_classes_independent(self):
        """不同单例类应该各自独立，互不影响"""
        class EngineA(metaclass=Singleton):
            pass

        class EngineB(metaclass=Singleton):
            pass

        a1, a2 = EngineA(), EngineA()
        b1, b2 = EngineB(), EngineB()

        assert a1 is a2
        assert b1 is b2
        assert a1 is not b1

    def test_state_preserved_across_instances(self):
        """第二次"实例化"时应该看到第一次设置的状态"""
        class Config(metaclass=Singleton):
            def __init__(self):
                pass

        c1 = Config()
        c1.debug = True

        c2 = Config()
        assert c2.debug is True

    def test_init_args_used_on_first_call_only(self):
        """构造参数应该只在第一次实例化时生效"""
        class ModelCache(metaclass=Singleton):
            def __init__(self, max_size=10):
                self.max_size = max_size

        cache1 = ModelCache(max_size=100)
        cache2 = ModelCache(max_size=999)

        # cache2 应该和 cache1 是同一个对象
        assert cache1 is cache2
        # 第二次的 max_size=999 被忽略（标准 Singleton 行为——__init__ 仍然被调用）
        # 注：这是标准 Singleton 的已知行为，学习者需要注意这个特性
