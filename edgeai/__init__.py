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
