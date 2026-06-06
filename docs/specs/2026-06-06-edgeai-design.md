# edgeai - AI端侧部署学习项目设计文档

## 概述

目标：围绕「实时目标检测」主线，构建一个可逐步学习的 Python 项目，覆盖从 Python 进阶到 AI 端侧部署的全链路六阶段。

核心理念：**提示引导，而非给出答案**。每个模块提供骨架代码、TODO 提示和测试用例，由学习者完成实现。

## 目录结构

```
py-advance/
├── edgeai/                      # 核心 Python 包
│   ├── __init__.py
│   ├── core/                    # 阶段1: Python 进阶
│   ├── models/                  # 阶段2: AI/深度学习基础
│   ├── optimize/                # 阶段3: 模型优化
│   ├── inference/               # 阶段4: 推理引擎
│   ├── deploy/                  # 阶段5: 端侧部署
│   └── mlops/                   # 阶段6: MLOps & 前沿
├── notebooks/                   # 每阶段一个 .ipynb
├── tests/                       # 单元测试 (TDD 驱动)
├── data/                        # 样本数据
├── outputs/                     # 导出产物
├── pyproject.toml
├── README.md
└── CLAUDE.md
```

## 主线场景

所有阶段围绕同一目标：把目标检测模型从训练到部署全链路跑通

```
阶段1: Python 进阶工具链 → 阶段2: 从零构建检测模型 → 阶段3: 量化/剪枝/蒸馏
→ 阶段4: ONNX/TFLite 推理 → 阶段5: 端侧模拟部署 → 阶段6: MLOps 管理
```

## 代码编写原则

1. **骨架 + TODO**：每个模块提供函数签名、docstring、类型注解和关键注释，核心逻辑用 `# TODO` 标记
2. **测试驱动**：每个模块配套测试用例，先跑通测试再写实现
3. **渐进式复杂度**：阶段内从简单到深入，阶段间逐步解锁新能力
4. **可运行**：骨架代码在语法上正确，可在实现前导入和执行测试框架

## 依赖

- Python 3.13+
- PyTorch (CPU 优先)
- ONNX / ONNX Runtime
- torchvision
- pytest
- Jupyter
- uv (包管理)
