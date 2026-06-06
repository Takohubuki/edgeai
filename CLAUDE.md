# CLAUDE.md

## 项目概述

edgeai 是一个学习型项目，围绕「实时目标检测」主线，覆盖从 Python 进阶到 AI 端侧部署的六阶段。

## 代码编写原则

1. **骨架代码 + TODO 提示**：函数签名、docstring、类型注解完整，核心逻辑用 TODO 标记
2. **测试驱动**：每个模块配套测试用例，先跑通测试再写实现
3. **不直接给出答案**：保留学习挑战性，让学习者通过 TODO 引导自主完成

## 项目结构

- edgeai/core/ — 阶段1: Python 进阶（装饰器/元类/异步/性能）
- edgeai/models/ — 阶段2: 深度学习基础
- edgeai/optimize/ — 阶段3: 模型优化
- edgeai/inference/ — 阶段4: 推理引擎
- edgeai/deploy/ — 阶段5: 端侧部署
- edgeai/mlops/ — 阶段6: MLOps & 前沿
- notebooks/ — 每阶段 Jupyter Notebook
- tests/ — pytest 测试套件
- data/ — 样本数据和模型缓存
- outputs/ — 导出产物

## 运行命令

- 安装依赖: `uv sync`
- 运行测试: `uv run pytest tests/ -v`
- 运行特定阶段测试: `uv run pytest tests/test_core/ -v`
- 运行 notebook: `uv run jupyter notebook notebooks/`
- 类型检查: `uv run mypy edgeai/`
- 代码格式: `uv run ruff check edgeai/`
