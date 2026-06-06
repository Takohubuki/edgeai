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

## 项目结构

```
edgeai/           # 核心 Python 包
├── core/         # 阶段1: Python 进阶
├── models/       # 阶段2: AI/深度学习基础
├── optimize/     # 阶段3: 模型优化
├── inference/    # 阶段4: 推理引擎
├── deploy/       # 阶段5: 端侧部署
└── mlops/        # 阶段6: MLOps & 前沿
notebooks/        # 每阶段一个 Jupyter Notebook
tests/            # pytest 测试套件
data/             # 样本数据和模型缓存
outputs/          # 导出产物（ONNX, TFLite 等）
```
