# AI 端侧部署 · 完整学习路线图（2025-2026）

> **目标受众**：有 Python 基础的开发者，希望深入 Python 并朝 AI 端侧部署方向发展  
> **预计总时长**：8-12 个月（全职学习）/ 12-18 个月（在职学习）  
> **最终产出**：能独立完成「模型训练 → 量化优化 → 端侧引擎集成 → 设备部署」全链路

---

## 目录

1. [路线总览](#一路线总览)
2. [阶段一：Python 进阶深化](#阶段一python-进阶深化-4-6-周)
3. [阶段二：AI/深度学习基础](#阶段二ai深度学习基础-6-8-周)
4. [阶段三：模型优化与压缩](#阶段三模型优化与压缩-6-8-周)
5. [阶段四：端侧推理引擎](#阶段四端侧推理引擎-6-8-周)
6. [阶段五：移动端/嵌入式工程实战](#阶段五移动端嵌入式工程实战-6-8-周)
7. [阶段六：系统架构与前沿探索](#阶段六系统架构与前沿探索-4-6-周)
8. [技术选型决策指南](#技术选型决策指南)
9. [实践项目路线](#实践项目路线)
10. [2025-2026 行业趋势](#2025-2026-行业趋势)
11. [技能矩阵总览](#技能矩阵总览)

---

## 一、路线总览

```
┌─────────────────────────────────────────────────────────────┐
│  Python 进阶  →  AI 基础  →  模型优化  →  推理引擎  →  工程落地  │
│    (基础)        (理论)       (核心)       (桥梁)       (目标)    │
└─────────────────────────────────────────────────────────────┘
```

端侧 AI 的核心挑战是**「不可能三角」**：

```
         模型性能 (精度高)
             /\
            /  \
           /    \
          / 不可能 \
         /    三角   \
        /____________\
   功耗低              体积小
```

**量化、剪枝、蒸馏**就是打破这个三角的关键技术。端侧工程师的核心价值不是发明新模型，而是**把现有模型高效、稳定地塞进资源受限的设备里跑起来**。

---

## 阶段一：Python 进阶深化（4-6 周）

> **目标**：从"能写 Python"到"理解 Python 语言内核"，写出高性能、可维护的生产级代码

### 1.1 核心主题

| 周次 | 主题 | 关键知识点 |
|------|------|-----------|
| 第 1 周 | 数据模型与函数式编程 | `*args`/`**kwargs`、闭包、`functools`、`itertools`、推导式、生成器表达式 |
| 第 2 周 | 装饰器深度 | 函数装饰器、带参数装饰器、类装饰器、`@property`、`@functools.wraps`、`@lru_cache` |
| 第 3 周 | 元编程与描述符 | `__new__` vs `__init__`、元类(`type`)、`__init_subclass__`、描述符协议、`inspect` 模块 |
| 第 4 周 | 异步编程 | `async`/`await`、事件循环、`asyncio.TaskGroup`、`asyncio.Queue`、结构化并发、FastAPI 入门 |
| 第 5-6 周 | 性能与工程化 | `cProfile`/`py-spy` 性能分析、`__slots__` 优化、类型注解(`Protocol`/`Generic`)、`dataclasses`、Cython/PyBind11 扩展 |

### 1.2 必读资源

| 资源 | 类型 | 说明 |
|------|------|------|
| **Fluent Python, 2nd Edition** (Luciano Ramalho, O'Reilly 2022) | 📖 书籍 | Python 进阶圣经——数据模型、装饰器、描述符、元类、协程应有尽有 |
| **Effective Python, 3rd Edition** (Brett Slatkin, Addison-Wesley 2024) | 📖 书籍 | 125 条最佳实践，覆盖 Python 3.13，适合每日一条 |
| **Python Concurrency with asyncio** (Matthew Fowler, Manning 2022) | 📖 书籍 | 异步编程专项突破 |
| **High Performance Python, 2nd Edition** (Gorelick & Ozsvald) | 📖 书籍 | 性能优化、C 扩展、Numba |

### 1.3 阶段练习

- 实现一个带指数退避的 `@retry` 装饰器
- 用元类实现一个简单的 ORM（类似 SQLAlchemy 声明式模型）
- 用 `asyncio` + `aiohttp` 写一个并发爬虫，爬取 100+ 页面
- 分析一段代码的性能瓶颈并用 Cython 优化关键路径

> 🎯 **里程碑**：能读懂并修改开源 Python 库（如 FastAPI、LangChain）的源码

---

## 阶段二：AI/深度学习基础（6-8 周）

> **目标**：建立扎实的深度学习理论基础，熟练使用 PyTorch，理解 Transformer 架构

### 2.1 核心主题

| 周次 | 主题 | 关键知识点 |
|------|------|-----------|
| 第 1 周 | 数学基础 | 线性代数（矩阵运算、特征值）、微积分（梯度、链式法则）、概率论基础 |
| 第 2 周 | PyTorch 入门 | Tensor 操作、Autograd 自动求导、`nn.Module`、DataLoader、训练循环 |
| 第 3 周 | 前馈网络与 CNN | 全连接网络、卷积层、池化、BatchNorm、ResNet 残差连接 |
| 第 4 周 | RNN 与序列模型 | RNN、LSTM、GRU、Seq2Seq、注意力机制的原始形式 |
| 第 5 周 | Transformer 核心 | Self-Attention、Multi-Head Attention、位置编码、Encoder-Decoder 架构 |
| 第 6 周 | 动手实现 | **从零实现一个 Mini-GPT**（参考 nanoGPT / Karpathy 教程） |
| 第 7-8 周 | 现代 LLM 生态 | Hugging Face `transformers` & `datasets`、LoRA/QLoRA 微调、Prompt Engineering |

### 2.2 必读资源

| 资源 | 类型 | 说明 |
|------|------|------|
| **Deep Learning with PyTorch, 2nd Edition** (Huang et al., Manning 2026) | 📖 书籍 | PyTorch 官方推荐，新增 Transformer/Diffusion/LLM 章节 |
| **Ultimate Transformer Models Using PyTorch 2.0** (Ravikumar, 2025) | 📖 书籍 | 覆盖 NLP/Vision/Speech Transformer + HF 部署 |
| **Deep Learning Crash Course** (Midtvedt, No Starch Press, Jan 2026) | 📖 书籍 | 从零实现 CNN → Transformer → Diffusion → GNN |
| **CS249R: Edge AI Systems** (哈佛大学, 2025 v0.3.0) | 📖 教材 | 边缘 AI 系统理论 + 树莓派实践，新增移动端专项章节 |
| **nanoGPT** (`github.com/karpathy/nanoGPT`) | 💻 项目 | Andrej Karpathy 的极简 GPT 实现——必读 |
| **The Annotated Transformer** (Harvard NLP) | 📄 文章 | Transformer 论文的逐行注解版 |

### 2.3 阶段练习

- 在 MNIST/CIFAR-10 上训练 CNN，达到 >90% 准确率
- 用 PyTorch 手写 Multi-Head Attention 并验证与官方实现一致
- 用 Hugging Face PEFT 对 Llama-3.2-1B 做 LoRA 微调
- 阅读 nanoGPT 全部代码并添加中文注释

> 🎯 **里程碑**：能手绘 Transformer 计算图，能用 PyTorch 从零搭建训练 pipeline

---

## 阶段三：模型优化与压缩（6-8 周）⭐ 核心技能

> **目标**：掌握模型量化的完整流程，能将模型从 FP32 压缩至 INT8/INT4，精度损失可控

### 3.1 核心主题

| 周次 | 主题 | 关键知识点 |
|------|------|-----------|
| 第 1-2 周 | 量化基础 | 对称/非对称量化、逐张量/逐通道量化、校准(Calibration)、PTQ vs QAT |
| 第 3-4 周 | INT8 量化实战 | PyTorch `torch.quantization`、动态量化、静态量化、TFLite Converter 量化 |
| 第 5 周 | INT4/低比特量化 | GPTQ、AWQ、bitsandbytes(NF4)、GGUF 格式（Q4_K_M 等） |
| 第 6 周 | 剪枝技术 | 非结构化剪枝（稀疏化）、结构化/通道剪枝、渐进式剪枝 + 微调策略 |
| 第 7 周 | 知识蒸馏 | 温度系数 T 调参、中间层特征蒸馏（FitNet/注意力迁移）、DeepSeek-Lite 案例 |
| 第 8 周 | 联合优化 | 蒸馏 → 剪枝 → 量化联合流水线、算子融合（Conv+BN+ReLU）、混合精度分层策略 |

### 3.2 量化方案速查

| 量化方案 | 压缩比 | 精度损失 | 推理加速 | 工具 |
|----------|--------|----------|----------|------|
| **INT8 (PTQ)** | 4× | <1% | 2-3× | PyTorch Quantization / TFLite Converter |
| **INT4 (GPTQ)** | 8× | <1% | 3-4× | AutoGPTQ |
| **AWQ** | 8× | <0.5% | 3-4× | llm-awq |
| **GGUF Q4_K_M** | ~4× | <1% | 3-4× | llama.cpp |
| **NF4 (QLoRA)** | 4× | <0.5% | - | bitsandbytes |

### 3.3 必读资源

| 资源 | 类型 | 说明 |
|------|------|------|
| **PyTorch Quantization 官方文档** | 📄 文档 | PTQ/QAT 的权威指南 |
| **TFLite Model Optimization** (Google) | 📄 文档 | 量化 + 剪枝 + 蒸馏完整教程 |
| **bitsandbytes** (`github.com/TimDettmers/bitsandbytes`) | 💻 项目 | QLoRA 和 INT4/NF4 量化的核心库 |
| **AutoGPTQ / llm-awq** | 💻 项目 | LLM 量化两大主流方案 |
| 百度开发者系列：模型压缩技术解析 | 📄 文章 | 中文最佳实践，覆盖量化/剪枝/蒸馏全流程 |

### 3.4 阶段练习

- 将 ResNet-18/MobileNet 从 FP32 量化到 INT8，对比精度和推理速度
- 用 GPTQ/AWQ 将一个 7B LLM 量化为 INT4，测量困惑度变化
- 对 YOLO 检测模型执行：通道剪枝 → 微调恢复精度 → INT8 量化
- 用 `torch.profiler` 分析量化前后的推理耗时

> 🎯 **里程碑**：能将一个模型压缩到原始体积的 1/4-1/8，精度损失 <2%，并说出每一步做了什么

---

## 阶段四：端侧推理引擎（6-8 周）⭐ 工程化桥梁

> **目标**：掌握主流推理引擎的模型转换与部署，理解不同引擎的适用场景

### 4.1 核心推理引擎对比（2025-2026）

| 引擎 | 出品方 | 语言 | 最佳场景 | Python API | 硬件加速 |
|------|--------|------|----------|------------|----------|
| **ONNX Runtime** | Microsoft | C++/Python | 跨平台通用部署 | ✅ 完善 | CUDA/TensorRT/OpenVINO/RoCm |
| **TensorRT** | NVIDIA | C++/Python | NVIDIA GPU（Jetson/数据中心） | ✅ | CUDA 深度优化，层融合 |
| **OpenVINO** | Intel | C++/Python | Intel CPU/iGPU/VPU | ✅ | Intel 全栈加速 |
| **Core ML** | Apple | Swift/Python | Apple 生态（iOS/macOS） | ✅ coremltools | ANE(Apple Neural Engine) |
| **ExecuTorch** | Meta(PyTorch) | C++ | PyTorch 原生端侧部署 | ✅ | 多后端（Metal/Vulkan/XNNPACK） |
| **TFLite** | Google | C++/Java | Android 标配 | ✅ 转换工具 | NNAPI/GPU/Hexagon DSP |
| **MNN** | 阿里巴巴 | C++ | 跨平台移动端 | ✅ | Metal/Vulkan/OpenCL/NPU |
| **ncnn** | 腾讯 | C++ | 超轻量移动端视觉 | ❌（C++ 原生） | Vulkan/ARM NEON |

### 4.2 核心主题

| 周次 | 主题 | 实践 |
|------|------|------|
| 第 1 周 | ONNX 导出与 Runtime | PyTorch → ONNX 导出、`onnxruntime` 推理、图优化 |
| 第 2 周 | TensorRT 加速 | ONNX → TensorRT 转换、FP16/INT8 优化、NVIDIA Jetson 部署 |
| 第 3 周 | OpenVINO | PyTorch → IR 转换、Intel CPU/iGPU 推理优化 |
| 第 4 周 | TFLite 完整流程 | PyTorch → ONNX → TFLite、量化转换、`tflite_runtime` |
| 第 5 周 | ExecuTorch | PyTorch 2.0 导出、XNNPACK 后端、Android/iOS Demo |
| 第 6 周 | MNN / ncnn | 模型转换工具链、C++ 推理代码、Vulkan 加速 |
| 第 7-8 周 | 引擎对比实战 | 同一模型在 4 种引擎上部署，记录延迟/内存/精度差异 |

### 4.3 必读资源

| 资源 | 说明 |
|------|------|
| **ONNX Runtime 官方文档** (`onnxruntime.ai`) | 模型导出图优化 + 多后端配置 |
| **TensorRT 开发者指南** (NVIDIA) | Builder/Optimization Profile/Plugins |
| **OpenVINO 官方教程** (Intel) | Model Optimizer + Inference Engine |
| **ExecuTorch 官方文档** (`pytorch.org/executorch`) | PyTorch 原生端侧方案 |
| **MNN 官方文档** (`github.com/alibaba/MNN`) | 阿里出品，中文文档友好 |
| **ncnn wiki** (`github.com/Tencent/ncnn`) | 腾讯出品，视觉任务首选 |

### 4.4 阶段练习

- 将 PyTorch 模型导出为 ONNX，并在 ONNX Runtime 上验证精度
- 在 NVIDIA Jetson Orin Nano 上用 TensorRT 部署 YOLOv8
- 将同一模型分别转换为 TFLite / MNN / ncnn 格式，比较性能
- 在树莓派 5 上用 ONNX Runtime + OpenVINO 运行实时推理

> 🎯 **里程碑**：能绘制「模型格式转换地图」——PyTorch → ONNX → {TensorRT, TFLite, MNN, ncnn, OpenVINO, CoreML}

---

## 阶段五：移动端/嵌入式工程实战（6-8 周）

> **目标**：将模型集成到真实设备（Android/iOS/嵌入式），实现端到端推理

### 5.1 核心主题

| 周次 | 主题 | 实践 |
|------|------|------|
| 第 1-2 周 | Android TFLite 集成 | Interpreter API、MappedByteBuffer 加载、ByteBuffer 数据桥接、NNAPI Delegate |
| 第 3 周 | Android MNN/ncnn 集成 | JNI/C++ 层集成、OpenCL/Vulkan 加速、异步推理 |
| 第 4 周 | Android LLM | llama.cpp 集成、GGUF 模型加载、MediaPipe LLM Inference API、Gemma 2B |
| 第 5 周 | iOS Core ML | coremltools 转换、ANE 加速、Swift 集成 |
| 第 6 周 | 嵌入式部署 | 树莓派 5 / RK3588 / Jetson Orin Nano、NPU 加速、摄像头实时推理 |
| 第 7-8 周 | 端云混合 | 本地轻量推理 + 云端大模型协同、模型热更新、A/B 测试 |

### 5.2 端侧 LLM 方案对比

| 框架 | 语言 | 模型格式 | GPU加速 | 集成难度 | 生态成熟度 |
|------|------|---------|---------|----------|-----------|
| **llama.cpp** | C/C++ | GGUF | Vulkan/OpenCL | 低（drop-in 库） | ⭐⭐⭐⭐⭐ |
| **MLC-LLM** | Python+C++/TVM | TVM IR | Metal/Vulkan(优秀) | 高（编译工具链） | ⭐⭐⭐⭐ |
| **MediaPipe LLM** | Java/Kotlin | TFLite | NNAPI/GPU | 低（Gradle 依赖） | ⭐⭐⭐⭐ |

### 5.3 推荐端侧模型（2025-2026）

| 模型 | 参数量 | 量化体积 | 适用场景 |
|------|--------|---------|----------|
| **Gemma-2B** (Google) | 2B | ~1.5GB (INT4) | 通用 NLP，MediaPipe 原生集成 |
| **Phi-3-mini** (Microsoft) | 3.8B | ~2.2GB (INT4) | 强推理能力，紧凑 |
| **TinyLlama** | 1.1B | ~650MB | 低端设备，快速推理 |
| **Qwen-2.5-1.8B** (阿里) | 1.8B | ~1GB | 中文任务首选 |
| **Llama-3.2-3B** | 3B | ~1.8GB | 性能均衡，旗舰手机友好 |
| **MobileNet/EfficientNet** | ~5M | <20MB | 视觉分类/检测 |

### 5.4 移动端推理速度预期（中高端手机, 2025-2026）

| 模型规格 | CPU Only (llama.cpp) | GPU 加速 (MLC/Vulkan) |
|----------|---------------------|----------------------|
| 0.5B-1.5B | 15-30 tok/s | 30-60 tok/s |
| 2B-3B (INT4) | 8-15 tok/s | 15-25 tok/s |
| 7B-8B (INT4) | 1-3 tok/s | 3-8 tok/s |

### 5.5 阶段练习

- 在 Android APP 中加载 TFLite 量化模型完成图像分类
- 用 llama.cpp 在 Android 手机上运行 Qwen-2.5-1.8B 并实现流式输出
- 在 RK3588 开发板上部署 YOLOv5，连接摄像头实现 30fps 实时检测
- 搭建端云混合方案：本地检索 + 云端大模型回答

> 🎯 **里程碑**：在手机上跑通一个完整的端侧 AI APP——离线可用、响应流畅

---

## 阶段六：系统架构与前沿探索（4-6 周）

> **目标**：建立完整的 MLOps 视角，了解前沿方向，形成自己的技术判断力

### 6.1 核心主题

| 主题 | 内容 |
|------|------|
| **MLOps 部署管线** | 模型版本管理、CI/CD 推理管线、A/B 测试、灰度发布 |
| **性能 Profiling** | 推理耗时拆解（prefill vs decode）、内存峰值分析、功耗测量 |
| **分布式推理** | 模型拆分（tensor/pipeline parallelism）、多设备协同 |
| **TinyML** | TFLite for Microcontrollers、ESP32/STM32 部署、传感器 AI |
| **端侧训练** | 联邦学习、设备端微调、差分隐私 |
| **多模态端侧** | 视觉语言模型(VLM)端侧部署、语音+文本联合推理 |

### 6.2 前沿方向（2025-2026）

| 方向 | 说明 | 关注度 |
|------|------|--------|
| **端侧大模型** | llama.cpp / MLC-LLM / MediaPipe LLM——让 7B 模型在手机上运行 | 🔥🔥🔥🔥🔥 |
| **NPU 加速** | 高通/联发科/华为 NPU API 开放，推理框架逐步适配 | 🔥🔥🔥🔥 |
| **多模态端侧** | 视觉语言模型(VLM)端侧部署，OnePlus 13R 案例 | 🔥🔥🔥🔥 |
| **系统级模型共享** | Android AICore 多 APP 共享 Gemini Nano 实例 | 🔥🔥🔥 |
| **2-bit/3-bit 量化** | 更低比特量化精度提升，但 4-bit 仍是甜点 | 🔥🔥🔥 |
| **PagedAttention** | MLC-LLM 实现移动端 PagedAttention，优化长对话 KV Cache | 🔥🔥 |
| **Mamba/状态空间模型** | 更高效的序列建模架构，可能替代部分 Transformer | 🔥🔥 |
| **联邦学习** | 端侧训练 + 隐私保护，个性化微调 | 🔥🔥 |

---

## 技术选型决策指南

### 我该选哪个推理引擎？

```
你的场景是什么？
│
├─ 纯 NVIDIA 硬件（Jetson/GPU 服务器）
│  → TensorRT（性能最优，无竞品）
│
├─ 跨平台部署（Windows/Linux/Mac 都要跑）
│  → ONNX Runtime（生态最广）
│
├─ 主要是 Android 手机
│  ├─ 快速验证：TFLite（Android 标配）
│  ├─ 追求性能：MNN（阿里，性能好）/ ncnn（腾讯，视觉强）
│  └─ LLM 场景：llama.cpp + GGUF
│
├─ 主要是 iPhone/iOS
│  → Core ML（深度集成，ANE 加速）
│  或 MLC-LLM（编译优化，Metal 加速）
│
├─ Intel 芯片设备
│  → OpenVINO（Intel 全栈优化）
│
├─ PyTorch 原生路线
│  → ExecuTorch（PyTorch 官方端侧方案，2025 年快速成熟中）
│
└─ Web 浏览器
   → ONNX Runtime Web / WebLLM (MLC-LLM WebGPU)
```

### 我该选哪个端侧 LLM 框架？

| 条件 | 推荐 |
|------|------|
| 快速集成，不想折腾 | **llama.cpp** + GGUF — 下载即用 |
| 追求极致 GPU 性能 | **MLC-LLM** — 编译优化，Metal/Vulkan 深度利用 |
| Android 原生开发 | **MediaPipe LLM Inference** + Gemma 2B — Gradle 一行依赖 |
| 跨平台 + Web | **MLC-LLM** + WebLLM |

---

## 实践项目路线

按难度递增排列，完成这些项目足以构成一份有竞争力的作品集：

| 序号 | 项目 | 难度 | 展示能力 | 建议阶段 |
|------|------|------|----------|----------|
| 1 | **PyTorch 实现 Mini-GPT** | ⭐⭐ | 深度学习基础 + Transformer 理解 | 阶段二 |
| 2 | **MobileNet 量化部署** | ⭐⭐ | INT8 量化 + TFLite 推理 + 精度对比 | 阶段三 |
| 3 | **树莓派实时人脸识别** | ⭐⭐ | OpenCV + TFLite + 嵌入式 Linux | 阶段四 |
| 4 | **YOLO 目标检测全流程** | ⭐⭐⭐ | 剪枝+量化+ONNX→TensorRT→Jetson 部署 | 阶段四/五 |
| 5 | **Android 离线图片语义搜索** | ⭐⭐⭐ | TFLite + CLIP Embedding + 向量检索 | 阶段五 |
| 6 | **手机端 LLM 聊天 APP** | ⭐⭐⭐ | llama.cpp/MLC-LLM + 流式输出 + Tokenizer 集成 | 阶段五 |
| 7 | **端云混合 RAG 系统** | ⭐⭐⭐⭐ | 本地检索 + 云端大模型协同 + 离线降级 | 阶段五/六 |
| 8 | **多平台基准测试框架** | ⭐⭐⭐⭐ | 同一模型在 4+ 推理引擎上的性能对比分析 | 阶段六 |

---

## 2025-2026 行业趋势

### 🔥 正在发生的事情

1. **端侧大模型从 PPT 到产品**：2026 年，手机跑 7B LLM 已经不再科幻。llama.cpp + GGUF 方案成熟，MLC-LLM 编译优化带来 1.5-2× 加速。

2. **PyTorch 一统训练端**：TensorFlow 在学术界和工业界都在退潮，PyTorch 已成为深度学习的默认框架。新项目几乎全部 PyTorch 启动。

3. **ExecuTorch 崛起**：Meta 推出的 PyTorch 原生端侧方案，2025 年快速成熟，目标是成为「PyTorch → 端侧」的最短路径。

4. **4-bit 量化成为标准**：INT8 对于视觉模型足够，但对 LLM 端侧部署，INT4 是甜点——体积和精度的最佳平衡。2/3-bit 精度损失尚不可控。

5. **ONNX 成为模型交换的「中间表示」**：无论目标是什么引擎，几乎都要经过 ONNX 这一步。理解 ONNX 生态是必备能力。

### 📉 正在衰退的

- **TensorFlow 1.x 生态**：已被 TF2.x + PyTorch 全面取代
- **纯 CPU 推理**：设备 NPU/GPU 越来越普及，不会用硬件加速的工程师正在被淘汰
- **只懂调参不懂部署**：市场需要的是能端到端交付的工程师，不是"只会炼丹"的研究员

### 💡 建议关注的 GitHub 仓库

| 仓库 | 关注理由 |
|------|---------|
| `github.com/ggerganov/llama.cpp` | 端侧 LLM 推理的事实标准 |
| `github.com/mlc-ai/mlc-llm` | 编译优化路线，GPU 加速最强 |
| `github.com/pytorch/executorch` | PyTorch 官方端侧方案 |
| `github.com/alibaba/MNN` | 阿里移动端推理引擎 |
| `github.com/Tencent/ncnn` | 腾讯超轻量推理引擎 |
| `github.com/karpathy/nanoGPT` | 最简洁的 GPT 实现 |
| `github.com/microsoft/onnxruntime` | 跨平台推理运行时 |
| `github.com/google-ai-edge/mediapipe` | Google 端侧 AI 解决方案 |

---

## 技能矩阵总览

| 技能维度 | 入门 | 熟练 | 精通 |
|----------|------|------|------|
| Python 语言核心 | 阶段一 | 阶段二 | 贯穿全程 |
| PyTorch | 阶段二 | 阶段三 | 阶段四 |
| Transformer 架构 | 阶段二 | 阶段三 | 阶段五 |
| 模型量化 (INT8/INT4) | 阶段三 | 阶段四 | 阶段五 |
| ONNX 生态 | 阶段三 | 阶段四 | 阶段五 |
| TFLite / MNN / ncnn | - | 阶段四 | 阶段五 |
| TensorRT | - | 阶段四 | 阶段五 |
| C++ (JNI/Native) | - | 阶段四 | 阶段五 |
| 端侧 LLM (llama.cpp/MLC) | - | 阶段五 | 阶段六 |
| 移动端开发 (Android/iOS) | - | 阶段五 | 阶段六 |
| MLOps / CI/CD | - | 阶段五 | 阶段六 |

---

## 最后建议

1. **不要等"准备好"再开始**——学完阶段一就可以开始阶段二的 PyTorch 实践，理论和工程交替进行效果最好。

2. **C++ 不是可选项**——虽然 Python 是主力语言，但端侧推理引擎的底层几乎都是 C/C++。至少要能读懂 ncnn/llama.cpp 的源码，并在 Android JNI 层面做集成。

3. **工程化是你的护城河**——不要卷模型训练（那是研究员的事）。你的核心价值是：**能把任何模型高效地部署到任何设备上**，这种端到端的工程能力在市场上极度稀缺。

4. **保持输出**——每完成一个阶段，写一篇技术博客或在 GitHub 上发布代码。这对面试和技术积累都极其有价值。

---

> 📅 文档生成日期：2026-06-06  
> 📚 基于 2025-2026 年最新资源综合整理
