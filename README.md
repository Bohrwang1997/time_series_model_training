# 微调工作台与数值序列分类系统

本项目围绕“长度固定为 4096 的连续数值序列四分类任务”构建，现已扩展为包含训练内核、可视化微调工作台、配置校验接口、前沿结构插件和 MoE 模块的统一实验平台。

## 项目能力总览

- 数值序列分类：支持四分类训练、分层划分、标准化、超参数搜索、最佳模型保存与图表导出
- 可视化工作台：支持学习率、权重衰减、LoRA、MoE、优化器、调度器、早停阈值等参数配置
- 结构扩展研究：支持 BERT 类数值模型、SwiGLU、RoPE 风格位置缩放、Hybrid Sequence Mixer、MoE
- 结果产出：自动生成准确率曲线、混淆矩阵、分类报告、实验配置快照

## 目录结构

```text
Primeton/
  .trae/documents/             # PRD 与技术架构文档
  backend/                     # FastAPI 配置与训练编排接口
  configs/
    model_templates/           # 模型模板与推荐区间
    saved_presets/             # 前端导出的配置方案
  frontend/                    # React 可视化工作台
  outputs/                     # 训练结果目录
  src/
    advanced_modules/          # 前沿结构插件
    moe/                       # MoE 路由与专家层
    registries/                # 模型与扩展注册表
    sequence_classifier/       # 原生训练内核与可插拔模型
  tests/                       # Python 单元测试
  train_transformer.py         # 当前可直接运行的训练入口
  train.zip                    # 示例数据集
```

## 数据集说明

### 数据来源与组织方式

当前训练任务使用由 4 个类别文件夹组成的数据集，每个文件夹约包含 1000 个 `.txt` 样本文件。

- 每个 `.txt` 文件对应一个独立样本
- 每个样本包含一条长度固定为 `4096` 的连续数值序列
- 当前项目默认支持：
  - 解压目录形式：`dataset_root/0/*.txt ... dataset_root/3/*.txt`
  - 压缩包形式：`train.zip`

### 数据格式要求

- 文件编码：UTF-8
- 数值格式：由空格或换行分隔的浮点数
- 序列长度：必须严格等于 `4096`
- 类别数：当前默认 `4` 类

### 标注规范

- 类别标签由所属文件夹名决定
- 当前实现会自动将 `0/1/2/3` 或其他四个子目录名映射为整数标签
- 同时自动生成独热编码标签，供训练与可视化流程复用

### 数据预处理流程

1. 读取所有样本并构建样本-标签配对数据集
2. 使用分层随机拆分，将 `80%` 样本作为训练集，`20%` 作为验证集
3. 仅使用训练集统计量计算每个特征维度的均值与标准差
4. 对训练集和验证集执行标准化，严格避免数据泄漏
5. 固定 Python、NumPy、PyTorch 随机种子，确保实验可复现

### 适用任务类型

- 固定长度数值序列四分类
- 数值序列编码器结构研究
- LoRA / MoE / 位置编码增强实验
- 原生 Transformer 与扩展结构性能对比

### 数据准备 Step-by-Step

1. 准备四个类别目录，例如 `0/1/2/3`
2. 将每个样本保存为独立 `.txt` 文件
3. 确认每个文件仅包含 4096 个数值
4. 将四个目录放入同一根目录，或打包为 `train.zip`
5. 将数据放到项目根目录，或在启动训练时通过 `--dataset-path` 指定路径
6. 首次训练前建议先运行轻量 smoke test，确认数据可正常解析

## 模型与系统架构

### 基础模型

- `TransformerClassifier`
  - 使用 Patch Embedding 将数值序列切分为 token
  - 使用可学习正弦位置编码和多层 Transformer Encoder
  - 使用全局平均池化完成分类
- `ExtensibleTransformerClassifier`
  - 在原生 Transformer 基础上支持前沿插件和 MoE
- `BertStyleSequenceClassifier`
  - 去除文本 token 处理逻辑，保留 CLS 池化思路
  - 使用数值嵌入层直接输入连续数值序列

### 前沿扩展结构

- Dynamic NTK Position Scaling
- YaRN 风格位置缩放
- SwiGLU 门控前馈
- Hybrid Sequence Mixer
- Sparse Mixture of Experts

### MoE 集成方式

- 将 FFN 子层替换为 `MoEFeedForward`
- 支持专家数、top-k 路由、共享专家和负载均衡辅助损失
- 通过前端与后端配置层执行参数合法性校验

### 技术栈

- 前端：React 18 + TypeScript + Vite + Tailwind CSS + Zustand + Recharts
- 后端：FastAPI + Pydantic
- 训练：Python + PyTorch + NumPy + scikit-learn
- 测试：Vitest + Testing Library + pytest

### 系统架构图

```mermaid
flowchart LR
    A["React 前端工作台"] --> B["FastAPI 配置与训练编排层"]
    B --> C["训练核心服务"]
    C --> D["基础模型注册表"]
    C --> E["前沿结构插件注册表"]
    C --> F["MoE 组件库"]
    C --> G["数据集与预处理模块"]
    C --> H["训练器与评估器"]
    H --> I["结果产物目录"]
```

### 模块调用关系

- 前端负责配置编辑、模板切换、结果展示和配置导入导出
- 后端负责模型模板读取、配置校验、训练提交与结果查询
- Python 训练核心负责数据读取、预处理、模型构建、训练和评估
- 扩展模块与 MoE 通过注册表和可插拔接口接入模型主干

## 全流程操作指南

### 1. 环境搭建

建议环境：

- Python `3.11+`
- Node.js `18+`
- npm `9+`

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 3. 安装前端依赖

```bash
cd frontend
npm install
```

### 4. 启动前端工作台

```bash
cd frontend
npm run dev
```

默认启动后可访问本地 Vite 开发地址。

### 5. 启动后端接口

```bash
uvicorn backend.app:app --reload
```

默认接口地址为：

- `http://127.0.0.1:8000/api/models`
- `http://127.0.0.1:8000/api/config/validate`
- `http://127.0.0.1:8000/api/train/start`

### 6. 使用前端配置训练

1. 进入“实验控制台”
2. 选择基础模型模板
3. 调整学习率、权重衰减、LoRA、epoch、batch size 等参数
4. 在“模型与结构”页面启用前沿模块或 MoE
5. 提交前查看合法性校验结果
6. 保存方案或启动训练
7. 在“结果中心”查看准确率曲线、分类指标与输出目录

### 7. 命令行训练

如果你只想直接运行现有训练内核，可执行：

```bash
python train_transformer.py --dataset-path train.zip --output-dir outputs/transformer_run
```

### 8. 结果导出

训练结束后，输出目录中会自动生成：

- `best_model.pt`
- `accuracy_curve.png`
- `confusion_matrix.png`
- `classification_report.json`
- `classification_report.csv`
- `search_results.csv`
- `run_summary.json`

### 9. 模型部署建议

- 若仅用于离线实验，可直接保留 `best_model.pt` 和标准化统计量
- 若需要在线推理，建议增加单独的推理服务脚本，并固化：
  - 模型结构配置
  - 标准化均值和方差
  - patch size / hidden dim / num heads 等关键超参数

## 前端工作台说明

### 核心页面

- `/console`：微调参数、训练超参数、合法性校验、配置导入导出
- `/models`：模型筛选、模板切换、前沿结构开关、MoE 配置概览
- `/docs`：README 导航与章节索引
- `/results`：训练指标与分类表现总览

### 配置方案保存与导入

- 点击“保存方案”会调用后端导出当前配置到 `configs/saved_presets/`
- 点击“导入方案”可加载已有 JSON 配置并回填至界面状态

## 测试与验证

### Python 单元测试

```bash
pytest
```

当前覆盖：

- 前沿位置编码模块
- SwiGLU 前馈
- Top-k 路由
- MoE 前馈层
- Extensible Transformer / BERT 类模型前向输出
- 配置校验逻辑

### 前端测试

```bash
cd frontend
npm run test -- --run
```

### TypeScript 校验

```bash
cd frontend
npm run check
```

## 常见问题排查

### 1. 提示序列长度不为 4096

- 检查每个 `.txt` 是否确实包含 4096 个数值
- 检查数值之间是否正确以空格或换行分隔

### 2. 验证集准确率异常偏高

- 检查是否绕过了当前数据预处理流程
- 确保标准化只使用训练集统计量

### 3. 启用 MoE 后显存占用过高

- 降低 `batch size`
- 降低 `hiddenDim`
- 减少 `numExperts`
- 将 `topK` 调小

### 4. 前端无法读取后端数据

- 确认 `uvicorn backend.app:app --reload` 已启动
- 确认前端访问的地址为 `http://127.0.0.1:8000`

### 5. Lion 优化器无法直接训练

- 当前后端配置面板会展示该选项
- 现有命令行训练入口优先支持 `adamw` / `sgd`
- 若需要完整训练支持，可在下一阶段扩展优化器注册表和训练器工厂

## 相关文档

- [微调工作台 PRD](file:///c:/Users/yiren/Desktop/Primeton/.trae/documents/微调工作台_PRD.md)
- [微调系统技术架构](file:///c:/Users/yiren/Desktop/Primeton/.trae/documents/微调系统技术架构.md)
