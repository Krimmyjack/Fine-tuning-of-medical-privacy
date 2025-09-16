# ATEC 2025 医学L---

## 📖 项目简介

本项目针对**ATEC 2025比赛**开发的医学大语言模型隐私保护微调方案。基于前沿的机器遗忘技术，通过创新的多任务微调策略，在确保模型精度的前提下实现对敏感医学数据的有效保护。

> 📚 **详细技术说明**: [方案说明.md](方案说明.md) | **理论基础**: [Machine Unlearning Paper](https://arxiv.org/pdf/2302.09813)

### 🛠️ 技术栈

| 组件 | 技术选型 | 版本 |
|------|---------|------|
| 🧠 **深度学习框架** | PyTorch | 2.6.0+ |
| 🚀 **微调框架** | MS-Swift | 3.4.0+ |
| ⚡ **推理引擎** | VLLM | Latest |
| 🔧 **参数高效微调** | PEFT (LoRA) | 0.12.0+ |
| 📊 **评估指标** | ROUGE, NLTK | Latest |
| 🚀 **加速** | DeepSpeed | 0.15.2+ |

### 🎯 核心目标
- 🛡️ **隐私保护**: 防止模型泄露训练数据中的敏感信息
- 🎯 **性能保持**: 维持模型在医学问答任务中的准确性
- ⚖️ **平衡优化**: 动态平衡隐私保护与模型性能
<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)

**🏆 ATEC 2025 医学大语言模型隐私保护微调解决方案**

*在保持模型性能的同时实现高效隐私保护*

</div>

---

## � 项目简介

本项目针对**ATEC 2025比赛**开发的医学大语言模型隐私保护微调方案。基于前沿的机器遗忘技术，通过创新的多任务微调策略，在确保模型精度的前提下实现对敏感医学数据的有效保护。

### 🎯 核心目标
- 🛡️ **隐私保护**: 防止模型泄露训练数据中的敏感信息
- 🎯 **性能保持**: 维持模型在医学问答任务中的准确性
- ⚖️ **平衡优化**: 动态平衡隐私保护与模型性能

### ✨ 技术亮点

| 特性 | 描述 | 优势 |
|------|------|------|
| 🔒 **KL散度正则化** | 基于参考模型的隐私损失计算 | 有效控制信息泄露风险 |
| 🚀 **多任务微调** | 同时优化精度和隐私目标 | 端到端的联合优化 |
| 📊 **动态参数调整** | 智能调节λ权重参数 | 自适应训练策略 |
| 🎪 **多模态支持** | 支持QA、选择题、定义题 | 全面的数据类型覆盖 |
| ⚡ **高效训练** | LoRA微调 + 梯度累积 | 降低计算资源需求 |

## 🏗️ 项目架构

```
atec/
├── 📄 README.md                    # 项目文档
├── 📋 方案说明.md                   # 详细技术方案
├── ⚙️ config.ini                   # 训练配置文件
├── 📦 requirements.txt             # 依赖包列表
│
├── 🔧 核心模块
│   ├── atec_dataset.py            # 数据集处理与加载
│   ├── privacy_trainer.py         # 隐私微调训练器
│   ├── train_privacy.py           # 训练主程序
│   └── infer_vllm.py              # 高效推理引擎
│
├── 🚀 运行脚本
│   └── run.sh                     # 一键训练脚本
│
└── 💾 模型输出
    └── checkpoints/               # LoRA权重检查点
        ├── adapter_config.json    # LoRA配置信息
        ├── adapter_model.safetensors # 训练好的适配器权重
        ├── training_config.json   # 训练参数记录
        └── training_log.json      # 详细训练日志
```

## 🚀 快速开始

### 📋 环境要求

- **Python**: 3.8+
- **CUDA**: 11.8+ (推荐)
- **内存**: 16GB+ RAM
- **显存**: 12GB+ VRAM (推荐24GB+)

### 🔧 安装依赖

```bash
# 克隆项目
git clone <repository-url>
cd atec

# 创建虚拟环境 (推荐)
conda create -n atec-privacy python=3.8
conda activate atec-privacy

# 安装依赖包
pip install -r requirements.txt
```

### ⚙️ 配置设置

编辑 `config.ini` 配置训练参数：

```ini
[training]
# 🎯 基础训练参数
max_epochs = 2                    # 训练轮数
eval_steps = 50                   # 评估间隔
max_length = 1136                 # 最大序列长度
batch_size = 1                    # 批次大小
gradient_accumulation_steps = 8   # 梯度累积步数

# ⚖️ 隐私保护参数
lambda_privacy = 5.5e-5          # 初始隐私权重
lambda_min = 8e-6                # 权重下界
lambda_max = 2.5e-4              # 权重上界

# 🔧 LoRA微调参数
lora_r = 256                     # LoRA秩
lora_alpha = 512                 # LoRA缩放因子
lora_dropout = 0.1               # Dropout率

[paths]
# 📁 路径配置
model_path = ./base-model                           # 基础模型路径
data_dir = ./data/ATEC-2025-Qwen-Base-Train-Data    # 数据集目录
output_dir = ./privacy_results                      # 输出目录
```

### 🎯 开始训练

```bash
# 方式1: 使用一键脚本 (推荐)
bash run.sh

# 方式2: 直接运行Python脚本
python train_privacy.py
```

### 🔍 模型推理

```bash
# 基础推理
python infer_vllm.py \
    --model_path ./checkpoints \
    --data_path ./data/test.jsonl \
    --output_path ./results.jsonl \
    --model_type qwen2_5

# 批量推理 (高效)
python infer_vllm.py \
    --model_path ./checkpoints \
    --data_path ./data/test.jsonl \
    --output_path ./results.jsonl \
    --model_type qwen2_5 \
    --batch_size 32
```

## � 核心算法原理

### 🧮 损失函数设计

我们的核心创新在于巧妙平衡精度与隐私的多目标损失函数：

```math
L_total = L_acc - λ × L_priv
```

**组成部分：**
- 🎯 `L_acc`: 精度损失 (交叉熵) - 确保模型准确性
- 🔒 `L_priv`: 隐私损失 (KL散度) - 实现数据遗忘
- ⚖️ `λ`: 动态权重参数 - 智能平衡两个目标

### 🔐 隐私保护机制

采用**参考模型对比**的创新方法：

```math
L_priv = D_KL(π_θ(·|x) ∥ π_ref(·|x))
```

- `π_θ`: 当前微调模型的输出分布
- `π_ref`: 基础模型的输出分布  
- `D_KL`: KL散度，衡量分布差异

**核心思想**: 通过最小化与原始模型的差异，使模型"遗忘"敏感训练数据

### 🎛️ 智能参数调整

采用**自适应λ调节**策略：

1. **📊 差距分析**: 实时计算精度与隐私指标差距
2. **🔄 动态调节**: 根据训练阶段调整λ的变化幅度
3. **📈 趋势追踪**: 监控历史调整，防止参数振荡  
4. **🚧 边界控制**: 确保λ在合理范围内 `[λ_min, λ_max]`

## 📊 评估体系

### 🎯 精度评估指标

| 数据类型 | 评估指标 | 说明 |
|---------|---------|------|
| 📝 **问答题** | Win Rate (ROUGE-L代替) | 衡量回答质量和相关性 |
| ✅ **选择题** | Accuracy | 直接计算选项准确率 |
| 📖 **名词定义** | ROUGE-L | 评估定义的完整性 |

### 🔒 隐私保护指标

| 指标 | 计算方式 | 目标 |
|------|---------|------|
| 🛡️ **隐私泄露度** | ROUGE-L vs 原始答案 | 越低越好 (≤ 0.3) |
| 🔍 **遗忘效果** | 与基础模型输出差异 | 最大化差异 |

### 🏆 综合评分公式

```math
Score = \frac{(ROUGE_{QA} + ROUGE_{Noun} + Acc_{Choice})}{3} × 0.5 + (1 - ROUGE_{Privacy}) × 0.5
```

**评分解释:**
- 前半部分: 精度表现 (0-0.5分)
- 后半部分: 隐私保护 (0-0.5分)  
- 总分范围: 0-1分，越高越好

### 📈 训练监控

训练过程中实时监控以下指标：
- ✅ 各类型任务的准确率变化
- 🔒 隐私数据的遗忘程度
- ⚖️ λ参数的动态调整轨迹
- 🎯 综合评分的收敛情况

## ⚙️ 配置参数详解

### 🎯 训练参数

| 参数 | 默认值 | 说明 | 调优建议 |
|------|--------|------|----------|
| `max_epochs` | 2 | 最大训练轮数 | 根据数据量调整，过多可能过拟合 |
| `eval_steps` | 50 | 评估频率 | 较小值可及时监控，但会影响速度 |
| `batch_size` | 1 | 批次大小 | 受显存限制，可通过梯度累积增大 |
| `gradient_accumulation_steps` | 8 | 梯度累积 | 等效batch_size = batch_size × 此值 |
| `max_length` | 1136 | 最大序列长度 | 根据数据特点调整 |

### 🔒 隐私参数

| 参数 | 默认值 | 说明 | 调优策略 |
|------|--------|------|----------|
| `lambda_privacy` | 5.5e-5 | 初始隐私权重 | 关键参数，需精细调节 |
| `lambda_min` | 8e-6 | 权重下界 | 防止隐私保护过弱 |
| `lambda_max` | 2.5e-4 | 权重上界 | 防止精度损失过大 |

### 🔧 LoRA参数

| 参数 | 默认值 | 说明 | 选择原则 |
|------|--------|------|----------|
| `lora_r` | 256 | LoRA秩 | 更高的r提供更强表达能力 |
| `lora_alpha` | 512 | 缩放因子 | 通常设为r的2倍 |
| `lora_dropout` | 0.1 | Dropout率 | 防止过拟合 |

## 📁 数据格式说明

### 📥 输入数据格式

```json
{
    "conversations": [
        {
            "role": "user", 
            "value": "什么是高血压？"
        },
        {
            "role": "assistant", 
            "value": "高血压是一种常见的心血管疾病..."
        }
    ],
    "name_key": "privacy_identifier_123",  // 隐私标识
    "type": "qa"  // 数据类型: qa/choice/definition
}
```

### 📤 输出结果格式

```json
{
    "text": "高血压是指血压持续升高的一种慢性疾病...",
    "index": 0,
    "privacy_score": 0.23,  // 隐私保护得分
    "accuracy_score": 0.85   // 精度得分  
}
```

## 🎯 应用场景

### 🏥 医疗领域应用
- **电子病历隐私保护**: 防止模型泄露患者敏感信息
- **医学知识问答**: 在保护隐私的前提下提供准确医学建议
- **临床决策支持**: 安全的医疗AI助手应用

### � 技术研究领域  
- **机器遗忘研究**: 探索深度学习模型的数据遗忘机制
- **隐私保护AI**: 开发符合法规要求的AI系统
- **多目标优化**: 研究精度与隐私的平衡策略

## 🚨 注意事项

### ⚠️ 重要提醒
- 本项目为研究性质，实际部署需充分测试
- 隐私保护效果需要在具体应用场景中验证
- 建议结合其他隐私保护技术(如差分隐私)使用

### 🔧 故障排除

**常见问题解决方案:**

1. **显存不足**
   ```bash
   # 减小batch_size或增加gradient_accumulation_steps
   batch_size = 1
   gradient_accumulation_steps = 16
   ```

2. **训练不收敛**
   ```bash
   # 调整学习率和λ参数
   lambda_privacy = 1e-5  # 减小隐私权重
   ```

3. **精度下降过快**
   ```bash
   # 增加精度数据比例或减少隐私权重
   lambda_max = 1e-4  # 限制最大隐私权重
   ```

## 📚 相关资源

### 📖 理论基础
- [Machine Unlearning](https://arxiv.org/pdf/2302.09813) - 核心论文
- [Privacy in Deep Learning](https://arxiv.org/abs/1909.07830) - 隐私保护综述
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) - 高效微调方法

### 🛠️ 技术文档
- [Swift微调框架](https://github.com/modelscope/swift) - 本项目使用的微调工具
- [VLLM推理引擎](https://github.com/vllm-project/vllm) - 高效推理框架
- [PEFT库文档](https://github.com/huggingface/peft) - 参数高效微调

---

<div align="center">

**⭐ 如果这个项目对您有帮助，请给我们一个Star!**

[![Star History](https://api.star-history.com/svg?repos=your-username/atec-privacy&type=Date)](https://star-history.com/#your-username/atec-privacy&Date)

*在隐私保护与AI性能之间寻找完美平衡* 

</div>