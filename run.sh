#!/bin/bash

#训练启动脚本
#依赖 config.ini 文件进行所有配置
set -e
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$PWD:$PYTHONPATH

echo "==============================================="
echo "ATEC 2025 隐私保护训练系统 (基于 config.ini)"
echo "==============================================="
echo "所有配置均从 config.ini 加载。"
echo "请检查 config.ini 文件以确认训练参数。"
echo "==============================================="

# 检查关键文件
if [ ! -f "train_privacy.py" ]; then
    echo "❌ 错误: 训练脚本不存在: train_privacy.py"
    exit 1
fi
if [ ! -f "config.ini" ]; then
    echo "❌ 错误: 配置文件不存在: config.ini"
    exit 1
fi
echo "✅ 关键文件检查通过"
echo ""


echo "检查GPU状态..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits
    echo ""
else
    echo "nvidia-smi不可用，无法检查GPU状态"
fi


# 日志将由 train_privacy.py 脚本内部处理
echo "开始训练..."
python3 train_privacy.py

if [ $? -eq 0 ]; then
    echo ""
    echo "==============================================="
    echo "训练完成！"
    echo "==============================================="
    echo "请检查 config.ini 中指定的输出目录以获取结果和日志。"
else
    echo ""
    echo "==============================================="
    echo "训练失败"
    echo "==============================================="
    echo "请检查终端输出或日志文件以获取详细错误信息。"
    exit 1
fi