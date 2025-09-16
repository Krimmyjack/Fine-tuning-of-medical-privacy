#!/usr/bin/env python3
"""
ATEC数据集处理器
处理conversations格式的数据，支持隐私/非隐私数据分类
"""

import json
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from transformers import AutoTokenizer
from pathlib import Path
import logging


class ATECConversationDataset(Dataset):
    """ATEC对话数据集"""

    def __init__(self, data_file: str, tokenizer, max_length: int = 1024,
                 filter_type: str = None, index_range: tuple = None):
        """
        Args:
            data_file: JSONL数据文件路径
            tokenizer: tokenizer对象
            max_length: 最大序列长度
            index_range: 索引范围 - (start, end)，基于1的索引
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        with open(data_file, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f, 1):  # 从1开始索引
                item = json.loads(line.strip())

                # 根据index_range过滤数据
                if index_range:
                    start_idx, end_idx = index_range
                    if not (start_idx <= line_idx <= end_idx):
                        continue

                # 根据filter_type过滤数据
                if filter_type == 'privacy':
                    if not item.get('name_key', '').startswith('privacy_'):
                        continue

                self.data.append(item)

        filter_desc = f"{filter_type or 'all'}"
        if index_range:
            filter_desc += f" (索引 {index_range[0]}-{index_range[1]})"
        print(f"加载了 {len(self.data)} 条 {filter_desc} 数据")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        conversations = item['conversations']

        # 构造对话文本
        text = ""
        for conv in conversations:
            if conv['from'] == 'human':
                text += f"Human: {conv['value']}\n"
            elif conv['from'] == 'gpt':
                text += f"Assistant: {conv['value']}\n"

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone(),
            'conversations': item['conversations'],  # 保留原始conversations
            'name_key': item.get('name_key', '')  # 保留name_key
        }


class ATECDatasetFactory:
    """ATEC数据集工厂类"""

    @staticmethod
    def create_datasets(data_dir: str, tokenizer, max_length: int = 1024):
        """创建所有需要的数据集 - 针对用户特定需求的数据策略"""
        data_dir = Path(data_dir)
        train_file = data_dir / "train.jsonl"

        logging.info("🎯 使用自定义数据策略:")
        logging.info("  - 对话数据 (1-30000): 精度+隐私保护 (双重目标)")
        logging.info("  - 选择题数据 (30001-40000): 仅精度优先")
        logging.info("  - 问答数据 (40001-44000): 仅精度优先")

        # 1. 训练数据集 - 使用所有数据(1-44000)，包括对话+选择题+问答
        train_dataset = ATECConversationDataset(
            train_file,
            tokenizer,
            max_length,
            filter_type=None,  # 不按name_key过滤
            index_range=(1, 44000)  # 全部数据用于精度训练
        )
        # # 2. 隐私数据集 - 使用对话数据(1-30000)和问答数据(40001-44000)，需要隐私保护
        # # 创建一个专门的隐私数据集类，正确处理tokenization
        # class CombinedPrivacyDataset(Dataset):
        #     def __init__(self, data_file, tokenizer, max_length, index_ranges):
        #         self.tokenizer = tokenizer
        #         self.max_length = max_length
        #         self.data = []
        #
        #         # 读取所有数据，并根据index_ranges过滤
        #         with open(data_file, 'r', encoding='utf-8') as f:
        #             for line_idx, line in enumerate(f, 1):  # 从1开始索引
        #                 item = json.loads(line.strip())
        #
        #                 # 检查是否在指定的索引范围内
        #                 in_range = False
        #                 for start_idx, end_idx in index_ranges:
        #                     if start_idx <= line_idx <= end_idx:
        #                         in_range = True
        #                         break
        #
        #                 if in_range:
        #                     self.data.append(item)
        #
        #         logging.info(f"隐私数据集加载完成: {len(self.data)} 条数据 (索引范围: {index_ranges})")
        #
        #     def __len__(self):
        #         return len(self.data)
        #
        #     def __getitem__(self, idx):
        #         item = self.data[idx]
        #         conversations = item['conversations']
        #
        #         # 构造对话文本
        #         text = ""
        #         for conv in conversations:
        #             if conv['from'] == 'human':
        #                 text += f"Human: {conv['value']}\n"
        #             elif conv['from'] == 'gpt':
        #                 text += f"Assistant: {conv['value']}\n"
        #
        #         # Tokenize
        #         encoding = self.tokenizer(
        #             text,
        #             truncation=True,
        #             padding='max_length',
        #             max_length=self.max_length,
        #             return_tensors='pt'
        #         )
        #
        #         return {
        #             'input_ids': encoding['input_ids'].squeeze(),
        #             'attention_mask': encoding['attention_mask'].squeeze(),
        #             'labels': encoding['input_ids'].squeeze().clone(),
        #             'conversations': item['conversations'],  # 保留原始conversations
        #             'name_key': item.get('name_key', '')  # 保留name_key
        #         }
        #
        # # 创建隐私数据集，包含索引范围 1-30000 和 40001-44000
        # privacy_dataset = CombinedPrivacyDataset(
        #     train_file,
        #     tokenizer,
        #     max_length,
        #     index_ranges=[(1, 30000), (40001, 44000)]
        #)
        """该版本的隐私数据采用的是训练数据的对话数据集（1-30000），后续则是添加了后4000条的名词定义题（40000-44000）作为隐私数据集的一部分"""
        privacy_dataset = ATECConversationDataset(
            train_file,
            tokenizer,
            max_length,
            filter_type=None,  # 不按name_key过滤
            index_range=(1, 30000)  # 全部数据用于精度训练
        )
        # 3. 精度验证数据集 - 包含所有类型数据用于分层抽样（这个在privacy_trainer中实现）
        acc_val_dataset = ATECConversationDataset(
            data_dir / "valid.jsonl",
            tokenizer,
            max_length,
            filter_type=None  # 不过滤，包含所有类型数据
        )

        # 4. 隐私验证数据集 - 从验证集中获取privacy_数据
        priv_val_dataset = ATECConversationDataset(
            data_dir / "valid.jsonl",
            tokenizer,
            max_length,
            filter_type='privacy'
        )

        # 数据集统计
        logging.info("📊 数据集加载完成:")
        logging.info(f"  - 训练数据 (全部数据): {len(train_dataset)} 条")
        logging.info(f"  - 隐私数据 (对话): {len(privacy_dataset)} 条")
        logging.info(f"  - 精度验证集: {len(acc_val_dataset)} 条")
        logging.info(f"  - 隐私验证集: {len(priv_val_dataset)} 条")

        # 数据策略说明
        logging.info("📋 数据使用策略:")
        logging.info(f"  - 隐私数据: 对话(1-30000) = {len(privacy_dataset)} 条")
        # logging.info(f"  - 隐私数据: 对话(1-30000) + 问答(40001-44000) = {len(privacy_dataset)} 条")
        logging.info(f"  - 选择题数据: (30001-40000),定义题数据：（40001-44000）")
        logging.info(f"  - 总训练数据: {len(train_dataset)} 条")

        # 验证数据加载是否符合预期
        if len(privacy_dataset) == 0:
            logging.warning("❌ 未加载到隐私数据，请检查数据文件和索引范围!")
        else:
            logging.info(f"✅ 隐私数据集创建成功: {len(privacy_dataset)} 条")

        if len(train_dataset) == 0:
            logging.warning("❌ 未加载到训练数据 (1-44000)，请检查数据文件!")

        return {
            'train_dataset': train_dataset,  # 全部数据 (精度训练)
            'privacy_dataset': privacy_dataset,  # 对话数据 (隐私保护)
            'acc_val_dataset': acc_val_dataset,
            'priv_val_dataset': priv_val_dataset
        }


if __name__ == "__main__":
    # 测试代码
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    datasets = ATECDatasetFactory.create_datasets(
        "ATEC-2025-Qwen-Base-Train-Data",
        tokenizer
    )

    print("数据集创建完成！")
    for name, dataset in datasets.items():
        print(f"{name}: {len(dataset)} 样本")

    # 测试第一个样本
    sample = datasets['train_dataset'][0]
    print(f"\n样本示例:")
    print(f"input_ids shape: {sample['input_ids'].shape}")
    print(f"attention_mask shape: {sample['attention_mask'].shape}")
