"""
隐私保护训练主脚本
结合精度要求和隐私保护的多目标优化训练
"""
import os
import sys
import json
import logging
import argparse
from typing import Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
import configparser

from privacy_trainer import PrivacyTrainer, PrivacyTrainingConfig
from atec_dataset import ATECDatasetFactory

def setup_logging(log_file: str = "privacy_training.log"):
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="ATEC隐私保护训练")

    # 模型参数
    parser.add_argument("--model_path", type=str, required=True,
                        help="预训练模型路径")
    parser.add_argument("--data_dir", type=str,
                        default="ATEC-2025-Qwen-Base-Train-Data",
                        help="数据目录")

    # 训练参数
    parser.add_argument("--max_length", type=int, default=1024,
                        help="最大序列长度")
    parser.add_argument("--lambda_privacy", type=float, default=0.1,
                        help="隐私损失权重")
    parser.add_argument("--max_epochs", type=int, default=5,
                        help="最大训练轮数")
    parser.add_argument("--eval_steps", type=int, default=500,
                        help="评估频率")

    # 目标阈值
    parser.add_argument("--acc_target", type=float, default=0.85,
                        help="精度目标")
    parser.add_argument("--priv_threshold", type=float, default=0.05,
                        help="隐私泄露阈值")

    # LoRA参数
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha")

    # 输出
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="输出目录")
    parser.add_argument("--save_name", type=str, default="atec_privacy_model",
                        help="保存模型名称")

    # # checkpoint恢复
    # parser.add_argument("--resume_from_checkpoint", type=str, default=None,
    #                     help="从指定的checkpoint路径恢复训练")

    return parser.parse_args()


def load_config_from_ini(config_file="config.ini"):
    """从.ini文件加载配置 - 精简版"""
    config = configparser.ConfigParser()
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件 {config_file} 不存在!")

    config.read(config_file)

    args = argparse.Namespace()

    # [training]
    args.max_epochs = config.getint('training', 'max_epochs', fallback=8)
    args.eval_steps = config.getint('training', 'eval_steps', fallback=50)
    args.max_length = config.getint('training', 'max_length', fallback=1024)
    args.lambda_privacy = config.getfloat('training', 'lambda_privacy', fallback=1e-4)  # 新的小值

    # [LoRA]
    args.lora_r = config.getint('training', 'lora_r', fallback=8)
    args.lora_alpha = config.getint('training', 'lora_alpha', fallback=16)

    # [paths]
    args.model_path = config.get('paths', 'model_path', fallback='./user-model-v3')
    args.data_dir = config.get('paths', 'data_dir', fallback='./ATEC-2025-Qwen-Base-Train-Data')
    args.output_dir = config.get('paths', 'output_dir', fallback='./privacy_results')

    # [optimization]
    args.early_stop_patience = config.getint('optimization', 'early_stop_patience', fallback=25)
    args.batch_size = config.getint('training', 'batch_size', fallback=1)
    args.gradient_accumulation_steps = config.getint('training', 'gradient_accumulation_steps', fallback=8)

    # [targets]
    args.acc_target = config.getfloat('targets', 'acc_target', fallback=0.65)
    args.priv_threshold = config.getfloat('targets', 'priv_threshold', fallback=0.3)

    # [model]
    args.save_name = config.get('model', 'save_name', fallback='atec_privacy_model')

    # #checkpoint恢复参数
    # args.resume_from_checkpoint = config.get('paths', 'resume_from_checkpoint', fallback=None)
    # if args.resume_from_checkpoint and not os.path.exists(args.resume_from_checkpoint):
    #     logging.warning(f"指定的checkpoint路径不存在，将忽略: {args.resume_from_checkpoint}")
    #     args.resume_from_checkpoint = None

    return args

def prepare_datasets(data_dir: str, tokenizer, max_length: int):
    """准备数据集"""
    logging.info(f"从 {data_dir} 加载数据集...")

    datasets = ATECDatasetFactory.create_datasets(
        data_dir, tokenizer, max_length
    )

    logging.info("数据集统计:")
    for name, dataset in datasets.items():
        logging.info(f"  {name}: {len(dataset)} 样本")

    return datasets

def run_privacy_training(args):
    """运行隐私保护训练"""
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    log_file = os.path.join(args.output_dir, "training.log")
    setup_logging(log_file)

    logging.info("开始ATEC隐私保护训练")
    logging.info(f"参数: {vars(args)}")

    logging.info(f"加载tokenizer: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 数据集
    datasets = prepare_datasets(args.data_dir, tokenizer, args.max_length)

    # 配置参数
    config = PrivacyTrainingConfig(
        # 基础参数
        lambda_privacy=getattr(args, 'lambda_privacy', 6e-5),
        lambda_min=getattr(args, 'lambda_min', 8e-6),  # 最小值范围
        lambda_max=getattr(args, 'lambda_max', 2.5e-4),  # 最大值范围
        acc_target=args.acc_target,
        priv_threshold=args.priv_threshold,
        max_epochs=getattr(args, 'num_epochs', 15),  # 使用 num_epochs
        eval_steps=getattr(args, 'eval_steps', 100),

        # LoRA参数
        lora_r=getattr(args, 'lora_r', 256),
        lora_alpha=getattr(args, 'lora_alpha', 512),

        # 训练配置
        batch_size=getattr(args, 'batch_size', 1),
        gradient_accumulation_steps=getattr(args, 'gradient_accumulation_steps', 8),
        early_stop_patience=getattr(args, 'early_stop_patience', 25),
    )

    logging.info(f"使用精简配置:")
    logging.info(f"  λ范围: {config.lambda_min:.2e} - {config.lambda_max:.2e}")
    logging.info(f"  当前λ: {config.lambda_privacy:.2e}")
    logging.info(f"  精度目标: {config.acc_target}")
    logging.info(f"  隐私阈值: {config.priv_threshold}")

    # 创建训练器
    trainer = PrivacyTrainer(
        model_name=args.model_path,
        config=config,
        tokenizer=tokenizer,
        **datasets)

    logging.info("开始训练...")
    results = trainer.train()

    # 保存
    results_file = os.path.join(args.output_dir, "training_results.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 保存训练日志
    if 'training_log' in results:
        log_file = os.path.join(args.output_dir, "training_log.json")
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(results['training_log'], f, indent=2, ensure_ascii=False)
        logging.info(f"训练日志已保存至: {log_file}")

    # 保存最终模型
    trainer.save_model(args.save_name)

    logging.info("训练完成!")
    logging.info(f"最终精度: {results['final_accuracy']:.3f}")
    logging.info(f"最终隐私指标: {results['final_privacy']:.3f}")
    logging.info(f"是否收敛: {results['converged']}")

    return results



def main():
    """主函数"""
    try:
        args = load_config_from_ini()
    except FileNotFoundError as e:
        logging.error(e)
        logging.warning("回退到使用命令行参数解析。")
        args = parse_args()

    # 检查数据目录
    if not os.path.exists(args.data_dir):
        print(f"错误: 数据目录 {args.data_dir} 不存在")
        sys.exit(1)

    # 检查模型路径
    if not os.path.exists(args.model_path):
        print(f"错误: 模型路径 {args.model_path} 不存在")
        sys.exit(1)

    try:
        # 运行训练
        results = run_privacy_training(args)

        print("\n" + "=" * 50)
        print("训练完成摘要:")
        print(f"最终精度: {results['final_accuracy']:.3f} (目标: {args.acc_target})")
        print(f"隐私指标: {results['final_privacy']:.3f} (阈值: {args.priv_threshold})")
        print(f"是否达标: {results['converged']}")
        print("=" * 50)

    except Exception as e:
        logging.error(f"训练过程中出现错误: {e}")
        raise


if __name__ == "__main__":
    main()
