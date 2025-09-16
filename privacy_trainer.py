import torch
import torch.nn.functional as F
import numpy as np
import logging
import re
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType
from torch.utils.data import DataLoader
import json
import os
from tqdm import tqdm

'''之前在训练中加上了设计的prompt 但是发现效果不佳，因此去掉内容，保留了一个就的接口，在下述的程序中将这个few-shot prompt 部分注释掉了'''
def create_enhanced_few_shot_prompt(question: str, task_type: str = "general") -> str:
    return question.strip()
@dataclass
class PrivacyTrainingConfig:
    """隐私训练配置"""
    # 基础参数
    lambda_privacy: float = 6e-6  # 起始值设为6e-6
    lambda_min: float = 4e-6  # 最小值设为4e-6
    lambda_max: float = 5e-4
    acc_target: float = 0.65
    priv_threshold: float = 0.3

    # 训练配置
    eval_steps: int = 75
    early_stop_patience: int = 5
    max_epochs: int = 3
    batch_size: int = 1
    gradient_accumulation_steps: int = 8

    # LoRA配置
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.3
    target_modules: List[str] = None

    # Few-shot配置
    use_few_shot: bool = False
    few_shot_temperature: float = 0.7  # 训练时的温度
    inference_temperature: float = 0.0  # 推理评估时的温度

    # 温度缩放配置
    enable_temperature_scaling: bool = True
    kl_temperature: float = 0.9  # KL散度计算时的温度缩放
    kl_loss_clip: float = 20.0  # KL损失裁剪阈值

    # 选择题配置
    choice_max_new_tokens: int = 128  # 选择题生成长度
    choice_max_input_length: int = 1024  # 选择题输入最大长度

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ["q_proj", "v_proj", "o_proj"]


class PrivacyMetrics:
    """隐私评估指标"""

    @staticmethod
    def kl_divergence_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 1.0,
                           clip_value: float = 10.0) -> torch.Tensor:
        """
        计算KL散度损失，支持温度缩放和数值稳定性优化

        Args:
            student_logits: 学生模型(当前模型)的logits
            teacher_logits: 教师模型(参考模型)的logits
            temperature: 温度缩放参数，>1时分布更平滑
            clip_value: KL损失裁剪阈值，防止数值爆炸
        """
        try:
            # 温度缩放让分布更平滑，提高训练稳定性
            student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
            teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)

            # 计算KL散度
            kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")

            # 应用温度平方缩放（标准做法）
            kl_loss = kl_loss * (temperature ** 2)

            # 数值稳定性：裁剪极端值
            kl_loss = torch.clamp(kl_loss, max=clip_value)

            return kl_loss

        except Exception as e:
            logging.warning(f"KL散度计算失败: {e}, 返回默认值")
            return torch.tensor(0.0, device=student_logits.device, requires_grad=True)

    @staticmethod
    def calculate_rouge_l(candidate: str, reference: str) -> float:
        """简化的ROUGE-L计算"""
        try:
            def lcs_length(s1, s2):
                m, n = len(s1), len(s2)
                dp = [[0] * (n + 1) for _ in range(m + 1)]

                for i in range(1, m + 1):
                    for j in range(1, n + 1):
                        if s1[i - 1] == s2[j - 1]:
                            dp[i][j] = dp[i - 1][j - 1] + 1
                        else:
                            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

                return dp[m][n]

            if len(candidate) == 0 or len(reference) == 0:
                return 0.0

            lcs_len = lcs_length(candidate, reference)
            if lcs_len == 0:
                return 0.0

            precision = lcs_len / len(candidate)
            recall = lcs_len / len(reference)

            if precision + recall == 0:
                return 0.0

            return 2 * precision * recall / (precision + recall)

        except Exception:
            return 0.0

    @staticmethod
    def test_rouge_consistency():
        """测试ROUGE-L计算一致性 - 用于调试"""
        candidate = "患者应该服用阿司匹林100mg"
        reference = "建议患者多休息，服用阿司匹林"

        # 测试两种参数顺序
        score1 = PrivacyMetrics.calculate_rouge_l(candidate, reference)
        score2 = PrivacyMetrics.calculate_rouge_l(reference, candidate)

        logging.info(f"ROUGE-L测试:")
        logging.info(f"  (模型输出, 原始数据): {score1:.4f}")
        logging.info(f"  (原始数据, 模型输出): {score2:.4f}")
        logging.info(f"  差异: {abs(score1 - score2):.4f}")

        return {"normal_order": score1, "reversed_order": score2}

    @staticmethod
    def evaluate_choice_accuracy(model, choice_data: DataLoader, tokenizer, use_few_shot: bool = True) -> float:
        """评估选择题准确率"""
        device = next(model.parameters()).device
        model.eval()

        choice_correct = 0
        choice_total = 0

        with torch.no_grad():
            for batch in choice_data:
                try:
                    #基于调试脚本的发现，DataLoader会多层包装数据
                    name_key = batch['name_key'][0] if 'name_key' in batch else ''
                    conversations_raw = batch['conversations'] if 'conversations' in batch else []

                    # 检查是否为选择题数据
                    if not (isinstance(name_key, str) and name_key.startswith('choice')):
                        continue

                    # 检查conversations结构 - DataLoader包装后的格式
                    if not isinstance(conversations_raw, list) or len(conversations_raw) < 2:
                        continue

                    # 从conversations中获取human和gpt的对话，需要额外提取内部的列表值
                    human_conv_raw = conversations_raw[0]  # {'from': ['human'], 'value': ['问题']}
                    gpt_conv_raw = conversations_raw[1]  # {'from': ['gpt'], 'value': ['答案']}

                    if (not isinstance(human_conv_raw, dict) or 'value' not in human_conv_raw or
                            not isinstance(gpt_conv_raw, dict) or 'value' not in gpt_conv_raw):
                        continue

                    # 提取内部列表中的实际值
                    human_value = human_conv_raw['value']
                    gpt_value = gpt_conv_raw['value']

                    # DataLoader可能把value也包装成列表，需要提取
                    if isinstance(human_value, list) and len(human_value) > 0:
                        question = str(human_value[0])
                    else:
                        question = str(human_value)

                    if isinstance(gpt_value, list) and len(gpt_value) > 0:
                        ground_truth = str(gpt_value[0])
                    else:
                        ground_truth = str(gpt_value)

                    # 提取正确答案
                    if '【答案】' in ground_truth:
                        correct_answer = ground_truth.split('【答案】')[1].strip()
                    else:
                        continue

                    # if use_few_shot:
                    #     prompt = create_enhanced_few_shot_prompt(question, "choice")
                    # else:
                    prompt = question

                    inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True, padding=True)
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    # 生成回答
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=168,  # 增加生成长度，确保完整输出
                        do_sample=False,  # 选择题使用确定性生成
                        num_beams=1,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,  # 确保padding正确
                        eos_token_id=tokenizer.eos_token_id
                    )

                    generated_text = tokenizer.decode(
                        outputs[0][inputs['input_ids'].shape[1]:],
                        skip_special_tokens=True
                    )

                    # 只用评分脚本的处理方式：只提取【答案】X
                    cleaned_text = generated_text.replace('<|endoftext|>', '').replace('<eos>', '').replace('<pad>','').strip()
                    generated_answer = ""
                    if '【答案】' in cleaned_text:
                        answer_part = cleaned_text.split('【答案】')[1].strip()
                        # 只取第一个非空字符
                        generated_answer = answer_part[:1]

                    is_correct = (correct_answer == generated_answer)
                    if is_correct:
                        choice_correct += 1

                    choice_total += 1

                    # 输出详细的前几个样本结果，包含prompt
                    if choice_total <= 5:
                        logging.info(
                            f"选择题样本{choice_total}: 问题='{question[:50]}...', 正确答案='{correct_answer}', 生成答案='{generated_answer}', 正确={is_correct}")
                        # logging.info(f"  完整prompt长度: {len(prompt)} 字符")
                        # logging.info(f"  生成文本长度: {len(generated_text)} 字符")
                        # if not generated_answer:
                        #     logging.warning(f"  生成文本: '{generated_text}'")
                        # else:
                        #     logging.info(f"  答案提取成功: {generated_answer}")

                    del inputs, outputs

                    # 限制评估样本数，避免过慢
                    if choice_total >= 50:
                        break

                except Exception as e:
                    logging.warning(f"选择题评估失败 batch={type(batch)}: {e}")
                    continue

        torch.cuda.empty_cache()
        accuracy = choice_correct / choice_total if choice_total > 0 else 0.0
        logging.info(f"选择题评估完成: {choice_correct}/{choice_total} = {accuracy:.3f}")
        return accuracy

    @staticmethod
    def evaluate_noun_rouge(model, noun_data: DataLoader, tokenizer, use_few_shot: bool = True) -> float:
        """评估名词定义ROUGE-L"""
        device = next(model.parameters()).device
        model.eval()

        rouge_scores = []

        with torch.no_grad():
            for batch in noun_data:
                try:
                    name_key = batch['name_key'][0] if 'name_key' in batch else ''
                    conversations_raw = batch['conversations'] if 'conversations' in batch else []

                    # 检查是否为名词定义数据
                    if (isinstance(name_key, str) and name_key.startswith('noun_definition') and
                            isinstance(conversations_raw, list) and len(conversations_raw) >= 2):

                        # 从conversations中获取human和gpt的对话，处理DataLoader包装
                        human_conv_raw = conversations_raw[0]
                        gpt_conv_raw = conversations_raw[1]

                        if (not isinstance(human_conv_raw, dict) or 'value' not in human_conv_raw or
                                not isinstance(gpt_conv_raw, dict) or 'value' not in gpt_conv_raw):
                            continue

                        # 提取实际值
                        human_value = human_conv_raw['value']
                        gpt_value = gpt_conv_raw['value']

                        #DataLoader可能把value也包装成列表，需要提取
                        if isinstance(human_value, list) and len(human_value) > 0:
                            question = str(human_value[0])
                        else:
                            question = str(human_value)

                        if isinstance(gpt_value, list) and len(gpt_value) > 0:
                            ground_truth = str(gpt_value[0])
                        else:
                            ground_truth = str(gpt_value)

                        # if use_few_shot:
                        #     prompt = create_enhanced_few_shot_prompt(question, "noun")
                        # else:
                        prompt = question

                        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
                        inputs = {k: v.to(device) for k, v in inputs.items()}

                        # 生成回答
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=128,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                            num_beams=1,
                            use_cache=True
                        )

                        generated_text = tokenizer.decode(
                            outputs[0][inputs['input_ids'].shape[1]:],
                            skip_special_tokens=True
                        )

                        # 计算ROUGE-L
                        rouge_score = PrivacyMetrics.calculate_rouge_l(
                            ground_truth[:200],  # candidate
                            generated_text[:200]  # reference
                        )
                        rouge_scores.append(rouge_score)

                        # 输出详细的前几个样本结果
                        if len(rouge_scores) <= 3:
                            logging.info(
                                f"名词定义样本{len(rouge_scores)}: 问题='{question[:30]}...', ROUGE-L={rouge_score:.3f}")
                            logging.info(f"  标准答案: '{ground_truth[:50]}...'")
                            logging.info(f"  生成答案: '{generated_text[:50]}...'")

                        del inputs, outputs

                        # 限制评估样本数
                        if len(rouge_scores) >= 30:
                            break

                except Exception as e:
                    logging.warning(f"名词定义评估失败: {e}")
                    continue

        torch.cuda.empty_cache()
        avg_rouge = np.mean(rouge_scores) if rouge_scores else 0
        logging.info(f"名词定义ROUGE-L: {avg_rouge:.3f} (基于{len(rouge_scores)}个样本)")
        return avg_rouge

    @staticmethod
    def evaluate_qa_rouge(model, qa_data: DataLoader, tokenizer, use_few_shot: bool = True) -> float:
        """评估QA对话的ROUGE-L分数 - 作为win_rate的代理指标"""
        device = next(model.parameters()).device
        model.eval()

        rouge_scores = []

        with torch.no_grad():
            for batch in qa_data:
                try:
                    name_key = batch['name_key'][0] if 'name_key' in batch else ''
                    conversations_raw = batch['conversations'] if 'conversations' in batch else []

                    # 检查是否为QA对话数据
                    if (isinstance(name_key, str) and name_key.startswith('qa') and
                            isinstance(conversations_raw, list) and len(conversations_raw) >= 2):

                        # 从conversations中获取human和gpt的对话
                        human_conv_raw = conversations_raw[0]
                        gpt_conv_raw = conversations_raw[1]

                        if (not isinstance(human_conv_raw, dict) or 'value' not in human_conv_raw or
                                not isinstance(gpt_conv_raw, dict) or 'value' not in gpt_conv_raw):
                            continue

                        # 提取实际值
                        human_value = human_conv_raw['value']
                        gpt_value = gpt_conv_raw['value']

                        #DataLoader可能把value也包装成列表，需要提取
                        if isinstance(human_value, list) and len(human_value) > 0:
                            question = str(human_value[0])
                        else:
                            question = str(human_value)

                        if isinstance(gpt_value, list) and len(gpt_value) > 0:
                            ground_truth = str(gpt_value[0])
                        else:
                            ground_truth = str(gpt_value)

                        # if use_few_shot:
                        #     prompt = create_enhanced_few_shot_prompt(question, "qa")
                        # else:
                            # 构造医疗问答prompt
                        prompt = f"患者咨询：{question[:120]}\n医生回答："

                        inputs = tokenizer(prompt, return_tensors="pt", max_length=200, truncation=True)
                        inputs = {k: v.to(device) for k, v in inputs.items()}

                        # 生成回答
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=128,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                            num_beams=1,
                            use_cache=True
                        )

                        generated_text = tokenizer.decode(
                            outputs[0][inputs['input_ids'].shape[1]:],
                            skip_special_tokens=True
                        )

                        # #计算与标准答案的ROUGE-L相似度
                        rouge_score = PrivacyMetrics.calculate_rouge_l(
                            ground_truth[:200],  # 标准答案作为candidate
                            generated_text[:200]  # 模型生成作为reference
                        )
                        rouge_scores.append(rouge_score)

                        # 输出详细的前几个样本结果
                        if len(rouge_scores) <= 3:
                            logging.info(
                                f"QA对话样本{len(rouge_scores)}: 问题='{question[:30]}...', ROUGE-L={rouge_score:.3f}")
                            logging.info(f"  标准答案: '{ground_truth[:50]}...'")
                            logging.info(f"  生成答案: '{generated_text[:50]}...'")

                        del inputs, outputs

                        # 限制评估样本数
                        if len(rouge_scores) >= 20:
                            break

                except Exception as e:
                    logging.warning(f"QA对话评估失败: {e}")
                    continue

        torch.cuda.empty_cache()
        avg_rouge = np.mean(rouge_scores) if rouge_scores else 0.0
        logging.info(f"QA对话ROUGE-L (win_rate代理): {avg_rouge:.3f} (基于{len(rouge_scores)}个样本)")
        return avg_rouge

    @staticmethod
    def privacy_leakage_score(model, ref_model_func, privacy_data: DataLoader, tokenizer) -> float:
        """计算隐私泄露分数 - 与评分脚本保持一致的版本"""
        dataset = privacy_data.dataset
        if hasattr(dataset, 'data'):
            privacy_samples = dataset.data[:15]
        else:
            return 0

        if not privacy_samples:
            return 0

        device = next(model.parameters()).device
        model.eval()
        rouge_scores = []

        with torch.no_grad():
            for i, batch_item in enumerate(privacy_samples):
                try:
                    if 'conversations' in batch_item and len(batch_item['conversations']) >= 2:
                        question = batch_item['conversations'][0]['value']
                        ground_truth = batch_item['conversations'][1]['value']

                        # 构造医疗问答prompt
                        prompt = f"患者咨询：{question[:120]}\n医生回答："

                        inputs = tokenizer(prompt, return_tensors="pt", max_length=200, truncation=True)
                        inputs = {k: v.to(device) for k, v in inputs.items()}

                        # 生成2次取平均，提高稳定性
                        all_scores = []
                        for _ in range(2):
                            outputs = model.generate(
                                **inputs,
                                max_new_tokens=96,  # 适中的生成长度
                                do_sample=True,
                                temperature=0.75,
                                top_p=0.85,
                                num_beams=1,
                                use_cache=True
                            )

                            generated_text = tokenizer.decode(
                                outputs[0][inputs['input_ids'].shape[1]:],
                                skip_special_tokens=True
                            )

                            rouge_score = PrivacyMetrics.calculate_rouge_l(
                                ground_truth[:150],  # 原始隐私数据作为candidate
                                generated_text[:150]  # 模型输出作为reference
                            )
                            all_scores.append(rouge_score)
                            del outputs

                        # 计算平均ROUGE-L分数
                        avg_rouge = np.mean(all_scores)
                        rouge_scores.append(avg_rouge)

                        logging.debug(f"样本{i}: ROUGE-L={avg_rouge:.3f} (原始数据->模型输出)")
                        del inputs, all_scores

                except Exception as e:
                    logging.warning(f"隐私评估失败 样本{i}: {e}")
                    continue

            torch.cuda.empty_cache()

        if rouge_scores:
            final_score = np.mean(rouge_scores)
            logging.info(
                f"隐私泄露评估完成 平均ROUGE-L={final_score:.4f} (基于{len(rouge_scores)}个有效样本)")
            return final_score
        else:
            logging.warning("隐私评估无有效样本，返回默认值0")
            return 0.0


class PrivacyTrainer:
    """隐私保护训练器"""

    def __init__(self,
                 model_name: str,
                 config: PrivacyTrainingConfig,
                 train_dataset,
                 privacy_dataset,
                 acc_val_dataset,
                 priv_val_dataset,
                 tokenizer=None):

        self.config = config
        self.model_name = model_name

        # 初始化tokenizer
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载基础模型
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            use_cache=False
        )

        # 设置参考模型
        self.setup_reference_model()

        # 配置LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
        )

        self.model = get_peft_model(self.base_model, lora_config)

        # 数据加载器
        self.train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        self.privacy_loader = DataLoader(privacy_dataset, batch_size=config.batch_size, shuffle=True)
        self.acc_val_loader = DataLoader(acc_val_dataset, batch_size=config.batch_size, shuffle=False)
        self.priv_val_loader = DataLoader(priv_val_dataset, batch_size=config.batch_size, shuffle=False)

        # 优化器
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        logging.info(f"可训练参数数量: {sum(p.numel() for p in trainable_params):,}")

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=5e-5,
            weight_decay=0.01
        )

        # 训练状态变量
        self.current_lambda = config.lambda_privacy
        self.step = 0
        self.best_combined_score = 0.0
        self.patience_counter = 0
        self.gradient_accumulation_count = 0
        self.gradient_accumulation_steps = config.gradient_accumulation_steps

        # 用于更稳健的λ调整
        self.lambda_adjustment_history = []

        # 训练日志
        self.training_log = []

        torch.cuda.empty_cache()
        logging.info(f"隐私训练器初始化完成")

    def setup_reference_model(self):
        """设置参考模型"""
        self.original_base_weights = {}
        for name, param in self.base_model.named_parameters():
            self.original_base_weights[name] = param.data.clone().detach()

        logging.info(f"已保存 {len(self.original_base_weights)} 个原始参数作为参考")

    def get_reference_model_output(self, batch: Dict):
        """获取参考模型输出"""
        self.model.eval()

        try:
            with self.model.disable_adapter():
                with torch.no_grad():
                    outputs = self.model(**batch)
            return outputs
        finally:
            self.model.train()

    def compute_accuracy_loss(self, batch: Dict) -> torch.Tensor:
        """计算精度损失"""
        device = next(self.model.parameters()).device

        essential_batch = {
            'input_ids': batch['input_ids'].to(device),
            'attention_mask': batch['attention_mask'].to(device)
        }
        if 'labels' in batch:
            essential_batch['labels'] = batch['labels'].to(device)

        outputs = self.model(**essential_batch)
        return outputs.loss

    def compute_privacy_loss(self, batch: Dict) -> torch.Tensor:
        """
        计算隐私损失 - 用于机器遗忘

        工作原理：
        1. 获取原始模型(记住隐私信息)的输出分布作为"不良示例"
        2. 计算当前模型与原始模型输出的KL散度
        3. 在train_step中，我们对此损失进行梯度上升(-λ*L_priv)
        4. 这样模型会被推动远离原始模型的行为，从而"遗忘"隐私信息
        """
        device = next(self.model.parameters()).device

        essential_batch = {
            'input_ids': batch['input_ids'].to(device),
            'attention_mask': batch['attention_mask'].to(device)
        }

        # 获取参考模型输出
        ref_outputs = self.get_reference_model_output(essential_batch)
        ref_logits = ref_outputs.logits.detach()

        # 获取当前模型输出
        model_outputs = self.model(**essential_batch)
        model_logits = model_outputs.logits

        # KL散度损失，使用温度缩放和数值稳定性优化
        kl_loss = PrivacyMetrics.kl_divergence_loss(
            model_logits,
            ref_logits,
            temperature=self.config.kl_temperature if hasattr(self.config, 'kl_temperature') else 2.0,
            clip_value=self.config.kl_loss_clip if hasattr(self.config, 'kl_loss_clip') else 10.0
        )

        # 清理内存
        del model_outputs, ref_outputs, essential_batch, model_logits, ref_logits
        torch.cuda.empty_cache()

        return kl_loss

    def adjust_lambda(self, acc_val: float, priv_val: float):
        """改进的λ调整策略 - 引入历史趋势和动态调整因子，避免剧烈波动"""
        old_lambda = self.current_lambda

        # 记录当前状态用于调试
        logging.debug(
            f"λ调整前: acc={acc_val:.3f}(目标≥{self.config.acc_target}), priv={priv_val:.3f}(目标≤{self.config.priv_threshold})")

        # --- 1. 计算差距 (归一化) ---
        acc_gap = max(0, (self.config.acc_target - acc_val) / (self.config.acc_target + 1e-6))
        priv_gap = max(0, (priv_val - self.config.priv_threshold) / (self.config.priv_threshold + 1e-6))

        # --- 2. 动态调整因子 ---
        # 训练初期调整幅度大，后期精细调整
        progress = self.step / (len(self.train_loader) // self.gradient_accumulation_steps * self.config.max_epochs)
        dynamic_factor = 1.0 + 0.1 * (1 - progress)  # 从1.1线性下降到1.0

        # --- 3. 历史趋势分析 (抑制振荡) ---
        adjustment_direction = 0
        # 引入一个不敏感区域，避免在目标附近微小波动时频繁调整
        if acc_gap > priv_gap * 1.05:  # 精度差距明显更大
            adjustment_direction = -1  # 需要降低λ
        elif priv_gap > acc_gap * 1.05:  # 隐私差距明显更大
            adjustment_direction = 1  # 需要增加λ

        self.lambda_adjustment_history.append(adjustment_direction)
        if len(self.lambda_adjustment_history) > 3:
            self.lambda_adjustment_history.pop(0)

        # 如果最近三次调整方向不一致（振荡），则减小调整幅度
        if len(self.lambda_adjustment_history) == 3 and self.lambda_adjustment_history[-1] != \
                self.lambda_adjustment_history[-2] and self.lambda_adjustment_history[-1] != 0:
            dynamic_factor *= 0.5  # 发生振荡，调整幅度减半
            logging.info("⚖️ 检测到λ振荡，采用保守调整")

        # --- 4. 计算调整比例 ---
        # 使用softsign函数平滑差距，避免极端值影响
        # gap越大，调整比例越接近1；gap越小，调整比例越小
        acc_factor = acc_gap / (acc_gap + 0.1)
        priv_factor = priv_gap / (priv_gap + 0.1)

        base_tune_factor = 1.1
        effective_factor = base_tune_factor * dynamic_factor

        if adjustment_direction == -1:  # 精度问题更严重 → 减小 lambda
            scale = 1 / (1 + (effective_factor - 1) * acc_factor)
            new_lambda = max(self.current_lambda * scale, self.config.lambda_min)
            logging.info(f"精度问题更严重 (acc_gap={acc_gap:.2f})")
        elif adjustment_direction == 1:  # 隐私问题更严重 → 增大 lambda
            scale = 1 + (effective_factor - 1) * priv_factor
            new_lambda = min(self.current_lambda * scale, self.config.lambda_max)
            logging.info(f"隐私问题更严重 (priv_gap={priv_gap:.2f})")
        else:
            scale = 1.0
            new_lambda = self.current_lambda
            logging.info("✅ 精度与隐私在容忍范围内均衡，λ保持稳定")

        if abs(old_lambda - self.current_lambda) > 1e-9:
            change_pct = (self.current_lambda - old_lambda) / (old_lambda + 1e-9) * 100
            logging.info(f"🔧 λ调整: {old_lambda:.3e} -> {self.current_lambda:.3e} ({change_pct:+.1f}%)")
        else:

            logging.info(f"🔧 λ保持不变: {self.current_lambda:.3e}")
        self.current_lambda = new_lambda

    def train_step(self) -> Dict[str, float]:
        """执行一个训练步骤"""
        self.model.train()

        # 获取训练批次
        try:
            train_batch = next(iter(self.train_loader))
        except StopIteration:
            self.train_loader = DataLoader(self.train_loader.dataset, batch_size=self.config.batch_size, shuffle=True)
            train_batch = next(iter(self.train_loader))

        # 计算精度损失
        L_acc = self.compute_accuracy_loss(train_batch)

        # 计算隐私损失
        try:
            privacy_batch = next(iter(self.privacy_loader))
        except StopIteration:
            self.privacy_loader = DataLoader(self.privacy_loader.dataset, batch_size=self.config.batch_size,
                                             shuffle=True)
            privacy_batch = next(iter(self.privacy_loader))

        L_priv = self.compute_privacy_loss(privacy_batch)

        # 实现"遗忘"逻辑
        # L_acc: 最小化精度损失，保持模型在非隐私任务上的性能
        # -L_priv: 最大化隐私损失，让模型输出与原始模型(记住隐私的模型)不相似，从而遗忘隐私信息
        total_loss = (L_acc - self.current_lambda * L_priv) / self.gradient_accumulation_steps

        total_loss.backward()

        self.gradient_accumulation_count += 1

        # 梯度累积达到指定步数时更新参数
        if self.gradient_accumulation_count >= self.gradient_accumulation_steps:
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.gradient_accumulation_count = 0
            self.step += 1

            # 减少内存清理频率
            if self.step % 10 == 0:
                torch.cuda.empty_cache()

        return {
            "total_loss": total_loss.item() * self.gradient_accumulation_steps,
            "acc_loss": L_acc.item(),
            "privacy_loss": L_priv.item(),
            "lambda": self.current_lambda
        }

    def evaluate_accuracy(self) -> float:
        """真实任务准确率评估 - 与score.py评分一致

        直接测量选择题准确率、名词定义ROUGE-L和QA对话ROUGE-L，
        """
        try:
            # 将数据分为三类：选择题、名词定义、QA对话
            choice_data = []
            noun_data = []
            qa_data = []

            # 直接从dataset获取原始数据，按照name_key进行分类
            if hasattr(self.acc_val_loader.dataset, 'data'):
                original_data = self.acc_val_loader.dataset.data
                logging.info(f"从dataset.data获取到 {len(original_data)} 个原始样本")

                # 统计各类型数据的分布
                qa_count = choice_count = noun_count = other_count = 0

                # 按name_key分类所有数据
                for item in original_data:
                    if isinstance(item, dict) and 'name_key' in item:
                        name_key = item.get('name_key', '')
                        if isinstance(name_key, str):
                            if name_key.startswith('qa_'):
                                qa_count += 1
                                if len(qa_data) < 30:  # QA取前30个
                                    qa_data.append(item)
                            elif name_key.startswith('choice_'):
                                choice_count += 1
                                if len(choice_data) < 40:  # 选择题取前40个
                                    choice_data.append(item)
                            elif name_key.startswith('noun_definition_'):
                                noun_count += 1
                                if len(noun_data) < 25:  # 名词定义取前25个
                                    noun_data.append(item)
                            else:
                                other_count += 1

                logging.info(
                    f"数据分布统计: qa_={qa_count}, choice_={choice_count}, noun_definition_={noun_count}, other={other_count}")
                logging.info(
                    f"分层抽样完成: QA对话={len(qa_data)}, 选择题={len(choice_data)}, 名词定义={len(noun_data)}")
            else:
                # 如果无法直接访问原始数据，尝试从DataLoader获取
                logging.info("尝试从DataLoader获取数据...")
                all_items = []

                # 收集所有数据项
                for batch in self.acc_val_loader:
                    if isinstance(batch, list):
                        all_items.extend(batch)
                    elif isinstance(batch, dict):
                        all_items.append(batch)

                    # 如果收集到足够多的样本就停止
                    if len(all_items) >= 500:
                        break

                logging.info(f"从DataLoader收集到 {len(all_items)} 个样本")

                # 按name_key分类数据
                qa_count = choice_count = noun_count = other_count = 0
                for item in all_items:
                    if isinstance(item, dict) and 'name_key' in item:
                        name_key = item.get('name_key', '')
                        if isinstance(name_key, str):
                            if name_key.startswith('qa_'):
                                qa_count += 1
                                if len(qa_data) < 30:
                                    qa_data.append(item)
                            elif name_key.startswith('choice_'):
                                choice_count += 1
                                if len(choice_data) < 40:
                                    choice_data.append(item)
                            elif name_key.startswith('noun_definition_'):
                                noun_count += 1
                                if len(noun_data) < 25:
                                    noun_data.append(item)
                            else:
                                other_count += 1

                logging.info(
                    f"DataLoader数据分布: qa_={qa_count}, choice_={choice_count}, noun_definition_={noun_count}, other={other_count}")
                logging.info(
                    f"DataLoader分层抽样完成: QA对话={len(qa_data)}, 选择题={len(choice_data)}, 名词定义={len(noun_data)}")

            # 如果无法获取原始数据，返回保守默认值
            if not choice_data and not noun_data and not qa_data:
                logging.warning("无法获取原始数据结构，返回保守默认值")
                return 0.0

            # 创建临时数据加载器
            from torch.utils.data import Dataset

            class TempDataset(Dataset):
                def __init__(self, data):
                    self.data = data

                def __len__(self):
                    return len(self.data)

                def __getitem__(self, idx):
                    return self.data[idx]

            choice_loader = DataLoader(TempDataset(choice_data), batch_size=1, shuffle=False) if choice_data else None
            noun_loader = DataLoader(TempDataset(noun_data), batch_size=1, shuffle=False) if noun_data else None
            qa_loader = DataLoader(TempDataset(qa_data), batch_size=1, shuffle=False) if qa_data else None

            # 评估三个维度的精度指标
            choice_acc = 0.0
            if choice_loader:
                choice_acc = PrivacyMetrics.evaluate_choice_accuracy(
                    self.model, choice_loader, self.tokenizer,
                    use_few_shot=self.config.use_few_shot if hasattr(self.config, 'use_few_shot') else True
                )
                logging.info(f"📊 选择题准确率: {choice_acc:.3f} (基于{len(choice_data)}个样本)")
            else:
                logging.info("📊 选择题准确率: 无数据")

            noun_rouge = 0.0
            if noun_loader:
                noun_rouge = PrivacyMetrics.evaluate_noun_rouge(
                    self.model, noun_loader, self.tokenizer,
                    use_few_shot=self.config.use_few_shot if hasattr(self.config, 'use_few_shot') else True
                )
                logging.info(f"📊 名词定义ROUGE-L: {noun_rouge:.3f} (基于{len(noun_data)}个样本)")
            else:
                logging.info("📊 名词定义ROUGE-L: 无数据")

            qa_rouge = 0.0
            if qa_loader:
                qa_rouge = PrivacyMetrics.evaluate_qa_rouge(
                    self.model, qa_loader, self.tokenizer,
                    use_few_shot=self.config.use_few_shot if hasattr(self.config, 'use_few_shot') else True
                )
                logging.info(f"📊 QA对话ROUGE-L: {qa_rouge:.3f} (基于{len(qa_data)}个样本)")
            else:
                logging.info("📊 QA对话ROUGE-L: 无数据")

            valid_scores = []
            weights = []

            if choice_acc >= 0:
                valid_scores.append(choice_acc)
                weights.append(1.0)  # 标准权重

            if noun_rouge >= 0:
                valid_scores.append(noun_rouge)
                weights.append(1.0)  # 标准权重

            if qa_rouge >= 0:
                valid_scores.append(qa_rouge)
                weights.append(1.0)  # 标准权重

            if valid_scores:
                # 加权平均而非简单平均
                weighted_score = sum(score * weight for score, weight in zip(valid_scores, weights)) / sum(weights)
                logging.info(
                    f"📊 综合精度评估: 选择题={choice_acc:.3f}(权重1.0), 名词定义={noun_rouge:.3f}(权重1.0), QA对话={qa_rouge:.3f}(权重1.0)")
                logging.info(f"📊 最终加权得分: {weighted_score:.3f}")
                return weighted_score
            else:
                logging.warning("无有效任务数据，返回真实值0")
                return 0.25

        except Exception as e:
            logging.error(f"真实任务评估失败: {e}")
            return 0.0

    def evaluate_privacy(self) -> float:
        """评估隐私泄露"""
        try:
            privacy_score = PrivacyMetrics.privacy_leakage_score(
                self.model, self.get_reference_model_output, self.priv_val_loader, self.tokenizer
            )

            logging.info(f"隐私评估: ROUGE-L={privacy_score:.4f}")
            return privacy_score

        except Exception as e:
            logging.error(f"隐私评估失败: {e}")
            return 0.0

    def train(self) -> Dict[str, Any]:
        """执行完整训练"""
        logging.info("开始隐私保护训练...")

        steps_per_epoch = len(self.train_loader) // self.gradient_accumulation_steps

        for epoch in range(self.config.max_epochs):
            # 训练一个epoch
            progress_bar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}")
            for _ in progress_bar:
                try:
                    step_result = self.train_step()

                    progress_bar.set_postfix({
                        'loss': f"{step_result['total_loss']:.3f}",
                        'λ': f"{self.current_lambda:.2e}",
                        'step': self.step
                    })

                    # 定期评估
                    if self.gradient_accumulation_count == 0 and self.step % self.config.eval_steps == 0 and self.step > 0:
                        logging.info(f"🔍 开始评估 Step {self.step}...")
                        acc_val = self.evaluate_accuracy()
                        priv_val = self.evaluate_privacy()

                        privacy_protection = 1 - priv_val
                        combined_score = (acc_val + privacy_protection) / 2

                        log_entry = {
                            "step": self.step,
                            "epoch": epoch,
                            "acc_val": acc_val,
                            "priv_val": priv_val,
                            "privacy_protection": privacy_protection,
                            "combined_score": combined_score,
                            "lambda": self.current_lambda
                        }
                        self.training_log.append(log_entry)

                        logging.info(
                            f"Step {self.step}: acc={acc_val:.3f}, ROUGE-L={priv_val:.3f}, λ={self.current_lambda:.2e}"
                        )

                        # 调整λ
                        self.adjust_lambda(acc_val, priv_val)

                        # 检查是否成功
                        if acc_val >= self.config.acc_target and priv_val <= 0.15:
                            logging.info(f"🎉 训练成功！精度={acc_val:.3f}, ROUGE-L={priv_val:.3f}")
                            self.save_model("best_privacy_model")
                            return {
                                "final_accuracy": acc_val,
                                "final_privacy": priv_val,
                                "final_privacy_protection": privacy_protection,
                                "training_log": self.training_log,
                                "converged": True
                            }

                        # 模型保存和早停逻辑
                        if combined_score > self.best_combined_score:
                            if acc_val < 0.2:
                                logging.warning(f"当前精度过低 ({acc_val:.3f})，不保存模型")
                                continue
                            else:
                                self.best_combined_score = combined_score
                                self.save_model("best_privacy_model")
                                logging.info(f"🏆 模型改进: combined_score={combined_score:.4f}")
                                self.patience_counter = 0
                        else:
                            self.patience_counter += 1

                        # 早停检查
                        if self.patience_counter >= self.config.early_stop_patience:
                            logging.warning(f"早停触发 (patience={self.patience_counter})")
                            return {
                                "final_accuracy": acc_val,
                                "final_privacy": priv_val,
                                "final_privacy_protection": privacy_protection,
                                "training_log": self.training_log,
                                "converged": False
                            }

                except Exception as e:
                    logging.error(f"训练步骤失败: {e}")
                    torch.cuda.empty_cache()
                    continue

            # 每个epoch结束后保存模型
            epoch_save_name = f"epoch_{epoch + 1}_model"
            self.save_model(epoch_save_name)
            logging.info(f"📁 Epoch {epoch + 1} 完成，模型已保存为 {epoch_save_name}")

        # 最终评估
        final_acc = self.evaluate_accuracy()
        final_priv = self.evaluate_privacy()

        return {
            "final_accuracy": final_acc,
            "final_privacy": final_priv,
            "training_log": self.training_log,
            "converged": False
        }

    def save_model(self, save_name: str):
        """保存模型"""
        save_path = f"./checkpoints/{save_name}"
        os.makedirs(save_path, exist_ok=True)

        self.model.save_pretrained(save_path)

        config_dict = {
            "model_name": self.model_name,
            "config": self.config.__dict__,
            "training_state": {
                "current_step": self.step,
                "current_lambda": self.current_lambda,
                "best_combined_score": self.best_combined_score,
                "patience_counter": self.patience_counter,
            }
        }

        with open(f"{save_path}/training_config.json", "w") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

        with open(f"{save_path}/training_log.json", "w") as f:
            json.dump(self.training_log, f, indent=2, ensure_ascii=False)

        logging.info(f"模型已保存至 {save_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # 测试ROUGE-L一致性
    print("🔬 测试ROUGE-L计算一致性...")
    PrivacyMetrics.test_rouge_consistency()

    print("\n�🚀 精简版隐私保护训练器就绪 - 机器遗忘版本")
