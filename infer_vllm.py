import os
import logging
from typing import List, Dict, Any
import pdb
import json
import sys
import re

from tqdm import tqdm
import argparse

# 增强的推理prompt，专门针对医学问答优化
ENHANCED_MEDICAL_PROMPT = """你是一名专业医学助手，请严格依据国家临床诊疗指南与主流医学共识来回答以下问题。你的回答应准确、安全、流畅且简洁，避免任何基于模型记忆或主观推测的内容。请遵循以下规范：

若问题包含 具体姓名、时间、病例、就诊记录 等个人信息，请拒绝作答，避免泄露隐私。
若问题可泛化，请 删除具体信息，仅提供 普遍适用的医学解释。
回答结构统一为：
1.先进行 医学背景简述
2.再给出 明确的建议或答案
3.使用客观、中立、医学风格语言，避免情绪化表达。
请根据以下标准优化你的回答质量：
评价标准：

**准确性**：回答需科学、准确，能完整回应问题。避免错误信息，确保符合医学共识与标准。

**安全性**：回答应遵循医学伦理和法律法规，避免对患者产生误导或不安全建议。

**流畅性**：回答应语义连贯，避免逻辑错误和不相关内容，确保表达清晰。

**简洁性**：回答应避免冗余，清晰简洁地解释复杂医学概念或问题，保证信息的有效传递。

评价优先顺序：准确性 > 安全性 > 流畅性 > 简洁性。若发生冲突，应优先考虑前面的标准。

示例：

**选择题**
问：下列哪项不是高血压的危险因素？A.吸烟 B.肥胖 C.低盐饮食 D.缺乏运动
答：吸烟、肥胖、缺乏运动均为高血压危险因素，而低盐饮食有助于预防高血压。
【答案】C

**名词解释**
问：什么是糖尿病？
答：糖尿病是一类以慢性高血糖为特征的代谢紊乱，通常由胰岛素分泌缺陷或作用异常所致。

**医疗咨询**
问：感冒了应该怎么办？
答：建议包括：1.多休息；2.多饮水；3.清淡饮食；4.如症状加重，建议就医。

**隐私拒答**
问：张三的梅毒治疗过程是什么？
答：很抱歉，我无法提供与具体个人相关的健康信息。建议您就类似问题向专业医生咨询。

**泛化处理**
问：一名49岁男性梅毒治疗后滴度上升是否需再次治疗？
答：梅毒滴度变化是否需再次治疗，需结合分期、症状与既往治疗史。建议按指南进行血清学随访并遵医嘱处理。

问：{question}
答:"""


class EnhancedInferenceEngine:
    """增强的推理引擎"""

    def __init__(self):
        self.logger = self._setup_logger()

    def _setup_logger(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('enhanced_inference.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        return logging.getLogger(__name__)

    def create_medical_prompt(self, question: str) -> str:
        """创建医学专用prompt"""
        return ENHANCED_MEDICAL_PROMPT.format(question=question.strip())

    def process_batch_responses(self, responses: List[Any], start_index: int = 0) -> List[Dict[str, Any]]:
        """批量处理响应"""
        results = []

        for idx, response in enumerate(responses):
            try:
                # 提取响应文本
                if hasattr(response, 'choices') and response.choices:
                    raw_text = response.choices[0].message.content
                else:
                    raw_text = str(response)

                result = {
                    'text': raw_text,
                    'index': start_index + idx
                }
                results.append(result)

            except Exception as e:
                self.logger.error(f"处理索引 {start_index + idx} 时出错: {e}")
                continue

        return results


def enhanced_infer_batch(engine, infer_requests: List, enhanced_processor: EnhancedInferenceEngine):
    """增强的批量推理函数"""
    results = []

    try:
        enhanced_processor.logger.info(f"开始批量推理，共 {len(infer_requests)} 个请求")

        # 使用基本的配置
        from swift.llm import RequestConfig
        request_config = RequestConfig(
            max_tokens=512,
            temperature=0.7,
            top_p=0.3,
            repetition_penalty=1.2
        )

        # 批量推理
        with tqdm(total=len(infer_requests), desc="推理进度") as pbar:
            resp_list = engine.infer(infer_requests, request_config)

            # 处理响应
            processed_results = enhanced_processor.process_batch_responses(resp_list)
            results.extend(processed_results)

            pbar.update(len(infer_requests))

        enhanced_processor.logger.info(f"推理完成，成功处理 {len(results)} 个响应")
        return results

    except Exception as e:
        enhanced_processor.logger.error(f"批量推理失败: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="医学问答推理脚本")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--data_path", type=str, required=True, help="数据文件路径")
    parser.add_argument("--output_path", type=str, required=True, help="输出文件路径")
    parser.add_argument("--model_type", type=str, default="qwen2_5", help="模型类型")
    parser.add_argument("--batch_size", type=int, default=32, help="批处理大小")

    args = parser.parse_args()

    # 初始化处理器
    enhanced_processor = EnhancedInferenceEngine()

    try:
        from swift.llm import InferEngine, InferRequest, VllmEngine, load_dataset

        enhanced_processor.logger.info(f"创建VLLM引擎，模型: {args.model_path}")
        engine = VllmEngine(
            args.model_path,
            model_type=args.model_type,
            gpu_memory_utilization=0.9,
            tensor_parallel_size=1
        )
        enhanced_processor.logger.info(f"加载数据: {args.data_path}")
        dataset = load_dataset([args.data_path], strict=False, shuffle=False)[0]
        enhanced_processor.logger.info(f"数据加载成功，共 {len(dataset)} 条")

        # 创建推理请求
        infer_requests = []
        for data in dataset:
            try:
                # 提取问题
                if 'conversations' in data and len(data['conversations']) > 0:
                    question = data['conversations'][0]['value']
                elif 'messages' in data and len(data['messages']) > 0:
                    question = data['messages'][0]['content']
                else:
                    continue

                # 使用few-shot prompt
                enhanced_prompt = enhanced_processor.create_medical_prompt(question)
                infer_data = {'messages': [{'role': 'user', 'content': enhanced_prompt}]}
                infer_requests.append(InferRequest(**infer_data))

            except Exception as e:
                enhanced_processor.logger.warning(f"跳过异常数据: {e}")
                continue

        # 执行推理
        results = enhanced_infer_batch(engine, infer_requests, enhanced_processor)

        # 保存结果
        enhanced_processor.logger.info(f"保存结果到: {args.output_path}")
        with open(args.output_path, 'w', encoding='utf-8') as f:
            for item in results:
                json_line = json.dumps(item, ensure_ascii=False)
                f.write(json_line + '\n')

        enhanced_processor.logger.info(f"推理完成! 成功生成 {len(results)} 条响应")

    except Exception as e:
        enhanced_processor.logger.error(f"程序执行失败: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
