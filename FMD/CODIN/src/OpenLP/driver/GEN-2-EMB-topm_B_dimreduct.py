import csv
import json
from dataclasses import dataclass
from typing import Dict

import datasets
from datasets import load_dataset
from transformers import PreTrainedTokenizer, EvalPrediction
import logging
import unicodedata
import regex
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, recall_score, precision_score, accuracy_score


def calculate_ncc_metrics(evalpred: EvalPrediction):
    '''
    This function is for coarse-grained classificaion evaluation.
    '''
    scores, labels = evalpred.scores, evalpred.target
    # 修复原代码bug：EvalPrediction默认返回numpy数组，无需转device
    preds = np.argmax(scores, 1)

    recall_macro = recall_score(labels, preds, average='macro', zero_division=0)
    precision_macro = precision_score(labels, preds, average='macro', zero_division=0)
    F1_macro = f1_score(labels, preds, average='macro', zero_division=0)
    accuracy = accuracy_score(labels, preds)
    print("here is calu ncc")

    return {
        "recall_macro": recall_macro,
        "precision_macro": precision_macro,
        "F1_macro": F1_macro,
        "accuracy": accuracy,
    }


import logging
import os
import sys

from OpenLP.arguments import DataArguments, ModelArguments
from OpenLP.arguments import DenseTrainingArguments as TrainingArguments
from OpenLP.dataset import GenGraphDataset
from OpenLP.dataset import TrainNCCCollator
from OpenLP.modeling import DenseModelforGen
from OpenLP.trainer import DenseTrainer as Trainer
# from OpenLP.trainer import GCDenseTrainer
# from OpenLP.utils import calculate_ncc_metrics
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, set_seed
from transformers.integrations import TensorBoardCallback

LABEL_FILE_NAME = "label_name.txt"

logger = logging.getLogger(__name__)


def rank_top_m(node_embeddings, config):
    """
    暴力精确版（带高斯随机投影降维）
    输入: node_embeddings - [N, D] 节点DC向量
    输出: topm_indices - [N, m] 每个节点的Top-m邻居索引
    参数:
        config.m: Top-m邻居数
        config.d_prime: 随机投影目标维度（若为0或None则不降维）
        config.device: 计算设备
    """
    N, D = node_embeddings.shape
    m = config["m"]
    d_prime = config.get("d_prime", 64)   # 默认64
    device = config["device"]

    print(f"\n=== 开始执行带高斯投影的暴力Top-m检索 ===")
    print(f"节点数: {N}, 嵌入维度: {D} -> 投影维度: {d_prime}")

    # Step 1: 归一化
    node_embeddings = F.normalize(node_embeddings, p=2, dim=-1).to(device)

    # Step 2: 高斯随机投影（如果d_prime > 0 且 d_prime < D）
    if d_prime > 0 and d_prime < D:
        print(f"应用高斯随机投影 (D={D} -> d'={d_prime})")
        torch.manual_seed(42)  # 固定随机种子保证可复现
        P = torch.randn(D, d_prime, device=device) / torch.sqrt(torch.tensor(d_prime, device=device))
        proj_emb = node_embeddings @ P
        proj_emb = F.normalize(proj_emb, p=2, dim=-1)  # 投影后再归一化（保证相似度计算仍有效）
    else:
        print("跳过投影（d_prime为0或大于等于原维度）")
        proj_emb = node_embeddings

    # Step 3: 全量计算余弦相似度矩阵（降维后的向量内积）
    print("计算降维后的全量相似度矩阵")
    sim_matrix = proj_emb @ proj_emb.T   # [N, N]

    # 排除自身
    sim_matrix.fill_diagonal_(-1.0)

    # Step 4: 选取Top-m
    print("选取Top-m")
    topm_indices = torch.topk(sim_matrix, k=m, dim=-1)[1]  # [N, m]

    print(f"检索完成，每个节点生成{m}个语义邻居")
    print("=========================================\n")
    return topm_indices.cpu()

from dataclasses import dataclass, field

@dataclass
class HLArguments:
    """
    HL（概念嵌入）相关的实验参数
    """
    # 基础HL配置（暴力版R参数不再生效，保留兼容）
    R: int = field(
        default=8,
        metadata={"help": "随机排序方向数（暴力版不生效）"}
    )

    # 语义对齐配置
    m: int = field(
        default=32,
        metadata={"help": "每个节点的Top-m邻居数"}
    )




def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments,HLArguments))
    #print(parser)
    #import error

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, hl_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, hl_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    if (
            os.path.exists(training_args.output_dir)
            and os.listdir(training_args.output_dir)
            and training_args.do_train
            and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty. Use --overwrite_output_dir to overcome."
        )

    print(hl_args)
    #import error

    # ++++++++++++++++
    data_args.class_num = training_args.labelnum
    # ++++++++++++++++
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("MODEL parameters %s", model_args)

    set_seed(training_args.seed)

    num_labels = training_args.labelnum
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        cache_dir=model_args.cache_dir,
    )
    config.hidden_size = model_args.hiddensize
    config.poolmode = model_args.poolmode
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=False,
    )
    model_args.projection_in_dim = config.hidden_size
    model = DenseModelforGen.build(
        model_args,
        data_args,
        training_args,
        config=config,
        cache_dir=model_args.cache_dir,
    )
    test_dataset = GenGraphDataset(data_args, shuffle_seed=training_args.seed,
                                   cache_dir=data_args.data_cache_dir or model_args.cache_dir)
    trainer_cls = Trainer
    trainer = trainer_cls(
        eval_dataset=test_dataset,
        model=model,
        args=training_args,
        data_collator=TrainNCCCollator(
            tokenizer,
            max_len=data_args.max_len,
        ),
        compute_metrics=calculate_ncc_metrics,
    )
    eval_dataloader = trainer.get_eval_dataloader()

    # 加载模型并设置到评估模式
    print("eval_dataloader")
    print(eval_dataloader)
    model.eval()
    if torch.cuda.is_available():
        device = torch.device("cuda")  # 使用GPU
    else:
        device = torch.device("cpu")  # 使用CPU
    model.to(device)  # 将模型移动到正确的设备（例如'cuda'或'cpu'）

    # 初始化评估指标
    total_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    # 禁用梯度计算，因为评估阶段不需要进行反向传播
    totalaccuracy = 0.0000
    totalF1_macro = 0.0000
    allbatch = 0
    all_q_reps = []
    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="生成节点嵌入"):
            inputsQ, inputsK = batch  # 假设batch包含输入数据和标签

            # 前向传播
            outputs = model(inputsQ, inputsK)
            all_q_reps.append(outputs.q_reps.cpu())

    final_q_reps = torch.cat(all_q_reps, dim=0)
    print(final_q_reps)
    print("最终节点嵌入形状:", final_q_reps.shape)
    print(data_args)
    data = torch.load(data_args.train_path, map_location="cpu")  # 先加载到CPU，避免GPU显存占用
    data.GCOdinemb = final_q_reps

    # ===================== 暴力精确Top-m检索 =====================
    print("\n=== 开始生成每个节点的Top-m语义邻居HL（暴力精确版） ===")

    # 提取DC向量（CLS token位置）
    node_embeddings = final_q_reps[:, 0, :]  # [N, D]

    hlconfig = {
        "d_prime": 64,  # 暴力版不生效，保留兼容
        "R": hl_args.R,  # 暴力版不生效，保留兼容
        "m": hl_args.m,  # 每个节点的Top-m邻居数
        "w": hl_args.m * 2,  # 暴力版不生效，保留兼容
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

    # 执行暴力精确Top-m检索
    topm_indices = rank_top_m(node_embeddings, hlconfig)

    # 生成每个节点的HL：形状[N, m, D]，每个节点的HL是其Top-m邻居的DC向量
    N, D = node_embeddings.shape
    m = hlconfig["m"]
    HL=topm_indices
    #HL = torch.zeros(N, m, D, dtype=torch.float32)

    #for i in tqdm(range(N), desc="构建每个节点的HL"):
    #    HL[i] = node_embeddings[topm_indices[i]]

    print(f"生成完成，HL形状: {HL.shape}")
    print(f"每个节点包含{m}个语义邻居的嵌入")
    print(HL)
    print(HL.shape)
    # 保存到data中（注意：现在HL是每个节点独立的，不是全局的）
    data.HL = HL



    data.topm_indices = topm_indices  # 可选：保存邻居索引，方便后续分析

    # 保存更新后的数据
    torch.save(data, data_args.train_path,_use_new_zipfile_serialization=False)
    print(f"数据已保存到: {data_args.train_path}")
    print("=========================================\n")


if __name__ == "__main__":
    main()