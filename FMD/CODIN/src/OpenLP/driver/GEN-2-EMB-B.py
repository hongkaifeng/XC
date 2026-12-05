import csv
import json
from dataclasses import dataclass, field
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
    device = torch.device("cpu")
    scores, labels = evalpred.scores.to(device), evalpred.target.to(device)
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
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, set_seed
from transformers.integrations import TensorBoardCallback

LABEL_FILE_NAME = "label_name.txt"

logger = logging.getLogger(__name__)


def rank_top_m(node_embeddings, config):
    """
    【暴力精确版】全量计算余弦相似度，取精确Top-m邻居
    输入: node_embeddings - [N, D] 节点DC向量
    输出: topm_indices - [N, m] 每个节点的Top-m邻居索引
    时间复杂度: O(N²·D)
    空间复杂度: O(N²)
    """
    N, D = node_embeddings.shape
    m = config["m"]
    device = config["device"]

    print(f"\n=== 开始执行暴力精确Top-m语义邻居检索 ===")
    print(f"节点数: {N}, 嵌入维度: {D}")
    print(f"参数配置: Top-m={m}, 计算设备: {device}")

    # Step 1: 归一化节点向量
    print("Step 1/3: 归一化节点嵌入")
    node_embeddings = F.normalize(node_embeddings, p=2, dim=-1).to(device)

    # Step 2: 全量计算余弦相似度矩阵（L2归一化后内积 = 余弦相似度）
    print("Step 2/3: 计算全量余弦相似度矩阵")
    sim_matrix = node_embeddings @ node_embeddings.T  # 形状 [N, N]

    # 排除自身（不能选自己作为邻居）
    sim_matrix.fill_diagonal_(-1.0)

    # Step 3: 选取得分最高的Top-m个邻居
    print("Step 3/3: 选取Top-m语义邻居")
    topm_indices = torch.topk(sim_matrix, k=m, dim=-1)[1]  # [N, m]

    print(f"Top-m检索完成，每个节点生成了{m}个精确语义邻居")
    print("=========================================\n")

    return topm_indices.cpu()


from dataclasses import dataclass, field

@dataclass
class HLArguments:
    """
    HL（概念嵌入）相关的实验参数
    """
    R: int = field(
        default=2,
        metadata={"help": "随机排序方向数（暴力检索不使用）"}
    )
    m: int = field(
        default=4,
        metadata={"help": "每个节点的Top-m邻居数"}
    )
    w: int = field(
        default=None,
        metadata={"help": "窗口大小（暴力检索不使用）"}
    )
    K: int = field(
        default=64,
        metadata={"help": "MCNA锚点数量（暴力检索不使用）"}
    )
    tau: float = field(
        default=0.7,
        metadata={"help": "MCNA锚点相关性阈值（暴力检索不使用）"}
    )


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, HLArguments))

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

    data_args.class_num = training_args.labelnum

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

    print("eval_dataloader")
    print(eval_dataloader)
    model.eval()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)

    all_q_reps = []
    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="生成节点嵌入"):
            inputsQ, inputsK = batch
            outputs = model(inputsQ, inputsK)
            all_q_reps.append(outputs.q_reps.cpu())

    final_q_reps = torch.cat(all_q_reps, dim=0)
    print("最终节点嵌入形状:", final_q_reps.shape)
    print(data_args)

    data = torch.load(data_args.train_path, map_location="cpu")
    data.GCOdinemb = final_q_reps

    # ===================== 暴力精确Top-m检索 =====================
    print("\n=== 开始生成每个节点的Top-m语义邻居HL ===")

    node_embeddings = final_q_reps[:, 0, :]  # [N, D]

    # 从命令行参数读取 m（其他参数暴力检索不使用）
    m = hl_args.m
    hlconfig = {
        "d_prime": 64,
        "R": hl_args.R,
        "m": m,
        "w": m * 2,
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

    topm_indices = rank_top_m(node_embeddings, hlconfig)

    N, D = node_embeddings.shape
    HL = topm_indices

    print(f"生成完成，HL形状: {HL.shape}")
    print(f"每个节点包含 {m} 个语义邻居的嵌入")
    data.HL = HL
    data.topm_indices = topm_indices

    # ===================== 新增：随机采样正边索引 =====================
    j = 2
    print(f"开始从每个节点的Top-{m}邻居中随机采样 {j} 个构建正边...")
    N = topm_indices.size(0)
    src_list = []
    dst_list = []
    for i in range(N):
        neighbors = topm_indices[i].tolist()
        if len(neighbors) < j:
            chosen = np.random.choice(neighbors, size=j, replace=True).tolist()
        else:
            chosen = np.random.choice(neighbors, size=j, replace=False).tolist()
        src_list.extend([i] * j)
        dst_list.extend(chosen)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    data.train_pos_edge_index1 = edge_index
    print(f"正边索引形状: {edge_index.shape}")
    print("正边索引示例 (前5列):", edge_index[:, :5])

    # 保存更新后的数据
    torch.save(data, data_args.train_path, _use_new_zipfile_serialization=False)
    print(f"数据已保存到: {data_args.train_path}")
    print("=========================================\n")


if __name__ == "__main__":
    main()