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


# ===================== 聚类函数（复现 GEN-2-EMB.py 中的 Leiden 流程）=====================
def generate_cluster_centers(node_embeddings_np, random_state=42):
    """
    输入: node_embeddings_np [N, D] numpy 数组（未归一化）
    返回: cluster_centers [K, D] torch tensor (簇心), labels [N] 簇标签
    """
    from sklearn.preprocessing import normalize
    import umap
    from sklearn.neighbors import kneighbors_graph
    import igraph as ig
    import leidenalg as la

    # 1. L2 归一化
    node_embeddings_norm = normalize(node_embeddings_np, norm='l2')

    # 2. UMAP 降维
    reducer = umap.UMAP(
        n_neighbors=20,
        n_components=20,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state
    )
    X_umap = reducer.fit_transform(node_embeddings_norm)
    print(f"UMAP 降维完成，形状: {X_umap.shape}")

    # 3. 构建 kNN 图
    A = kneighbors_graph(
        X_umap,
        n_neighbors=15,
        mode="distance",
        metric="euclidean",
        include_self=False
    )
    sources, targets = A.nonzero()
    weights = 1 / (1 + A.data)   # 距离越小，相似度越高

    g = ig.Graph(
        n=X_umap.shape[0],
        edges=list(zip(sources, targets)),
        directed=False
    )
    g.es["weight"] = weights

    # 4. Leiden 社区发现
    partition = la.find_partition(
        g,
        la.CPMVertexPartition,
        weights="weight",
        resolution_parameter=0.0005,
        seed=random_state
    )
    labels = np.array(partition.membership)
    print(f"Leiden 聚类完成，簇数量: {len(np.unique(labels))}")

    # 5. 计算每个簇的均值向量（簇心）
    unique_clusters = np.unique(labels)
    unique_clusters = unique_clusters[unique_clusters != -1]   # 排除噪声（如果有）
    K = len(unique_clusters)
    print(f"有效簇数量 K = {K}")

    cluster_centers = []
    for k in unique_clusters:
        mask = (labels == k)
        center = node_embeddings_np[mask].mean(axis=0)
        cluster_centers.append(center)

    if K > 0:
        cluster_centers = np.array(cluster_centers)
    else:
        # fallback：如果无有效簇，用所有节点的均值作为唯一簇心
        cluster_centers = node_embeddings_np.mean(axis=0, keepdims=True)
        K = 1
        labels = np.zeros(node_embeddings_np.shape[0], dtype=int)

    return torch.tensor(cluster_centers, dtype=torch.float32), labels


# ===================== SAM Top‑m 检索 =====================
def sam_top_m_1(node_embeddings, cluster_centers, m, device): #未优化
    """
    使用簇心作为语义锚点，通过锚点空间的点积快速估算节点相似度，选取Top‑m邻居。
    参数:
        node_embeddings: [N, D] 节点DC向量（已L2归一化）
        cluster_centers: [K, D] 簇心向量（已L2归一化）
        m: 每个节点要选择的邻居数
        device: 计算设备
    返回:
        topm_indices: [N, m] 每个节点的Top‑m邻居索引（按相似度降序）
    """
    N, D = node_embeddings.shape
    K = cluster_centers.shape[0]
    print(f"Topm")
    print(f"节点数: {N}, 簇心数: {K}, 邻居数 m={m}")

    # 确保输入已归一化
    node_embeddings = F.normalize(node_embeddings, p=2, dim=-1).to(device)
    cluster_centers = F.normalize(cluster_centers, p=2, dim=-1).to(device)

    # Step 1: 节点与簇心的相似度矩阵（锚点空间表示）
    print("Step 1/2: 计算节点在锚点空间的表示 (N x K)")
    scores = node_embeddings @ cluster_centers.T  # [N, K]

    # Step 2: 通过锚点表示估算节点间相似度，取Top‑m
    print("Step 2/2: 估算节点间相似度并选取Topm邻居")
    sim = scores @ scores.T  # [N, N]
    sim.fill_diagonal_(-float('inf'))  # 排除自身

    topm_indices = torch.topk(sim, k=m, dim=-1)[1]  # [N, m]

    print(f"检索完成，每个节点获得 {m} 个语义邻居")
    print("=========================================\n")
    return topm_indices.cpu()


def sam_top_m(node_embeddings, cluster_centers, m, device, w=None):
    """
    使用簇心作为语义锚点，采用多方向排序+窗口截断，避免构造 N×N 矩阵。
    参数:
        node_embeddings: [N, D] 节点DC向量（应已L2归一化）
        cluster_centers: [K, D] 簇心向量（应已L2归一化）
        m: 每个节点最终选取的邻居数
        device: 计算设备
        w: 窗口大小（每个方向上取前后 w//2 个候选），若 None 则设为 2*m
    返回:
        topm_indices: [N, m] 每个节点的Top‑m邻居索引（按相似度降序）
    """
    N, D = node_embeddings.shape
    K = cluster_centers.shape[0]
    if w is None:
        w = max(2 * m, 16)   # 建议窗口至少 2*m
    print(f"SAM Top-m 检索: N={N}, K={K}, m={m}, w={w}")

    # 确保归一化
    node_embeddings = F.normalize(node_embeddings, p=2, dim=-1).to(device)
    cluster_centers = F.normalize(cluster_centers, p=2, dim=-1).to(device)

    # Step 1: 计算节点与所有簇心的相似度（锚点空间投影）
    print("Step 1/3: 计算锚点空间投影 (N x K)")
    scores = node_embeddings @ cluster_centers.T  # [N, K]

    # Step 2: 对每个方向独立排序，并记录排序位置
    print("Step 2/3: 多方向排序与窗口候选收集")
    sorted_indices_per_dir = []
    pos_per_dir = []
    for k in range(K):
        scores_k = scores[:, k]                     # [N]
        sorted_idx = torch.argsort(scores_k, descending=True)  # 降序
        pos = torch.zeros(N, dtype=torch.long, device=device)
        pos[sorted_idx] = torch.arange(N, device=device)
        sorted_indices_per_dir.append(sorted_idx)
        pos_per_dir.append(pos)

    # Step 3: 对每个节点，融合多个方向的窗口候选，并 rerank
    print("Step 3/3: 候选融合与精确 rerank")
    topm_indices = torch.zeros(N, m, dtype=torch.long, device='cpu')
    half_w = w // 2

    for i in range(N):
        candidates = set()
        # 收集所有方向窗口内的节点索引
        for k in range(K):
            p = pos_per_dir[k][i].item()
            start = max(0, p - half_w)
            end = min(N, p + half_w + 1)
            window = sorted_indices_per_dir[k][start:end]
            candidates.update(window.tolist())
        candidates.discard(i)  # 排除自身

        # 安全回退：如果候选池为空，回退到全局 Top‑m
        if not candidates:
            all_sim = node_embeddings[i] @ node_embeddings.T
            all_sim[i] = -float('inf')
            topm_indices[i] = torch.topk(all_sim, k=m)[1].cpu()
            continue

        cand_list = list(candidates)
        # 如果候选数大于 m，则计算精确相似度并取 top-m
        if len(cand_list) > m:
            cand_tensor = torch.tensor(cand_list, device=device)
            sims = node_embeddings[i] @ node_embeddings[cand_tensor].T
            _, topk_idx = torch.topk(sims, k=m)
            topm_indices[i] = cand_tensor[topk_idx].cpu()
        else:
            # 候选不足 m，则重复填充至 m 个
            if len(cand_list) > 0:
                repeat_times = (m + len(cand_list) - 1) // len(cand_list)
                padded_list = (cand_list * repeat_times)[:m]
                topm_indices[i] = torch.tensor(padded_list, dtype=torch.long)
            else:
                topm_indices[i, :] = -1

    print(f"检索完成，每个节点获得最多 {m} 个语义邻居")
    print("=========================================\n")
    return topm_indices


from dataclasses import dataclass, field
@dataclass
class HLArguments:
    """
    HL（概念嵌入）相关的实验参数
    """
    R: int = field(
        default=8,
        metadata={"help": "随机排序方向数（SAM不使用）"}
    )
    m: int = field(
        default=4,
        metadata={"help": "每个节点的Top-m邻居数"}
    )
    w: int = field(
        default=8,
        metadata={"help": "窗口大小（SAM使用，若None则设为2*m）"}
    )
    K: int = field(
        default=64,
        metadata={"help": "MCNA锚点数量（SAM不使用）"}
    )
    tau: float = field(
        default=0.7,
        metadata={"help": "MCNA锚点相关性阈值（SAM不使用）"}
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # 加载原始数据（包含图结构、标签等）
    data = torch.load(data_args.train_path, map_location="cpu")
    data.GCOdinemb = final_q_reps

    # ===================== 步骤1: 生成簇心（基于节点DC向量） =====================
    node_embeddings = final_q_reps[:, 0, :]  # [N, D]
    node_embeddings_np = node_embeddings.cpu().numpy()

    print("簇心")
    cluster_centers, cluster_labels = generate_cluster_centers(node_embeddings_np, random_state=training_args.seed)
    print(f"簇心矩阵形状: {cluster_centers.shape}")  # [K, D]

    # 保存簇心到 data（供后续分析）
    data.cluster_centers = cluster_centers

    # ===================== 步骤2: 使用簇心作为语义锚点进行 Top‑m 检索 =====================
    print("topm")
    m = hl_args.m
    # 从命令行读取 w，若未指定则使用默认（sam_top_m 内部会处理 None）
    w = hl_args.w
    topm_indices = sam_top_m(node_embeddings, cluster_centers, m, device, w=w)

    # ===================== 保存：data.HL 直接存储 Top‑m 邻居索引 =====================
    print(f"生成完成，topm_indices 形状: {topm_indices.shape}")  # [N, m]
    print(f"每个节点包含 {m} 个语义邻居的索引")
    data.HL = topm_indices  # 形状 [N, m]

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

    torch.save(data, data_args.train_path, _use_new_zipfile_serialization=False)
    print(f"数据已保存到: {data_args.train_path}")
    print("=========================================\n")
    #import error


if __name__ == "__main__":
    main()