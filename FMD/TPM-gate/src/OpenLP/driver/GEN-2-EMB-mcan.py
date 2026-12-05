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
def mcna_top_m(node_embeddings, m, device, K=64, w=None, tau=0.7):
    """
    MCNA-Topm: 多受控非正交锚点 + 多方向排序 + 窗口截断 + 融合 + Rerank
    参数:
        node_embeddings: [N, D] 节点DC向量（应已L2归一化）
        m: 每个节点最终选取的邻居数
        device: 计算设备
        K: 锚点数量（推荐 32~128）
        w: 窗口大小（若 None 则设为 2*m）
        tau: 锚点间最大允许相关性阈值（推荐 0.5~0.8）
    返回:
        topm_indices: [N, m] 每个节点的Top‑m邻居索引（按相似度降序）
    """
    import torch
    import torch.nn.functional as F
    import numpy as np

    N, D = node_embeddings.shape
    if w is None:
        w = max(2 * m, 16)
    print(f"MCNA-Topm 检索: N={N}, K={K}, m={m}, w={w}, tau={tau}")

    # 1. 确保节点嵌入L2归一化
    node_emb = F.normalize(node_embeddings, p=2, dim=-1).to(device)

    # 2. 计算全局均值方向（所有节点的平均方向）
    global_mean = node_emb.mean(dim=0)          # [D]
    global_mean = F.normalize(global_mean, dim=0)  # 单位向量
    global_mean_np = global_mean.cpu().numpy()

    # 3. 生成 K 个受控非正交锚点
    anchors = []  # 存储最终锚点 (numpy 数组)
    attempts = 0
    max_attempts = K * 10  # 防止死循环

    while len(anchors) < K and attempts < max_attempts:
        attempts += 1
        # 随机生成方向
        r = np.random.randn(D)
        # 正交化：减去在全局均值方向上的投影
        r_proj = r - np.dot(r, global_mean_np) * global_mean_np
        r_norm = r_proj / (np.linalg.norm(r_proj) + 1e-8)

        # 检查与已有锚点的相关性
        if anchors:
            corr = [np.abs(np.dot(r_norm, a)) for a in anchors]
            if max(corr) > tau:
                continue  # 相关性过高，重新生成

        anchors.append(r_norm)

    # 如果生成的锚点不足 K，用随机正交补全（放宽阈值）
    while len(anchors) < K:
        r = np.random.randn(D)
        r_proj = r - np.dot(r, global_mean_np) * global_mean_np
        r_norm = r_proj / (np.linalg.norm(r_proj) + 1e-8)
        anchors.append(r_norm)

    anchors = np.array(anchors[:K])  # [K, D]
    anchor_tensor = torch.tensor(anchors, dtype=torch.float32, device=device)
    anchor_tensor = F.normalize(anchor_tensor, p=2, dim=-1)

    print(f"成功生成 {K} 个受控非正交锚点（实际有效 {len(anchors)} 个）")

    # 4. 计算节点与所有锚点的投影分数
    scores = node_emb @ anchor_tensor.T  # [N, K]

    # 5. 对每个锚点方向独立排序
    sorted_indices_per_dir = []
    pos_per_dir = []
    for k in range(K):
        scores_k = scores[:, k]
        sorted_idx = torch.argsort(scores_k, descending=True)
        pos = torch.zeros(N, dtype=torch.long, device=device)
        pos[sorted_idx] = torch.arange(N, device=device)
        sorted_indices_per_dir.append(sorted_idx)
        pos_per_dir.append(pos)

    # 6. 对每个节点，融合所有方向的窗口候选，并精确 Rerank
    topm_indices = torch.zeros(N, m, dtype=torch.long, device='cpu')
    half_w = w // 2

    for i in range(N):
        candidates = set()
        for k in range(K):
            p = pos_per_dir[k][i].item()
            start = max(0, p - half_w)
            end = min(N, p + half_w + 1)
            window = sorted_indices_per_dir[k][start:end]
            candidates.update(window.tolist())
        candidates.discard(i)  # 排除自身

        if not candidates:
            # 安全回退：全局 Top‑m（实际极少发生）
            all_sim = node_emb[i] @ node_emb.T
            all_sim[i] = -float('inf')
            topm_indices[i] = torch.topk(all_sim, k=m)[1].cpu()
            continue

        cand_list = list(candidates)
        if len(cand_list) > m:
            cand_tensor = torch.tensor(cand_list, device=device)
            sims = node_emb[i] @ node_emb[cand_tensor].T
            _, topk_idx = torch.topk(sims, k=m)
            topm_indices[i] = cand_tensor[topk_idx].cpu()
        else:
            # 候选不足 m，重复填充至 m 个
            if len(cand_list) > 0:
                repeat_times = (m + len(cand_list) - 1) // len(cand_list)
                padded = (cand_list * repeat_times)[:m]
                topm_indices[i] = torch.tensor(padded, dtype=torch.long)
            else:
                topm_indices[i, :] = -1

    print(f"MCNA-Topm 检索完成，每个节点获得 {m} 个语义邻居")
    return topm_indices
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
    #import error
    N, D = node_embeddings.shape
    K = cluster_centers.shape[0]
    if w is None:
        w = max(2 * m, 16)   # 建议窗口至少 2*m
    print(f"MCNA Top-m 检索: N={N}, K={K}, m={m}, w={w}")

    # 确保归一化
    node_embeddings = F.normalize(node_embeddings, p=2, dim=-1).to(device)
    cluster_centers = F.normalize(cluster_centers, p=2, dim=-1).to(device)

    # Step 1: 计算节点与所有簇心的相似度（锚点空间投影）
    print("Step 1/3: 计算锚点空间投影 (N x K)")
    scores = node_embeddings @ cluster_centers.T  # [N, K]

    # Step 2: 对每个方向独立排序，并记录排序位置
    print("Step 2/3: 多方向排序与窗口候选收集")
    # 预分配存储每个方向的排序索引和位置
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

        # 如果候选池为空（极端情况），则回退到全部节点（但不会发生）


        cand_list = list(candidates)
        # 如果候选数大于 m，则计算精确相似度并取 top-m
        if len(cand_list) > m:
            cand_tensor = torch.tensor(cand_list, device=device)
            sims = node_embeddings[i] @ node_embeddings[cand_tensor].T
            _, topk_idx = torch.topk(sims, k=m)
            topm_indices[i] = cand_tensor[topk_idx].cpu()
        else:
            # 候选不足 m，则补全（按实际候选数，不足部分可重复或留空）
            # 这里直接填充候选（不足时用 -1 占位，但后续使用需注意）
            topm_indices[i, :len(cand_list)] = torch.tensor(cand_list, dtype=torch.long)
            # 剩余位置用 -1 填充（表示无效）
            topm_indices[i, len(cand_list):] = -1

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
        metadata={"help": "随机排序方向数"}
    )
    m: int = field(
        default=32,
        metadata={"help": "每个节点的Top-m邻居数"}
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
    #cluster_centers, cluster_labels = generate_cluster_centers(node_embeddings_np, random_state=training_args.seed)
    #print(f"簇心矩阵形状: {cluster_centers.shape}")  # [K, D]

    # 可选的：保存簇心到 data（供后续分析）
    #data.cluster_centers = cluster_centers

    # ===================== 步骤2: 使用簇心作为语义锚点进行 Top‑m 检索 =====================
    print("topm")
    m = hl_args.m
    #topm_indices = sam_top_m(node_embeddings, cluster_centers, m, device)
    topm_indices = mcna_top_m(
        node_embeddings=node_embeddings,
        m=m,
        device=device,
        K=64,
        w=m * 2,
        tau=0.7
    )
    #import error

    # ===================== 保存：data.HL 直接存储 Top‑m 邻居索引 =====================
    print(f"生成完成，topm_indices 形状: {topm_indices.shape}")  # [N, m]
    print(f"每个节点包含 {m} 个语义邻居的索引")
    data.HL = topm_indices  # 形状 [N, m]


    # 如果后续训练还需要邻居嵌入，可以取消下面注释，保存到 data.HL_emb
    # N, D = node_embeddings.shape
    # HL_emb = torch.zeros(N, m, D, dtype=torch.float32)
    # for i in tqdm(range(N), desc="构建邻居嵌入"):
    #     HL_emb[i] = node_embeddings[topm_indices[i]]
    # data.HL_emb = HL_emb

    torch.save(data, data_args.train_path, _use_new_zipfile_serialization=False)
    print(f"数据已保存到: {data_args.train_path}")
    print("=========================================\n")


if __name__ == "__main__":
    main()