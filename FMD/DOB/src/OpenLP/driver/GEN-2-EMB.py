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


# ===================== SAM Top‑m 检索（从 GEN-2-EMB-SAM.py 移植）=====================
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


def calculate_ncc_metrics(evalpred: EvalPrediction):
    '''
    This function is for coarse-grained classificaion evaluation.
    '''
    device = torch.device("cpu")
    scores, labels = evalpred.scores.to(device), evalpred.target.to(device)
    preds = np.argmax(scores, 1)

    recall_macro = recall_score(labels, preds, average='macro',zero_division=0)
    precision_macro = precision_score(labels, preds, average='macro',zero_division=0)
    F1_macro = f1_score(labels, preds, average='macro',zero_division=0)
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
#from OpenLP.trainer import GCDenseTrainer
#from OpenLP.utils import calculate_ncc_metrics
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, set_seed
from transformers.integrations import TensorBoardCallback

LABEL_FILE_NAME = "label_name.txt"

logger = logging.getLogger(__name__)

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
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
    test_dataset = GenGraphDataset( data_args, shuffle_seed=training_args.seed,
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
        for batch in eval_dataloader:
            inputsQ, inputsK = batch
            # 前向传播
            outputs = model(inputsQ, inputsK)
            all_q_reps.append(outputs.q_reps.cpu())
    final_q_reps = torch.cat(all_q_reps, dim=0)
    print("最终形状:", final_q_reps.shape)
    print(data_args)
    data = torch.load(data_args.train_path, map_location="cpu")  # 先加载到CPU，避免GPU显存占用
    data.GCOdinemb = final_q_reps

    # ===================== 全局注意力聚类模块（文档复现）=====================
    import numpy as np
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import normalize
    node_embeddings = final_q_reps[:, 0, :].cpu().numpy()  # [n, d]

    # 2. 归一化（适合余弦距离聚类）
    if 1:
        from sklearn.decomposition import PCA
        node_embeddings_norm = normalize(node_embeddings, norm='l2')
        import umap
        reducer = umap.UMAP(
            n_neighbors=20,
            n_components=20,
            min_dist=0.0,
            metric="cosine",
            random_state=42
        )

        X_umap = reducer.fit_transform(node_embeddings_norm)
        print(X_umap)
        print(X_umap.shape)
        import numpy as np
        from sklearn.neighbors import kneighbors_graph

        A = kneighbors_graph(
            X_umap,
            n_neighbors=10,
            mode="distance",
            metric="euclidean",
            include_self=False
        )
        print(A)

        import igraph as ig
        import leidenalg as la
        import numpy as np

        sources, targets = A.nonzero()

        # 距离越小，相似度越高
        weights = 1 / (1 + A.data)

        g = ig.Graph(
            n=X_umap.shape[0],
            edges=list(zip(sources, targets)),
            directed=False
        )

        g.es["weight"] = weights

        partition = la.find_partition(
            g,
            la.CPMVertexPartition,
            weights="weight",
            resolution_parameter=0.005,
            #resolution_parameter=0.5,
            seed=42
        )

        labels = np.array(partition.membership)

        print(labels)
        print(list(labels), 'label')
        # 4. 处理噪声点(-1)，统计有效簇K
        unique_clusters = np.unique(labels)
        unique_clusters = unique_clusters[unique_clusters != -1]
        K = len(unique_clusters)
        print(unique_clusters)
        print(f"聚类完成：有效簇数量 K = {K}")

        # 5. 计算每个簇的均值表示（公式3：簇内节点求平均）
        cluster_centers = []
        for k in unique_clusters:
            mask = (labels == k)
            center = node_embeddings[mask].mean(axis=0)
            cluster_centers.append(center)

        # 6. 构建全局簇表示矩阵 H_L ∈ R^(K×d)
        if K > 0:
            H_L = torch.tensor(np.array(cluster_centers), dtype=torch.float32)
        else:
            # 无有效簇时 fallback 为自身
            H_L = final_q_reps
            K = final_q_reps.shape[0]

        print(f"全局簇矩阵 H_L 形状: {H_L.shape}")
        data.HL1 = H_L
        node_embeddings = final_q_reps[:, 0, :]   # [N, D]

        # ===================== 使用 SAM‑TopM 替换 DC‑RankTopM =====================
        # 配置 SAM 参数（可从命令行或硬编码，这里沿用原 m 和 w 值）
        m = 4          # 原 hlconfig['m']
        w = 8        # 建议 2*m
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        #print("\n=== 开始执行 SAM‑TopM 语义邻居检索 ===")
        print(f"参数: m={m}, w={w}")

        # 调用 SAM‑TopM（使用簇心 H_L 作为锚点）
        topm_indices = sam_top_m(
            node_embeddings,    # [N, D]
            H_L,                # [K, D]
            m=m,
            device=device,
            w=w
        )

        # 保存邻居索引到 data.HL2（形状 [N, m]）
        data.HL2 = topm_indices
        print(f"生成完成，data.HL2 形状: {data.HL2.shape}")
        print("=========================================\n")

        # ===================== 新增：随机采样正边索引 =====================
        j = 2
        print(f"开始从每个节点的Top-{m}邻居中随机采样 {j} 个构建正边...")
        N = topm_indices.size(0)
        src_list = []
        dst_list = []
        for i in range(N):
            neighbors = topm_indices[i].tolist()
            # 如果邻居数量小于 j，则重复采样（允许重复）
            if len(neighbors) < j:
                # 有放回采样
                chosen = np.random.choice(neighbors, size=j, replace=True).tolist()
            else:
                # 无放回采样
                chosen = np.random.choice(neighbors, size=j, replace=False).tolist()
            src_list.extend([i] * j)
            dst_list.extend(chosen)

        # 转换为 tensor，形状 (2, N*j)
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        data.train_pos_edge_index1 = edge_index
        print(f"正边索引形状: {edge_index.shape}")
        print("正边索引示例 (前5列):", edge_index[:, :5])

        # 打印样例
        print(data)
        print(data.HL1)
        print(data.HL2)
        #import error

        torch.save(data, data_args.train_path)
        #eport error


if __name__ == "__main__":
    main()