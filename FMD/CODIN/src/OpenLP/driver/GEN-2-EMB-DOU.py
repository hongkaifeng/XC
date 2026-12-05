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


def rank_top_m(node_embeddings, config):
    """
    严格复现文档中的DC-RankTopM算法
    输入: node_embeddings - [N, D] 节点DC向量
    输出: topm_indices - [N, m] 每个节点的Top-m邻居索引
    """
    N, D = node_embeddings.shape
    d_prime = config["d_prime"]
    R = config["R"]
    m = config["m"]
    w = config["w"]
    device = config["device"]

    print(f"\n=== 开始执行Top-m语义邻居检索 ===")
    print(f"节点数: {N}, 嵌入维度: {D}")
    print(f"参数配置: d'={d_prime}, R={R}, m={m}, w={w}")

    # Step 1: 归一化DC向量
    print("Step 1/5: 归一化DC向量")
    node_embeddings = F.normalize(node_embeddings, p=2, dim=-1).to(device)

    # Step 2: 高斯随机投影到低维（JL引理）
    print("Step 2/5: 随机投影到低维空间")
    # 生成固定随机投影矩阵，保证可复现性
    torch.manual_seed(42)
    P = torch.randn(D, d_prime, device=device) / torch.sqrt(torch.tensor(d_prime, device=device))
    z_prime = node_embeddings @ P
    z_prime = F.normalize(z_prime, p=2, dim=-1)  # 投影后再次归一化

    # Step 3: 多方向排序
    print("Step 3/5: 多随机方向排序")
    all_positions = []  # 存储每个方向上每个节点的位置

    for r in tqdm(range(R), desc="处理排序方向"):
        # 生成随机方向向量并归一化
        a_r = torch.randn(d_prime, device=device)
        a_r = F.normalize(a_r, p=2, dim=-1)

        # 计算每个节点在该方向上的投影分数
        s_r = z_prime @ a_r

        # 排序得到索引和位置
        sorted_indices = torch.argsort(s_r, descending=True)
        pos_r = torch.zeros(N, device=device, dtype=torch.long)
        pos_r[sorted_indices] = torch.arange(N, device=device)

        all_positions.append(pos_r)

    all_positions = torch.stack(all_positions, dim=0)  # [R, N]

    # Step 4: 收集候选节点并计算投票分数
    print("Step 4/5: 收集候选并计算排序距离分数")
    # 初始化分数矩阵
    scores = torch.zeros(N, N, device=device)

    for r in range(R):
        pos_r = all_positions[r]  # [N]
        sorted_indices_r = torch.argsort(pos_r)  # [N]

        # 对每个节点，取前后w个窗口内的候选
        for i in range(N):
            p = pos_r[i].item()
            # 处理边界情况
            start = max(0, p - w)
            end = min(N, p + w + 1)

            # 获取窗口内的节点索引
            window_indices = sorted_indices_r[start:end]

            # 计算排序距离分数
            distances = torch.abs(pos_r[window_indices] - p)
            window_scores = 1.0 / (1.0 + distances)

            # 累加分数
            scores[i, window_indices] += window_scores

    # 排除自己（不能选自己作为邻居）
    scores.fill_diagonal_(-1.0)

    # Step 5: 选取得分最高的Top-m个邻居
    print("Step 5/5: 选取Top-m语义邻居")
    topm_indices = torch.topk(scores, k=m, dim=-1)[1]  # [N, m]
    #print(topm_indices.shape)
    #import error

    print(f"Top-m检索完成，每个节点生成了{m}个语义邻居")
    print("=========================================\n")

    return topm_indices.cpu()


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
            #print("batch")
            #print(batch)
            #import error
            inputsQ, inputsK = batch  # 假设batch包含输入数据和标签
            #for key in inputsQ:
            #    print(inputsQ[key])
            #    inputsQ[key] = inputsQ[key].to(device)
            #inputsK=inputsK.to(device)
            # inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播
            outputs = model(inputsQ, inputsK)
            #print(outputs.q_reps.shape)
            #import error
            all_q_reps.append(outputs.q_reps.cpu())
            # print("outputs")
            # print(len(outputs.q_reps))
            # 计算损失（如果需要）
            #try:

            #except:
            #    print("error")

            # 计算评估指标（例如准确率）
    final_q_reps = torch.cat(all_q_reps, dim=0)
    print("最终形状:", final_q_reps.shape)
    print(data_args)
    data = torch.load(data_args.train_path, map_location="cpu")  # 先加载到CPU，避免GPU显存占用
    data.GCOdinemb=final_q_reps
    #torch.save(data, data_args.train_path)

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
            n_neighbors=15,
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
            resolution_parameter=0.0005,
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
        node_embeddings = final_q_reps[:, 0, :]

        hlconfig = {
            "d_prime": 64,  # 随机投影维度
            "R": 1,  # 随机排序方向数
            "m": 64,  # 每个节点的Top-m邻居数
            "w": 64 * 2,  # 排序窗口大小（推荐2*m）
            "device": "cuda" if torch.cuda.is_available() else "cpu"
        }

        # 执行Top-m检索
        topm_indices = rank_top_m(node_embeddings, hlconfig)

        # 生成每个节点的HL：形状[N, m, D]，每个节点的HL是其Top-m邻居的DC向量
        N, D = node_embeddings.shape
        m = hlconfig["m"]
        HL = topm_indices
        # HL = torch.zeros(N, m, D, dtype=torch.float32)

        # for i in tqdm(range(N), desc="构建每个节点的HL"):
        #    HL[i] = node_embeddings[topm_indices[i]]

        print(f"生成完成，HL形状: {HL.shape}")
        print(f"每个节点包含{m}个语义邻居的嵌入")
        print(HL)
        print(HL.shape)
        # 保存到data中（注意：现在HL是每个节点独立的，不是全局的）
        data.HL2 = HL

        print(data)
        print(data.HL1)
        print(data.HL2)
        #import error




        torch.save(data, data_args.train_path)
        #eport error




if __name__ == "__main__":
    main()
