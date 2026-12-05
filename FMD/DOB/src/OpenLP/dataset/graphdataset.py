import os
import glob
import random

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from datasets import load_dataset
from torch_geometric.data import Data
from torch_geometric.utils import subgraph, to_undirected
from torch_geometric.utils import to_networkx, from_networkx
from torch_geometric.loader import NeighborLoader
import networkx as nx
from typing import List, Tuple, Dict
import time
import time
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from typing import List


def is_bidirectional(data: Data, strict: bool = False) -> bool:
    """
    检查PyG图数据对象是否为双向图

    参数:
    data (Data): PyG图数据对象
    strict (bool): 是否严格检查（每个边都必须有反向边且仅出现一次）

    返回:
    bool: 如果是双向图返回True，否则返回False
    """
    edge_index = data.edge_index

    # 创建边的集合 (i, j)
    edges = set()
    for i in range(edge_index.size(1)):
        src, dst = edge_index[0, i].item(), edge_index[1, i].item()
        edges.add((src, dst))

    # 检查每条边是否都有反向边
    for src, dst in edges:
        if (dst, src) not in edges:
            return False

    # 严格模式下，检查反向边的数量是否与原始边相同
    if strict:
        return len(edges) == edge_index.size(1) // 2

    return True


def remove_node(data, node_id):
    """删除指定节点（保证设备一致性）"""
    # 自动匹配输入数据的设备
    device = data.x.device if hasattr(data, 'x') and data.x is not None else torch.device('cpu')
    remaining_nodes = torch.tensor(
        [i for i in range(data.num_nodes) if i != node_id],
        dtype=torch.long,
        device=device
    )

    # 子图生成（自动处理边索引）
    edge_index, _ = subgraph(
        subset=remaining_nodes,
        edge_index=data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes
    )

    # 构造新Data并保证设备一致
    new_data = Data(
        x=data.x[remaining_nodes] if hasattr(data, 'x') else None,
        edge_index=edge_index,
        **{k: v for k, v in data.items() if k not in {'x', 'edge_index', 'y'}}
    )
    return new_data.to(device)


def remove_unreachable_nodes(data, center_node):
    """删除无法连通到中心节点的节点（设备兼容）"""
    # NetworkX仅支持CPU，临时转CPU处理拓扑
    data_cpu = data.cpu()
    G = to_networkx(data_cpu, to_undirected=False)
    G_reversed = G.reverse()

    # BFS找可达节点
    reachable_nodes = set()
    queue = [center_node]
    visited = set([center_node])
    while queue:
        current_node = queue.pop(0)
        reachable_nodes.add(current_node)
        for neighbor in G_reversed.neighbors(current_node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    # 转回原设备
    device = data.x.device if hasattr(data, 'x') and data.x is not None else torch.device('cpu')
    reachable_nodes_tensor = torch.tensor(list(reachable_nodes), dtype=torch.long, device=device)

    # 生成子图
    edge_index, _ = subgraph(
        subset=reachable_nodes_tensor,
        edge_index=data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes
    )

    new_data = Data(
        x=data.x[reachable_nodes_tensor] if hasattr(data, 'x') else None,
        edge_index=edge_index,
        **{k: v for k, v in data.items() if k not in {'x', 'edge_index', 'y'}}
    )
    return new_data


def filter_edges_by_direction(edge_index):
    """
    筛选边索引，只保留标号较大的节点到标号较小的节点的边

    参数:
    edge_index: 形状为 [2, num_edges] 的边索引张量

    返回:
    filtered_edge_index: 筛选后的边索引张量
    """
    # 获取每条边的源节点和目标节点
    src = edge_index[0]
    dst = edge_index[1]

    # 创建掩码，保留 src > dst 的边
    mask = src > dst

    # 应用掩码筛选边
    filtered_edge_index = edge_index[:, mask]

    return filtered_edge_index


def make_edge_index_bidirectional(edge_index):
    reversed_edge_index = edge_index.flip(0)
    bidirectional_edge_index = torch.cat([edge_index, reversed_edge_index], dim=1)
    bidirectional_edge_index = torch.unique(bidirectional_edge_index, dim=1)

    # 确保张量是连续的
    return bidirectional_edge_index.contiguous()

class PreTrainGraphDataset(Dataset):
    """
    增强版训练数据集（链接预测），加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于训练的图dataset（加载cemb/cembatt）")
        self.data_args = data_args
        #print(data_args)
        #self.max_len = 8
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据（含cemb/cembatt）
        data_path = self.data_args.train_path
        self.data = torch.load(data_path, map_location="cpu")
        print(self.data)
        # 核心：加载预生成的Concept嵌入和注意力掩码
        self.cemb = self.data.GCOdinemb  # [n_nodes, seq_len, emb_dim]
        self.cembatt = self.data.cembatt  # [n_nodes, seq_len]
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]
        self.HL=self.data.HL2
        self.GBATT = self.data.HL1

        # 基础数据
        self.text = self.data.text
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.nodenum = len(self.text)

        # 构建双向训练图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.train_graph = Data(
            x=torch.arange(self.nodenum, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []

        # 构建训练样本（验证边前32条）
        #train_sample = self.data.val_pos_edge_index.t()[:32]
        train_sample = self.data.train_pos_edge_index.t()
        nobio_train_sample = [i for i in train_sample.tolist()]
        self.train_sample = torch.tensor(nobio_train_sample, dtype=torch.long)

        print(f"训练数据集加载完成：")
        print(f"  - 节点数: {self.nodenum}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 训练样本数: {len(self.train_sample)}")
        #import error

    def __len__(self):
        return len(self.train_sample)

    def process_fn(self, example):
        """处理单个样本：图采样 + 加载预生成嵌入"""
        start = time.perf_counter()
        Q_indic, K_indic = example[0], example[1]
        #print(Q_indic, K_indic)
        # ========== Q子图处理 ==========
        loaderQ = NeighborLoader(
            self.train_graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([Q_indic])
        )
        Qsubgraph_batch = next(iter(loaderQ))
        Qsubgraph_batch.x = Qsubgraph_batch.n_id
        #print(Qsubgraph_batch)
        #print(Qsubgraph_batch.x)
        #print(Qsubgraph_batch.edge_index)
        # 移除K节点+清理不可达节点
        if K_indic in Qsubgraph_batch.n_id and Q_indic != K_indic:
            index = Qsubgraph_batch.x.tolist().index(K_indic.item())
            Qsubgraph_batch = remove_node(Qsubgraph_batch, index)
            Qsubgraph_batch = remove_unreachable_nodes(Qsubgraph_batch, 0)

        # 过滤双向边
        Qsubgraph_batch.edge_index = filter_edges_by_direction(Qsubgraph_batch.edge_index)
        HL_idx = self.HL[Q_indic]
        HL1=self.cemb[HL_idx][:, 0, :]

        # 加载Q子图节点的嵌入和掩码
        q_node_indices = Qsubgraph_batch.x.tolist()
        q_emb = self.cemb[q_node_indices]  # [num_q, seq_len, emb_dim]
        q_attn = self.cembatt[q_node_indices]  # [num_q, seq_len]

        # ========== K子图处理 ==========
        loaderK = NeighborLoader(
            self.train_graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([K_indic])
        )
        Ksubgraph_batch = next(iter(loaderK))
        Ksubgraph_batch.x = Ksubgraph_batch.n_id
        #print(Ksubgraph_batch)
        #print(Ksubgraph_batch.x)
        #print(Ksubgraph_batch.edge_index)
        # 移除Q节点+清理不可达节点
        if Q_indic in Ksubgraph_batch.n_id and Q_indic != K_indic:
            index = Ksubgraph_batch.x.tolist().index(Q_indic.item())
            #print(index)
            Ksubgraph_batch = remove_node(Ksubgraph_batch, index)
            Ksubgraph_batch = remove_unreachable_nodes(Ksubgraph_batch, 0)

        # 过滤双向边
        Ksubgraph_batch.edge_index = filter_edges_by_direction(Ksubgraph_batch.edge_index)

        # 加载K子图节点的嵌入和掩码
        k_node_indices = Ksubgraph_batch.x.tolist()
        k_emb = self.cemb[k_node_indices]  # [num_k, seq_len, emb_dim]
        k_attn = self.cembatt[k_node_indices]  # [num_k, seq_len]
        #print(q_emb)
        #print(q_attn)
        #print(q_emb.shape)
        #print(q_attn.shape)
        #
        #import error
        end = time.perf_counter()
        #HL2 = self.HL[K_indic]

        HL_idx = self.HL[K_indic]
        HL2 = self.cemb[HL_idx][:, 0, :]

        #print({
        #    "x1_emb": q_emb,  # Q子图嵌入序列
        #    "x1_attn": q_attn,  # Q子图注意力掩码
        #    "edge1": Qsubgraph_batch.edge_index})
        #print(HL1.shape)
        #print(HL2.shape)
        #import error
        return {
            "x1_emb": q_emb,  # Q子图嵌入序列
            "x1_attn": q_attn,  # Q子图注意力掩码
            "edge1": Qsubgraph_batch.edge_index,
            "x2_emb": k_emb,  # K子图嵌入序列
            "x2_attn": k_attn,  # K子图注意力掩码
            "edge2": Ksubgraph_batch.edge_index,
            "HL1":HL1,
            "HL2": HL2,
            "GBATT":self.GBATT
            # 调试用
        }

    def __getitem__(self, index):
        example = self.train_sample[index]
        return self.process_fn(example)


# ===================== 训练数据集（链接预测） =====================
class TrainGraphDataset(Dataset):
    """
    增强版训练数据集（链接预测），加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于训练的图dataset（加载cemb/cembatt）")
        self.data_args = data_args
        #print(data_args)
        #self.max_len = 8
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据（含cemb/cembatt）
        data_path = self.data_args.train_path
        self.data = torch.load(data_path, map_location="cpu")

        # 核心：加载预生成的Concept嵌入和注意力掩码
        self.cemb = self.data.GCOdinemb  # [n_nodes, seq_len, emb_dim]
        self.cembatt = self.data.cembatt  # [n_nodes, seq_len]
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]



        # 基础数据
        self.text = self.data.text
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.nodenum = len(self.text)

        # 构建双向训练图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.train_graph = Data(
            x=torch.arange(self.nodenum, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []

        # 构建训练样本（验证边前32条）
        train_sample = self.data.val_pos_edge_index.t()[:32]
        #train_sample = self.data.train_pos_edge_index.t()
        nobio_train_sample = [i for i in train_sample.tolist()]
        self.train_sample = torch.tensor(nobio_train_sample, dtype=torch.long)
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1


        print(f"训练数据集加载完成：")
        print(f"  - 节点数: {self.nodenum}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 训练样本数: {len(self.train_sample)}")

    def __len__(self):
        return len(self.train_sample)

    def process_fn(self, example):
        """处理单个样本：图采样 + 加载预生成嵌入"""
        start = time.perf_counter()
        Q_indic, K_indic = example[0], example[1]
        # print(Q_indic, K_indic)
        # ========== Q子图处理 ==========
        loaderQ = NeighborLoader(
            self.train_graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([Q_indic])
        )
        Qsubgraph_batch = next(iter(loaderQ))
        Qsubgraph_batch.x = Qsubgraph_batch.n_id
        # print(Qsubgraph_batch)
        # print(Qsubgraph_batch.x)
        # print(Qsubgraph_batch.edge_index)
        # 移除K节点+清理不可达节点
        if K_indic in Qsubgraph_batch.n_id and Q_indic != K_indic:
            index = Qsubgraph_batch.x.tolist().index(K_indic.item())
            Qsubgraph_batch = remove_node(Qsubgraph_batch, index)
            Qsubgraph_batch = remove_unreachable_nodes(Qsubgraph_batch, 0)

        # 过滤双向边
        Qsubgraph_batch.edge_index = filter_edges_by_direction(Qsubgraph_batch.edge_index)
        HL_idx = self.HL[Q_indic]
        HL1 = self.cemb[HL_idx][:, 0, :]

        # 加载Q子图节点的嵌入和掩码
        q_node_indices = Qsubgraph_batch.x.tolist()
        q_emb = self.cemb[q_node_indices]  # [num_q, seq_len, emb_dim]
        q_attn = self.cembatt[q_node_indices]  # [num_q, seq_len]

        # ========== K子图处理 ==========
        loaderK = NeighborLoader(
            self.train_graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([K_indic])
        )
        Ksubgraph_batch = next(iter(loaderK))
        Ksubgraph_batch.x = Ksubgraph_batch.n_id
        # print(Ksubgraph_batch)
        # print(Ksubgraph_batch.x)
        # print(Ksubgraph_batch.edge_index)
        # 移除Q节点+清理不可达节点
        if Q_indic in Ksubgraph_batch.n_id and Q_indic != K_indic:
            index = Ksubgraph_batch.x.tolist().index(Q_indic.item())
            # print(index)
            Ksubgraph_batch = remove_node(Ksubgraph_batch, index)
            Ksubgraph_batch = remove_unreachable_nodes(Ksubgraph_batch, 0)

        # 过滤双向边
        Ksubgraph_batch.edge_index = filter_edges_by_direction(Ksubgraph_batch.edge_index)

        # 加载K子图节点的嵌入和掩码
        k_node_indices = Ksubgraph_batch.x.tolist()
        k_emb = self.cemb[k_node_indices]  # [num_k, seq_len, emb_dim]
        k_attn = self.cembatt[k_node_indices]  # [num_k, seq_len]
        # print(q_emb)
        # print(q_attn)
        # print(q_emb.shape)
        # print(q_attn.shape)
        #
        # import error
        end = time.perf_counter()
        # HL2 = self.HL[K_indic]

        HL_idx = self.HL[K_indic]
        HL2 = self.cemb[HL_idx][:, 0, :]

        # print({
        #    "x1_emb": q_emb,  # Q子图嵌入序列
        #    "x1_attn": q_attn,  # Q子图注意力掩码
        #    "edge1": Qsubgraph_batch.edge_index})
        # print(HL1.shape)
        # print(HL2.shape)
        # import error
        return {
            "x1_emb": q_emb,  # Q子图嵌入序列
            "x1_attn": q_attn,  # Q子图注意力掩码
            "edge1": Qsubgraph_batch.edge_index,
            "x2_emb": k_emb,  # K子图嵌入序列
            "x2_attn": k_attn,  # K子图注意力掩码
            "edge2": Ksubgraph_batch.edge_index,
            "HL1": HL1,
            "HL2": HL2,
            "GBATT": self.GBATT
            # 调试用
        }

    def __getitem__(self, index):
        example = self.train_sample[index]
        return self.process_fn(example)


# ===================== 验证数据集（链接预测） =====================
class EvalGraphDataset(Dataset):
    """
    增强版验证数据集（链接预测），加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于训练的图evaldataset（加载cemb/cembatt）")
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据
        data_path = self.data_args.eval_path
        self.data = torch.load(data_path, map_location="cpu")

        # 核心：加载嵌入和掩码
        self.cemb = self.data.GCOdinemb
        self.cembatt = self.data.cembatt
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]

        # 基础数据
        self.text = self.data.text
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.nodenum = len(self.text)

        # 构建双向训练图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.train_graph = Data(
            x=torch.arange(self.nodenum, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []

        # 构建验证样本（验证边后32条）
        train_sample = self.data.val_pos_edge_index.t()[-32:]
        nobio_train_sample = [i for i in train_sample.tolist()]
        self.train_sample = torch.tensor(nobio_train_sample, dtype=torch.long)
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1

        print(f"验证数据集加载完成：")
        print(f"  - 节点数: {self.nodenum}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 验证样本数: {len(self.train_sample)}")

    def __len__(self):
        return len(self.train_sample)

    def process_fn(self, example):
        """处理单个样本：图采样 + 加载预生成嵌入"""
        start = time.perf_counter()
        Q_indic, K_indic = example[0], example[1]
        # print(Q_indic, K_indic)
        # ========== Q子图处理 ==========
        loaderQ = NeighborLoader(
            self.train_graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([Q_indic])
        )
        Qsubgraph_batch = next(iter(loaderQ))
        Qsubgraph_batch.x = Qsubgraph_batch.n_id
        # print(Qsubgraph_batch)
        # print(Qsubgraph_batch.x)
        # print(Qsubgraph_batch.edge_index)
        # 移除K节点+清理不可达节点
        if K_indic in Qsubgraph_batch.n_id and Q_indic != K_indic:
            index = Qsubgraph_batch.x.tolist().index(K_indic.item())
            Qsubgraph_batch = remove_node(Qsubgraph_batch, index)
            Qsubgraph_batch = remove_unreachable_nodes(Qsubgraph_batch, 0)

        # 过滤双向边
        Qsubgraph_batch.edge_index = filter_edges_by_direction(Qsubgraph_batch.edge_index)
        HL_idx = self.HL[Q_indic]
        HL1 = self.cemb[HL_idx][:, 0, :]

        # 加载Q子图节点的嵌入和掩码
        q_node_indices = Qsubgraph_batch.x.tolist()
        q_emb = self.cemb[q_node_indices]  # [num_q, seq_len, emb_dim]
        q_attn = self.cembatt[q_node_indices]  # [num_q, seq_len]

        # ========== K子图处理 ==========
        loaderK = NeighborLoader(
            self.train_graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([K_indic])
        )
        Ksubgraph_batch = next(iter(loaderK))
        Ksubgraph_batch.x = Ksubgraph_batch.n_id
        # print(Ksubgraph_batch)
        # print(Ksubgraph_batch.x)
        # print(Ksubgraph_batch.edge_index)
        # 移除Q节点+清理不可达节点
        if Q_indic in Ksubgraph_batch.n_id and Q_indic != K_indic:
            index = Ksubgraph_batch.x.tolist().index(Q_indic.item())
            # print(index)
            Ksubgraph_batch = remove_node(Ksubgraph_batch, index)
            Ksubgraph_batch = remove_unreachable_nodes(Ksubgraph_batch, 0)

        # 过滤双向边
        Ksubgraph_batch.edge_index = filter_edges_by_direction(Ksubgraph_batch.edge_index)

        # 加载K子图节点的嵌入和掩码
        k_node_indices = Ksubgraph_batch.x.tolist()
        k_emb = self.cemb[k_node_indices]  # [num_k, seq_len, emb_dim]
        k_attn = self.cembatt[k_node_indices]  # [num_k, seq_len]
        # print(q_emb)
        # print(q_attn)
        # print(q_emb.shape)
        # print(q_attn.shape)
        #
        # import error
        end = time.perf_counter()
        # HL2 = self.HL[K_indic]

        HL_idx = self.HL[K_indic]
        HL2 = self.cemb[HL_idx][:, 0, :]

        # print({
        #    "x1_emb": q_emb,  # Q子图嵌入序列
        #    "x1_attn": q_attn,  # Q子图注意力掩码
        #    "edge1": Qsubgraph_batch.edge_index})
        # print(HL1.shape)
        # print(HL2.shape)
        # import error
        return {
            "x1_emb": q_emb,  # Q子图嵌入序列
            "x1_attn": q_attn,  # Q子图注意力掩码
            "edge1": Qsubgraph_batch.edge_index,
            "x2_emb": k_emb,  # K子图嵌入序列
            "x2_attn": k_attn,  # K子图注意力掩码
            "edge2": Ksubgraph_batch.edge_index,
            "HL1": HL1,
            "HL2": HL2,
            "GBATT": self.GBATT
            # 调试用
        }

    def __getitem__(self, index):
        example = self.train_sample[index]
        return self.process_fn(example)


# ===================== 测试数据集（链接预测） =====================
class TestGraphDataset(Dataset):
    """
    测试数据集（链接预测），加载预生成的cemb/cembatt（GPU优化）
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于测试的图dataset（加载cemb/cembatt）")
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"当前设备: {self.device}")

        # 加载预处理数据并移至设备
        data_path = self.data_args.eval_path
        self.data = torch.load(data_path, map_location=self.device)
        print(self.data)

        # 核心：加载嵌入和掩码（移至GPU）
        self.cemb = self.data.GCOdinemb.to(self.device)
        #self.cemb = self.data.cemb.to(self.device)
        self.cembatt = self.data.cembatt.to(self.device)
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]

        # 基础数据
        self.text = self.data.text
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.nodenum = len(self.text)*2

        # 构建双向训练图（移至GPU）
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index).to(self.device)
        x = torch.arange(self.nodenum, dtype=torch.long, device=self.device).view(-1, 1)
        self.train_graph = Data(x=x, edge_index=biotrain_pos_edge_index).to(self.device)

        self.neibor = []
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1

        # 构建测试样本（移至GPU）
        train_sample = self.data.test_pos_edge_index.t().to(self.device)
        nobio_train_sample = [i for i in train_sample.tolist()]
        self.train_sample = torch.tensor(nobio_train_sample, dtype=torch.long, device=self.device)

        print(f"测试数据集加载完成：")
        print(f"  - 节点数: {self.nodenum}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 测试样本数: {len(self.train_sample)}")

    def __len__(self):
        return len(self.train_sample)

    def process_fn(self, example):
        """单样本处理（GPU优化）"""
        start = time.perf_counter()
        Q_indic, K_indic = example[0], example[1]
        print(Q_indic, K_indic)

        # ========== Q子图处理（CPU采样→GPU加载） ==========
        loaderQ = NeighborLoader(
            self.train_graph.cpu(),
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([Q_indic.cpu().item()])
        )
        Qsubgraph_batch = next(iter(loaderQ)).to(self.device)
        Qsubgraph_batch.x = Qsubgraph_batch.n_id

        if K_indic in Qsubgraph_batch.n_id and Q_indic != K_indic:
            index = (Qsubgraph_batch.n_id == K_indic).nonzero(as_tuple=True)[0].item()
            Qsubgraph_batch = remove_node(Qsubgraph_batch, index)
            Qsubgraph_batch = remove_unreachable_nodes(Qsubgraph_batch, 0)

        Qsubgraph_batch.edge_index = filter_edges_by_direction(Qsubgraph_batch.edge_index)
        q_node_indices = Qsubgraph_batch.x.cpu().tolist()
        q_emb = self.cemb[q_node_indices].to(self.device)
        q_attn = self.cembatt[q_node_indices].to(self.device)
        #HL1 = self.HL[Q_indic]

        HL_idx = self.HL[Q_indic]
        HL1 = self.cemb[HL_idx][:, 0, :]
        # ========== K子图处理（CPU采样→GPU加载） ==========
        loaderK = NeighborLoader(
            self.train_graph.cpu(),
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([K_indic.cpu().item()])
        )
        Ksubgraph_batch = next(iter(loaderK)).to(self.device)
        Ksubgraph_batch.x = Ksubgraph_batch.n_id

        if Q_indic in Ksubgraph_batch.n_id and Q_indic != K_indic:
            index = (Ksubgraph_batch.n_id == Q_indic).nonzero(as_tuple=True)[0].item()
            Ksubgraph_batch = remove_node(Ksubgraph_batch, index)
            Ksubgraph_batch = remove_unreachable_nodes(Ksubgraph_batch, 0)

        Ksubgraph_batch.edge_index = filter_edges_by_direction(Ksubgraph_batch.edge_index)

        k_node_indices = Ksubgraph_batch.x.cpu().tolist()
        #k_node_indices = [random.randint(0,2707)+2708]
        #k_node_indices = Qsubgraph_batch.x.cpu().tolist()
        k_emb = self.cemb[k_node_indices].to(self.device)
        k_attn = self.cembatt[k_node_indices].to(self.device)

        end = time.perf_counter()
        #print("x1_emb", q_emb)
        #print("x2_emb", k_emb)
        #import error

        #HL2 = self.HL[K_indic]

        HL_idx = self.HL[K_indic]
        HL2 = self.cemb[HL_idx][:, 0, :]
        #print({
        #    "x1_emb": q_emb,  # Q子图嵌入序列
        #    "x1_attn": q_attn,  # Q子图注意力掩码
        #    "edge1": Qsubgraph_batch.edge_index})
        #print(HL1.shape)
        #print(HL2.shape)
        #import error
        return {
            "x1_emb": q_emb,  # Q子图嵌入序列
            "x1_attn": q_attn,  # Q子图注意力掩码
            "edge1": Qsubgraph_batch.edge_index,
            "x2_emb": k_emb,  # K子图嵌入序列
            "x2_attn": k_attn,  # K子图注意力掩码
            "edge2": Ksubgraph_batch.edge_index,
            "HL1":HL1,
            "HL2": HL2,
            "GBATT": self.GBATT
            # 调试用
        }

    def __getitem__(self, index):
        example = self.train_sample[index]
        return self.process_fn(example)


# ===================== 分类任务-训练数据集 =====================
class TrainNCCGraphDataset(Dataset):
    """
    分类任务训练数据集，加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于分类的图dataset（加载cemb/cembatt）")
        print(data_args)
        self.data_args = data_args
        self.max_len = data_args.max_len
        #self.max_len = data_args.max_len
        #self.max_len = 8
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据
        data_path = self.data_args.train_path
        self.data = torch.load(data_path, map_location="cpu")

        # 核心：加载嵌入和掩码
        self.cemb = self.data.GCOdinemb
        self.cembatt = self.data.cembatt
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1
        # 基础数据
        self.text = self.data.text
        self.labels = self.data.label  # 分类标签
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.n_nodes = len(self.text)

        # 构建图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.graph = Data(
            x=torch.arange(self.n_nodes, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []

        # 训练节点索引
        self.train_indices = self.data.trainindex.tolist()

        print(f"分类训练数据集加载完成:")
        print(f"  - 节点数: {self.n_nodes}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 训练样本数: {len(self.train_indices)}")

    def __len__(self):
        return len(self.train_indices)

    def process_fn(self, node_idx):
        """处理单个分类样本"""
        start = time.perf_counter()

        # 获取标签
        label = self.labels[node_idx].item()

        # 采样子图
        loader = NeighborLoader(
            self.graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([node_idx])
        )
        subgraph_batch = next(iter(loader))
        subgraph_batch.x = subgraph_batch.n_id

        # 过滤双向边
        subgraph_batch.edge_index = filter_edges_by_direction(subgraph_batch.edge_index)

        # 加载子图节点的嵌入和掩码
        node_indices = subgraph_batch.x.tolist()
        node_emb = self.cemb[node_indices]  # [num_nodes, seq_len, emb_dim]
        node_attn = self.cembatt[node_indices]  # [num_nodes, seq_len]
        #HL = self.HL[node_indices].squeeze(dim=0)

        HL_idx = self.HL[node_idx]
        HL = self.cemb[HL_idx][:, 0, :]



        end = time.perf_counter()
        #print(HL)
        #print(HL.shape)
        #import error
        return {
            'x1_emb': node_emb,  # 子图节点嵌入序列
            'x1_attn': node_attn,  # 子图节点注意力掩码
            'edge1': subgraph_batch.edge_index,
            'label': label,  # 分类标签
            "HL": HL,
            "GBATT": self.GBATT
        }

    def __getitem__(self, index):
        node_idx = self.train_indices[index]
        return self.process_fn(node_idx)


# ===================== 分类任务-验证数据集 =====================
class EvalNCCGraphDataset(Dataset):
    """
    分类任务验证数据集，加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于分类的图dataset（加载cemb/cembatt）")
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据
        data_path = self.data_args.eval_path
        self.data = torch.load(data_path, map_location="cpu")

        # 核心：加载嵌入和掩码
        self.cemb = self.data.GCOdinemb
        self.cembatt = self.data.cembatt
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]

        # 基础数据
        self.text = self.data.text
        self.labels = self.data.label
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.n_nodes = len(self.text)

        # 构建图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.graph = Data(
            x=torch.arange(self.n_nodes, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []

        # 验证节点索引
        self.train_indices = self.data.valindex.tolist()
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1
        print(f"分类验证数据集加载完成:")
        print(f"  - 节点数: {self.n_nodes}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 验证样本数: {len(self.train_indices)}")

    def __len__(self):
        return len(self.train_indices)

    def process_fn(self, node_idx):
        """处理单个分类样本"""
        start = time.perf_counter()

        # 获取标签
        label = self.labels[node_idx].item()

        # 采样子图
        loader = NeighborLoader(
            self.graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([node_idx])
        )
        subgraph_batch = next(iter(loader))
        subgraph_batch.x = subgraph_batch.n_id

        # 过滤双向边
        subgraph_batch.edge_index = filter_edges_by_direction(subgraph_batch.edge_index)

        # 加载嵌入和掩码
        node_indices = subgraph_batch.x.tolist()
        node_emb = self.cemb[node_indices]
        node_attn = self.cembatt[node_indices]
        #HL = self.HL[node_indices].squeeze(dim=0)

        HL_idx = self.HL[node_idx]
        HL = self.cemb[HL_idx][:, 0, :]



        end = time.perf_counter()
        #print(f"标签: {label}, 子图节点数: {len(node_indices)}")
        return {
            'x1_emb': node_emb,
            'x1_attn': node_attn,
            'edge1': subgraph_batch.edge_index,
            'label': label,
            "HL": HL,
            "GBATT": self.GBATT
        }

    def __getitem__(self, index):
        node_idx = self.train_indices[index]
        return self.process_fn(node_idx)


# ===================== 分类任务-测试数据集 =====================
class TestNCCGraphDataset(Dataset):
    """
    分类任务测试数据集，加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print(data_args)
        print("这里是用于分类的图dataset（加载cemb/cembatt）")
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据
        data_path = self.data_args.eval_path
        self.data = torch.load(data_path, map_location="cpu")

        # 核心：加载嵌入和掩码
        self.cemb = self.data.GCOdinemb
        self.cembatt = self.data.cembatt
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]

        # 基础数据
        self.text = self.data.text
        self.labels = self.data.label
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.n_nodes = len(self.text)

        # 构建图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.graph = Data(
            x=torch.arange(self.n_nodes, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1
        # 测试节点索引
        self.train_indices = self.data.testindex.tolist()

        print(f"分类测试数据集加载完成:")
        print(f"  - 节点数: {self.n_nodes}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 测试样本数: {len(self.train_indices)}")

    def __len__(self):
        return len(self.train_indices)

    def process_fn(self, node_idx):
        """处理单个分类样本"""
        start = time.perf_counter()

        # 获取标签
        label = self.labels[node_idx].item()

        # 采样子图
        loader = NeighborLoader(
            self.graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([node_idx])
        )
        subgraph_batch = next(iter(loader))
        subgraph_batch.x = subgraph_batch.n_id

        # 过滤双向边
        subgraph_batch.edge_index = filter_edges_by_direction(subgraph_batch.edge_index)

        # 加载嵌入和掩码
        node_indices = subgraph_batch.x.tolist()
        node_emb = self.cemb[node_indices]
        node_attn = self.cembatt[node_indices]
        #HL = self.HL[node_indices].squeeze(dim=0)

        HL_idx = self.HL[node_idx]
        HL = self.cemb[HL_idx][:, 0, :]

        end = time.perf_counter()
        #print(f"标签: {label}, 子图节点ID范围: {min(node_indices)} 到 {max(node_indices)}")
        return {
            'x1_emb': node_emb,
            'x1_attn': node_attn,
            'edge1': subgraph_batch.edge_index,
            'label': label,
            "HL": HL,
            "GBATT": self.GBATT
        }

    def __getitem__(self, index):
        node_idx = self.train_indices[index]
        return self.process_fn(node_idx)


class TextGraphDataset(Dataset):
    """
    测试数据集（链接预测），加载预生成的cemb/cembatt（GPU优化）
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于测试的图dataset（加载cemb/cembatt）")
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data
        import error

        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"当前设备: {self.device}")

        # 加载预处理数据并移至设备
        data_path = self.data_args.eval_path
        self.data = torch.load(data_path, map_location=self.device)

        # 核心：加载嵌入和掩码（移至GPU）
        self.cemb = self.data.GCOdinemb.to(self.device)
        self.cembatt = self.data.cembatt.to(self.device)
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]

        # 基础数据
        self.text = self.data.text
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.nodenum = len(self.text)

        # 构建双向训练图（移至GPU）
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index).to(self.device)
        x = torch.arange(self.nodenum, dtype=torch.long, device=self.device).view(-1, 1)
        self.train_graph = Data(x=x, edge_index=biotrain_pos_edge_index).to(self.device)

        self.neibor = []
        self.HL = self.data.HL2
        self.GBATT = self.data.HL1

        # 构建测试样本（移至GPU）
        train_sample = self.data.test_pos_edge_index.t().to(self.device)
        nobio_train_sample = [i for i in train_sample.tolist()]
        self.train_sample = torch.tensor(nobio_train_sample, dtype=torch.long, device=self.device)

        print(f"测试数据集加载完成：")
        print(f"  - 节点数: {self.nodenum}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 测试样本数: {len(self.train_sample)}")

    def __len__(self):
        return len(self.train_sample)

    def process_fn(self, example):
        """单样本处理（GPU优化）"""
        start = time.perf_counter()
        Q_indic, K_indic = example[0], example[1]

        # ========== Q子图处理（CPU采样→GPU加载） ==========
        loaderQ = NeighborLoader(
            self.train_graph.cpu(),
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([Q_indic.cpu().item()])
        )
        Qsubgraph_batch = next(iter(loaderQ)).to(self.device)
        Qsubgraph_batch.x = Qsubgraph_batch.n_id

        if K_indic in Qsubgraph_batch.n_id:
            index = (Qsubgraph_batch.n_id == K_indic).nonzero(as_tuple=True)[0].item()
            Qsubgraph_batch = remove_node(Qsubgraph_batch, index)
            Qsubgraph_batch = remove_unreachable_nodes(Qsubgraph_batch, 0)

        Qsubgraph_batch.edge_index = filter_edges_by_direction(Qsubgraph_batch.edge_index)
        q_node_indices = Qsubgraph_batch.x.cpu().tolist()
        q_emb = self.cemb[q_node_indices].to(self.device)
        q_attn = self.cembatt[q_node_indices].to(self.device)

        # ========== K子图处理（CPU采样→GPU加载） ==========
        loaderK = NeighborLoader(
            self.train_graph.cpu(),
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([K_indic.cpu().item()])
        )
        Ksubgraph_batch = next(iter(loaderK)).to(self.device)
        Ksubgraph_batch.x = Ksubgraph_batch.n_id

        if Q_indic in Ksubgraph_batch.n_id:
            index = (Ksubgraph_batch.n_id == Q_indic).nonzero(as_tuple=True)[0].item()
            Ksubgraph_batch = remove_node(Ksubgraph_batch, index)
            Ksubgraph_batch = remove_unreachable_nodes(Ksubgraph_batch, 0)

        Ksubgraph_batch.edge_index = filter_edges_by_direction(Ksubgraph_batch.edge_index)
        k_node_indices = Ksubgraph_batch.x.cpu().tolist()
        k_emb = self.cemb[k_node_indices].to(self.device)
        k_attn = self.cembatt[k_node_indices].to(self.device)

        end = time.perf_counter()
        return {
            "x1_emb": q_emb,
            "x1_attn": q_attn,
            "edge1": Qsubgraph_batch.edge_index,
            "x2_emb": k_emb,
            "x2_attn": k_attn,
            "edge2": Ksubgraph_batch.edge_index,
            "HL": self.HL,
            "GBATT": self.GBATT
        }

    def __getitem__(self, index):
        example = self.train_sample[index]
        return self.process_fn(example)

class GenGraphDataset(Dataset):
    """
    分类任务训练数据集，加载预生成的cemb/cembatt
    """

    def __init__(
            self,
            data_args,
            trainer=None,
            shuffle_seed: int = None,
            cache_dir: str = None,
            use_pyg_data: bool = False,
    ) -> None:
        super().__init__()
        print("这里是用于分类的图dataset（加载cemb/cembatt）")
        print(data_args)
        self.data_args = data_args
        self.max_len = data_args.max_len
        #self.max_len = data_args.max_len
        #self.max_len = 8
        self.trainer = trainer
        self.use_pyg_data = use_pyg_data

        # 加载预处理数据
        data_path = self.data_args.train_path
        self.data = torch.load(data_path, map_location="cpu")

        # 核心：加载嵌入和掩码
        #self.cemb = self.data.GCOdinemb
        #import erroe
        self.cemb = self.data.cemb
        #print(self.cemb.shape,print(type(self.cemb.shape)))
        self.cembatt = self.data.cembatt
        self.emb_dim = self.cemb.shape[-1]
        self.emb_seq_len = self.cemb.shape[1]

        # 基础数据
        self.text = self.data.text
        self.labels = self.data.label  # 分类标签
        self.index_to_text = {i: text for i, text in enumerate(self.text)}
        self.n_nodes = len(self.text)

        # 构建图
        biotrain_pos_edge_index = make_edge_index_bidirectional(self.data.train_pos_edge_index)
        self.graph = Data(
            x=torch.arange(self.n_nodes, dtype=torch.long).view(-1, 1),
            edge_index=biotrain_pos_edge_index
        )
        self.neibor = []
        self.index=0
        #self.HL = self.data.HL2
        #self.GBATT = self.data.HL1
        # 训练节点索引
        #self.train_indices = self.data.trainindex.tolist()
        self.train_indices = list(range(self.n_nodes))
        #print(self.train_indices)
        #import error
        print(f"分类训练数据集加载完成:")
        print(f"  - 节点数: {self.n_nodes}")
        print(f"  - 嵌入形状: {self.cemb.shape}")
        print(f"  - 训练样本数: {len(self.train_indices)}")

    def __len__(self):
        return len(self.train_indices)

    def process_fn(self, node_idx):
        """处理单个分类样本"""
        start = time.perf_counter()

        # 获取标签
        label = torch.tensor(node_idx)

        # 采样子图
        loader = NeighborLoader(
            self.graph,
            num_neighbors=self.neibor,
            batch_size=1,
            input_nodes=torch.tensor([node_idx])
        )
        subgraph_batch = next(iter(loader))
        subgraph_batch.x = subgraph_batch.n_id

        # 过滤双向边
        subgraph_batch.edge_index = filter_edges_by_direction(subgraph_batch.edge_index)
        #print(11111111111111111111)
        # 加载子图节点的嵌入和掩码
        node_indices = subgraph_batch.x.tolist()
        node_emb = self.cemb[node_indices]  # [num_nodes, seq_len, emb_dim]
        node_attn = self.cembatt[node_indices]  # [num_nodes, seq_len]
        #HL = self.HL[node_idx]
        end = time.perf_counter()
        #print(HL.shape)

        #import error
        return {
            'x1_emb': node_emb,  # 子图节点嵌入序列
            'x1_attn': node_attn,  # 子图节点注意力掩码
            'edge1': subgraph_batch.edge_index,
            'label': label,  # 分类标签
            'HL':torch.tensor([]),
            "GBATT": torch.tensor([])
        }

    def __getitem__(self, index):
        node_idx = self.train_indices[self.index]
        self.index+=1
        #if self.index == 100:
        #    import error
        #print(self.index)
        return self.process_fn(node_idx)