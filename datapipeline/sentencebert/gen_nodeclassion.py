import torch
import json
import csv
import time
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader


def generate_node_text(data, output_path: str):
    """生成Node_text.tsv（节点编号→文本映射文件，用于后续查询）"""
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        # 按节点编号顺序写入，存储「编号-文本」映射
        for node_id in range(data.num_nodes):
            node_text = data.text[node_id]
            writer.writerow([node_id, node_text])
    print(f"Node_text.tsv已生成，保存至：{output_path}")


def filter_edges_by_direction(edge_index):
    """筛选边索引，只保留标号较大的节点到标号较小的节点的边"""
    src = edge_index[0]
    dst = edge_index[1]
    mask = src > dst
    filtered_edge_index = edge_index[:, mask]
    return filtered_edge_index


def make_edge_index_bidirectional(edge_index):
    """将单向边转换为双向边，保证邻居采样完整性"""
    reversed_edge_index = edge_index.flip(0)
    bidirectional_edge_index = torch.cat([edge_index, reversed_edge_index], dim=1)
    bidirectional_edge_index = torch.unique(bidirectional_edge_index, dim=1)
    return bidirectional_edge_index.contiguous()


def generate_node_classification(data, output_path: str, neighbor_config: list = [5, 5, 5]):
    """
    生成Node_classification.jsonl（优化版：x1存储节点编号而非文本）
    """
    bioedge = make_edge_index_bidirectional(data.train_pos_edge_index)

    # 构建采样用的图结构
    graph = Data(
        x=torch.arange(data.num_nodes, dtype=torch.long).view(-1, 1),
        edge_index=bioedge
    )

    train_indices = range(data.num_nodes)

    def process_single_node(node_idx):
        """处理单个中心节点，x1改为存储节点全局编号"""
        start = time.perf_counter()

        # 1. 获取中心节点标签（确保转换为Python int）
        label = int(data.y[node_idx].item())  # 显式转换为int
        label_name = str(data.y[node_idx])  # 确保是str类型

        # 2. 邻居子图采样
        loader = NeighborLoader(
            graph,
            num_neighbors=neighbor_config,
            batch_size=1,
            input_nodes=torch.tensor([node_idx]),
        )

        # 获取子图
        subgraph_batch = next(iter(loader))
        subgraph_batch.x = subgraph_batch.n_id  # 子图节点的全局编号
        subgraph_batch.edge_index = filter_edges_by_direction(subgraph_batch.edge_index)

        # 3. 核心改动：确保x1是Python原生列表（int类型）
        # 先将Tensor转换为numpy数组，再转列表，最后转int
        node_global_ids = subgraph_batch.x.cpu().numpy().tolist()  # 关键修复：Tensor→list
        x1 = [int(id) for id in node_global_ids]  # 确保每个元素是Python int

        # 4. 提取子图边索引（确保是Python原生列表）
        edge1 = [
            subgraph_batch.edge_index[0].cpu().numpy().tolist(),  # 修复：Tensor→list
            subgraph_batch.edge_index[1].cpu().numpy().tolist()  # 修复：Tensor→list
        ]

        end = time.perf_counter()

        return {
            "x1": x1,  # 纯Python int列表
            "edge1": edge1,  # 纯Python int列表
            "labels": [label],  # 纯Python int
            "label names": [label_name]  # 纯Python str
        }

    # 生成JSONL文件
    with open(output_path, 'w', encoding='utf-8') as f:
        for node_idx in train_indices:
            subgraph_data = process_single_node(node_idx)
            f.write(json.dumps(subgraph_data, ensure_ascii=False) + '\n')

    print(f"Node_classification.jsonl已生成，保存至：{output_path}，共{len(train_indices)}条数据")
    print("注：x1字段已改为存储节点编号，可通过Node_text.tsv映射回文本")


if __name__ == "__main__":
    # 加载数据
    data_path = "obgn3000_COdin_with_CLS3.pt"
    data = torch.load(data_path, weights_only=False)

    # 生成节点文本映射文件（关键：用于后续编号→文本转换）
    generate_node_text(data, "Node_text.tsv")

    # 生成优化后的节点分类数据文件
    generate_node_classification(
        data,
        output_path="Node_classification.jsonl",
        neighbor_config=[5, 5, 5]
    )