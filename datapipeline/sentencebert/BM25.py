import torch
import json
import random
import numpy as np
import os
import re
import time
import typing as tp
from tqdm import tqdm
from collections import defaultdict, OrderedDict
from functools import lru_cache
from rank_bm25 import BM25Okapi
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# ===================== 全局配置（PyCharm一键运行）=====================
class Config:
    # 数据集路径配置
    DATA_PATH = r"obgn3000_COdin_with_CLS2.pt"  # 原始图数据集路径
    SAVE_DATA_PATH = r"obgn3000_COdin_with_CLS3.pt"  # 优化后保存路径
    DATA_DIR = r"retrieve"  # 输出目录

    # 负样本生成配置
    NUM_NEG = 5  # 每个节点生成的负样本标签数量
    BM25_TOPK = 100  # BM25检索的Top-K候选
    MODE = "bm25+rand"  # 负样本模式：bm25 / bm25+rand
    SPLIT_RATIO = [0.8, 0.1, 0.1]  # 训练/验证/测试划分比例

    # BM25检索结果文件配置
    DOMAIN = "arxiv"
    DATASET = "ogbn_arxiv"
    BM25_MODE = "all"  # 生成all/test模式的BM25结果文件

    # 嵌入模型配置
    MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
    MAX_SENT_LENGTH = 50
    MAX_EMB_SEQ_LENGTH = 8
    EMB_PAD_VALUE = 0.0


# ===================== 1. 标签映射与嵌入工具 =====================
# 1.1 40个细类标签定义（核心：仅存储40个标签的emb/att）
FINE_CATEGORY_MAP = {
    0: "Numerical Analysis",
    1: "Multimedia",
    2: "Logic",
    3: "Computers and Society",
    4: "Cryptography & Security",
    5: "Distributed Computing",
    6: "Human-Computer Interaction",
    7: "Computational Engineering",
    8: "Networking",
    9: "Computational Complexity",
    10: "Artificial Intelligence",
    11: "Mathematical Analysis",
    12: "General Literature",
    13: "Neural Computing",
    14: "Symbolic Computation",
    15: "Computer Architecture",
    16: "Computer Vision",
    17: "Graphics",
    18: "Educational Technology",
    19: "Systems Theory",
    20: "Computer Graphics",
    21: "Other Computer Science",
    22: "Programming Languages",
    23: "Software Engineering",
    24: "Machine Learning",
    25: "Speech Recognition",
    26: "Social Information Networks",
    27: "Robotics",
    28: "Information Theory",
    29: "Performance Analysis",
    30: "Computational Linguistics",
    31: "Information Retrieval",
    32: "Mathematical Software",
    33: "Formal Methods",
    34: "Data Structures",
    35: "Operating Systems",
    36: "Game Theory",
    37: "Databases",
    38: "Digital Libraries",
    39: "Discrete Mathematics"
}

# 反向映射：标签文本→标签编号
TEXT_TO_LABEL_ID = {v: k for k, v in FINE_CATEGORY_MAP.items()}
# 所有标签编号（0-39）
ALL_LABEL_IDS = list(FINE_CATEGORY_MAP.keys())
# 所有标签文本
ALL_LABEL_TEXTS = [FINE_CATEGORY_MAP[idx] for idx in ALL_LABEL_IDS]


# 1.2 文本预处理工具
def remove_emojis(text: str) -> str:
    """移除文本中的emoji"""
    emoji_pattern = re.compile(
        "["
        "\U0001f600-\U0001f64f" "\U0001f300-\U0001f5ff" "\U0001f680-\U0001f6ff"
        "\U0001f1e0-\U0001f1ff" "\U00002702-\U000027b0" "\U000024c2-\U0001f251"
        "\U0001f900-\U0001f9ff" "\U0001f700-\U0001f77f" "\U0001f780-\U0001f7ff"
        "\U0001f800-\U0001f8ff" "\U0001fa00-\U0001fa6f" "\U0001fa70-\U0001faff"
        "\U0001f6c0-\U0001f6cf" "\U0001f6d0-\U0001f6d5" "\U0001f6f0-\U0001f6fa"
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub(r"", text)


def resplit_by_word(text: str, max_sent_length: int = 50) -> tp.List[str]:
    """按单词拆分超长句子（不截断单词）"""
    if len(text) <= max_sent_length:
        return [text.strip()]
    words = text.split()
    result, current_sent, current_len = [], [], 0
    for word in words:
        word_len = len(word) + 1 if current_sent else len(word)
        if current_len + word_len <= max_sent_length:
            current_sent.append(word)
            current_len += word_len
        else:
            if current_sent:
                result.append(" ".join(current_sent).strip())
            current_sent, current_len = [word], len(word)
    if current_sent:
        result.append(" ".join(current_sent).strip())
    return [s for s in result if len(s) > 1 and any(c.isalnum() for c in s)]


@lru_cache
def get_sent_splitter(lang: str = "en"):
    """多语言分句器"""

    def regex_splitter(text):
        sent_pattern = re.compile(r'([^.!?…]+[.!?…]+)\s+')
        sentences = sent_pattern.findall(text)
        last_sent = sent_pattern.split(text)[-1].strip()
        if last_sent:
            sentences.append(last_sent)
        return [s.strip() for s in sentences if s.strip()]

    return regex_splitter


# 1.3 标签嵌入处理器（仅生成40个标签的emb/att）
class LabelEmbeddingProcessor:
    def __init__(self):
        self.max_sent_length = Config.MAX_SENT_LENGTH
        self.max_emb_seq_length = Config.MAX_EMB_SEQ_LENGTH
        self.emb_pad_value = Config.EMB_PAD_VALUE
        self.sent_splitter = get_sent_splitter("en")

        # 设备配置
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 加载模型和Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
        self.encoder = AutoModel.from_pretrained(Config.MODEL_NAME).to(self.device)
        self.encoder.eval()

        # 嵌入维度
        self.emb_dim = self.encoder.config.hidden_size

        # 预生成40个标签的emb/att（核心优化：仅生成一次）
        self.label_embeddings, self.label_attention_masks = self._precompute_label_embeddings()

    def _pool_embeddings(self, embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """池化token嵌入为句子嵌入"""
        masked_embeddings = embeddings * attention_mask.unsqueeze(-1)
        summed = torch.sum(masked_embeddings, dim=1)
        counts = torch.clamp(torch.sum(attention_mask, dim=1, keepdim=True), min=1e-9)
        pooled = summed / counts
        pooled = F.normalize(pooled, p=2, dim=1)
        return pooled

    def generate_single_sent_emb(self, sentence: str) -> torch.Tensor:
        """生成单句嵌入"""
        encoded = self.tokenizer(
            sentence,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            model_output = self.encoder(**encoded)

        sent_emb = self._pool_embeddings(model_output[0], encoded["attention_mask"])
        return sent_emb.squeeze(0)

    def process_single_label_text(self, text: str) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """处理单个标签文本生成emb/att"""
        # 预处理
        text_clean = remove_emojis(text)
        split_sents = self.sent_splitter(text_clean)
        final_sents = []
        for sent in split_sents:
            final_sents.extend(resplit_by_word(sent, self.max_sent_length))

        # 生成嵌入
        sent_embs = []
        for sent in final_sents:
            emb = self.generate_single_sent_emb(sent)
            sent_embs.append(emb)

        # 拼接CLS
        cls_emb = F.normalize(torch.randn((1, self.emb_dim), device=self.device), p=2, dim=1)
        if len(sent_embs) == 0:
            emb_seq = torch.cat([
                cls_emb,
                torch.full((self.max_emb_seq_length - 1, self.emb_dim), self.emb_pad_value, device=self.device)
            ], dim=0)
        else:
            sent_emb_seq = torch.stack(sent_embs)
            emb_seq = torch.cat([cls_emb, sent_emb_seq], dim=0)

        # 填充/截断
        if emb_seq.shape[0] > self.max_emb_seq_length:
            emb_seq = emb_seq[:self.max_emb_seq_length, :]
        if emb_seq.shape[0] < self.max_emb_seq_length:
            pad_len = self.max_emb_seq_length - emb_seq.shape[0]
            pad_tensor = torch.full((pad_len, self.emb_dim), self.emb_pad_value, device=self.device)
            emb_seq = torch.cat([emb_seq, pad_tensor], dim=0)

        # 注意力掩码
        attention_mask = (emb_seq.sum(dim=1) != self.emb_pad_value).long()
        attention_mask[0] = 1

        return emb_seq.cpu(), attention_mask.cpu()

    def _precompute_label_embeddings(self) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """预计算40个标签的emb/att（核心：仅计算一次）"""
        print(f"预计算{len(ALL_LABEL_TEXTS)}个标签的嵌入（仅计算一次）...")
        label_embs = []
        label_atts = []

        for label_id, text in FINE_CATEGORY_MAP.items():
            emb, att = self.process_single_label_text(text)
            label_embs.append(emb)
            label_atts.append(att)

        # 转为tensor：[40, 8, 768] 和 [40, 8]
        label_embeddings = torch.stack(label_embs)
        label_attention_masks = torch.stack(label_atts)

        print(f"标签嵌入预计算完成：")
        print(f"  - 标签emb形状: {label_embeddings.shape}")
        print(f"  - 标签att形状: {label_attention_masks.shape}")
        return label_embeddings, label_attention_masks

    def get_label_emb(self, label_id: int) -> torch.Tensor:
        """通过标签编号获取emb（核心：索引访问，无需重复生成）"""
        return self.label_embeddings[label_id]

    def get_label_att(self, label_id: int) -> torch.Tensor:
        """通过标签编号获取att（核心：索引访问，无需重复生成）"""
        return self.label_attention_masks[label_id]


# ===================== 2. 数据集优化与负样本生成 =====================
def setup_environment():
    """设置随机种子和创建目录"""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    nc_dir = os.path.join(Config.DATA_DIR, "nc")
    os.makedirs(nc_dir, exist_ok=True)
    print(f"创建目录: {nc_dir}")
    return nc_dir


def save_bm25_trec_file(data, label_processor, nc_dir):
    """生成BM25检索结果文件（基于标签文本，而非节点）"""
    # 1. 提取数据：节点的标签编号
    node_label_ids = data.y.squeeze().tolist()  # [3000] 每个节点的标签编号（0-39）
    num_nodes = data.num_nodes

    # 2. 构建BM25索引（基于40个标签文本）
    print("构建BM25索引（基于40个标签文本）...")
    tokenized_corpus = [text.lower().split() for text in ALL_LABEL_TEXTS]
    bm25 = BM25Okapi(tokenized_corpus)

    # 3. 确定查询集
    if Config.BM25_MODE == "all":
        query_indices = list(range(num_nodes))
        res_file = "bm25_all_trec"
    else:
        test_start = int(num_nodes * sum(Config.SPLIT_RATIO[:2]))
        query_indices = list(range(test_start, num_nodes))
        res_file = "bm25_test_trec"

    # 4. 生成TREC格式结果文件
    res_path = os.path.join(nc_dir, res_file)
    print(f"生成BM25检索结果文件: {res_path}")

    with open(res_path, "w", encoding="utf-8") as fout:
        for node_id in tqdm(query_indices):
            # 获取节点对应的标签文本
            label_id = node_label_ids[node_id]
            query_text = FINE_CATEGORY_MAP[label_id]
            tokenized_query = query_text.lower().split()

            # BM25检索（针对40个标签）
            scores = bm25.get_scores(tokenized_query)
            topk_label_indices = np.argsort(-scores)[:Config.BM25_TOPK]

            # 写入TREC格式：节点ID Q0 标签编号 排名 分数 bm25
            for rank, label_idx in enumerate(topk_label_indices):
                score = scores[label_idx]
                fout.write(f"{node_id} Q0 {label_idx} {rank} {score:.6f} bm25\n")

    print(f"BM25 TREC文件生成完成，共处理{len(query_indices)}个节点")
    return res_path


def generate_negative_samples(data, label_processor, nc_dir):
    """生成负样本（仅存储标签编号，而非完整emb/att）"""
    # 1. 核心数据
    node_label_ids = data.y.squeeze().tolist()  # [3000] 节点的标签编号
    num_nodes = data.num_nodes

    # 2. 构建BM25索引（基于40个标签文本）
    print("构建BM25索引用于负样本生成...")
    tokenized_corpus = [text.lower().split() for text in ALL_LABEL_TEXTS]
    bm25 = BM25Okapi(tokenized_corpus)

    # 3. 初始化负样本存储（核心：仅存储标签编号）
    node_neg_label_ids = []  # [num_nodes, NUM_NEG] 每个节点的负样本标签编号

    # 4. 随机负样本迭代器（从40个标签中采样）
    random_label_ids = ALL_LABEL_IDS.copy()
    random.shuffle(random_label_ids)
    label_iter = iter(random_label_ids)

    # 5. 批量生成负样本
    print(f"为{num_nodes}个节点生成{Config.NUM_NEG}个负样本标签编号...")
    for node_id in tqdm(range(num_nodes)):
        # 当前节点的标签编号
        pos_label_id = node_label_ids[node_id]
        pos_label_ids = {pos_label_id}  # 正样本标签编号

        # 获取节点对应的标签文本
        query_text = FINE_CATEGORY_MAP[pos_label_id]
        tokenized_query = query_text.lower().split()

        # BM25检索负样本标签
        scores = bm25.get_scores(tokenized_query)
        topk_label_indices = np.argsort(-scores)[:Config.BM25_TOPK]

        # 筛选负样本标签（排除正样本）
        neg_label_ids = []
        for label_idx in topk_label_indices:
            if label_idx not in pos_label_ids and label_idx not in neg_label_ids:
                neg_label_ids.append(label_idx)
                if len(neg_label_ids) >= Config.NUM_NEG:
                    break

        # 补充随机负样本
        if Config.MODE == "bm25+rand":
            while len(neg_label_ids) < Config.NUM_NEG:
                try:
                    rand_label_id = next(label_iter)
                except StopIteration:
                    random.shuffle(random_label_ids)
                    label_iter = iter(random_label_ids)
                    rand_label_id = next(label_iter)

                if rand_label_id not in pos_label_ids and rand_label_id not in neg_label_ids:
                    neg_label_ids.append(rand_label_id)

        # 截断/填充（填充-1表示无效标签）
        neg_label_ids = neg_label_ids[:Config.NUM_NEG]
        neg_label_ids += [-1] * (Config.NUM_NEG - len(neg_label_ids))
        node_neg_label_ids.append(neg_label_ids)

    # 6. 保存到数据集（核心：仅存储编号）
    data.node_label_ids = torch.tensor(node_label_ids)  # [3000] 节点的标签编号
    data.node_neg_label_ids = torch.tensor(node_neg_label_ids)  # [3000, NUM_NEG] 负样本标签编号
    data.label_embeddings = label_processor.label_embeddings  # [40, 8, 768] 40个标签的emb（仅一份）
    data.label_attention_masks = label_processor.label_attention_masks  # [40, 8] 40个标签的att（仅一份）

    # 7. 生成node_classification.jsonl（兼容原代码）
    generate_node_classification_jsonl(data, nc_dir)

    return data


def generate_node_classification_jsonl(data, nc_dir):
    """生成节点分类JSONL文件（基于标签编号）"""
    jsonl_path = os.path.join(nc_dir, "node_classification.jsonl")
    print(f"生成节点分类JSONL文件: {jsonl_path}")

    node_label_ids = data.node_label_ids.tolist()
    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for node_id in range(data.num_nodes):
            label_id = node_label_ids[node_id]
            item = {
                "q_text": FINE_CATEGORY_MAP[label_id],
                "q_n_text": "",
                "labels": [str(label_id)]  # 正样本：标签编号
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")


# ===================== 3. 主函数 =====================
def main():
    # 1. 环境初始化
    nc_dir = setup_environment()

    # 2. 加载原始数据集
    print(f"\n加载数据集: {Config.DATA_PATH}")
    data = torch.load(Config.DATA_PATH, map_location="cpu", weights_only=False)
    print(f"原始数据集基本信息: 节点数={data.num_nodes}, y标签形状={data.y.shape}")

    # 3. 初始化标签嵌入处理器（核心：预计算40个标签的emb/att）
    label_processor = LabelEmbeddingProcessor()

    # 4. 生成BM25 TREC文件
    save_bm25_trec_file(data, label_processor, nc_dir)

    # 5. 生成负样本（仅存储标签编号）
    data_optimized = generate_negative_samples(data, label_processor, nc_dir)

    # 6. 保存优化后的数据集
    torch.save(data_optimized, Config.SAVE_DATA_PATH, pickle_protocol=5)
    print(f"\n优化后的数据集已保存到: {Config.SAVE_DATA_PATH}")

    # 7. 验证结果
    print("\n=== 优化结果验证 ===")
    test_data = torch.load(Config.SAVE_DATA_PATH, map_location="cpu", weights_only=False)

    # 核心优化验证
    print(f"40个标签的emb形状: {test_data.label_embeddings.shape} (预期: [40, 8, 768])")
    print(f"节点标签编号形状: {test_data.node_label_ids.shape} (预期: [3000])")
    print(f"节点负样本标签编号形状: {test_data.node_neg_label_ids.shape} (预期: [3000, {Config.NUM_NEG}])")

    # 索引访问示例（使用时通过编号获取emb/att）
    sample_node_id = 0
    sample_label_id = test_data.node_label_ids[sample_node_id].item()
    sample_label_emb = test_data.label_embeddings[sample_label_id]
    sample_label_att = test_data.label_attention_masks[sample_label_id]

    print(f"\n示例访问:")
    print(f"  节点{sample_node_id}的标签编号: {sample_label_id}")
    print(f"  标签文本: {FINE_CATEGORY_MAP[sample_label_id]}")
    print(f"  标签emb形状: {sample_label_emb.shape}")
    print(f"  节点{sample_node_id}的负样本标签编号: {test_data.node_neg_label_ids[sample_node_id].tolist()}")


if __name__ == "__main__":
    main()