import glob
import os
import random
import itertools
from typing import List, Tuple, Dict

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from ..arguments import DataArguments
from ..trainer import DenseTrainer

from IPython import embed


class TrainDataset(Dataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, trainer: DenseTrainer = None, shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(TrainDataset, self).__init__()
        self.data_files = [data_args.train_path] if data_args.train_dir is None else glob.glob(os.path.join(data_args.train_dir, "*.jsonl"))
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.dataset = self.dataset.shuffle(seed=shuffle_seed) if shuffle_seed is not None else self.dataset
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer

    def create_one_example(self, text_encoding: List[int]):
        print("creat one examp")
        item = self.tokenizer.encode_plus(
            text_encoding,
            truncation='only_first',
            max_length=self.data_args.max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return item

    def __len__(self):  # __len__ is required by huggingface trainer
        count = len(self.dataset)
        count=100
        return count

    def process_fn(self, example):
        encoded_query = self.create_one_example(example['q_text'])
        encoded_key = self.create_one_example(example['k_text'])
        encoded_query_n = [self.create_one_example(q_n) if q_n != [] else self.create_one_example([0]) for q_n in example['q_n_text']]
        encoded_key_n = [self.create_one_example(k_n) if k_n != [] else self.create_one_example([0]) for k_n in example['k_n_text']]
        query_n_mask = [1 if q_n != [] else 0 for q_n in example['q_n_text']]
        key_n_mask = [1 if k_n != [] else 0 for k_n in example['k_n_text']]

        return {"query": encoded_query, "key": encoded_key, 'query_n':encoded_query_n, 'key_n':encoded_key_n, 'query_n_mask':query_n_mask, 'key_n_mask':key_n_mask}

    def __getitem__(self, index):
        return self.process_fn(self.dataset[index])


class EvalDataset(TrainDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(EvalDataset, self).__init__(tokenizer, data_args, None, cache_dir=cache_dir)

        self.data_files = [data_args.eval_path]
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.dataset = self.dataset.shuffle(seed=shuffle_seed) if shuffle_seed is not None else self.dataset
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len

    def __getitem__(self, index):

        return self.process_fn(self.dataset[index])


import torch
import random
import glob
import os
from typing import List
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import PreTrainedTokenizer
from torch_geometric.data import Data


# 假设DataArguments和DenseTrainer已在其他文件定义，若未定义可添加占位
class DataArguments:
    pass


class DenseTrainer:
    pass


import torch
import random
import glob
import os
from typing import List
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import PreTrainedTokenizer
from torch_geometric.data import Data


# 占位定义（若已有定义可删除）


import torch
import random
import glob
import os
from typing import List
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import PreTrainedTokenizer
from torch_geometric.data import Data


# 占位定义（若已有定义可删除）
class DataArguments:
    pass


class DenseTrainer:
    pass


class TrainHnDataset(Dataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, trainer: DenseTrainer = None,
                 shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(TrainHnDataset, self).__init__()

        self.data_files = [data_args.train_path] if data_args.train_dir is None else glob.glob(
            os.path.join(data_args.train_dir, "*.jsonl"))
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.dataset = self.dataset.shuffle(seed=shuffle_seed) if shuffle_seed is not None else self.dataset

        # 加载原图数据（包含cemb/cembatt等张量）
        self.graph= torch.load(data_args.graph_path, map_location="cpu")
        self.graph.cemb=self.graph.GCOdinemb
        self.HL = self.graph.HL2
        self.GBATT = self.graph.HL1

        print(self.HL.shape)

        #mport error


        print(f"成功加载原图数据：")
        print(f"  - 节点数: {self.graph.num_nodes}")
        print(f"  - 节点cemb形状: {self.graph.cemb.shape} (3000, 8, 768)")
        print(f"  - 节点cembatt形状: {self.graph.cembatt.shape} (3000, 8)")
        print(f"  - 标签嵌入形状: {self.graph.label_embeddings.shape} (40, 8, 768)")
        print(f"  - 节点负标签ID形状: {self.graph.node_neg_label_ids.shape} (3000, 5)")

        #import error
        #print(self.graph)
        #print(self.graph.label_embeddings)
        #import error

        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.neg_num = data_args.hn_num  # 负样本数量，与原代码一致
        self.trainer = trainer

    def get_node_emb_attn(self, node_ids: List[int]):
        """根据节点索引提取对应的cemb和cembatt"""
        valid_node_ids = [idx for idx in node_ids if 0 <= idx < self.graph.num_nodes]
        if not valid_node_ids:
            return torch.empty(0, 8, 768), torch.empty(0, 8)

        node_embs = self.graph.cemb[valid_node_ids]  # [num_nodes, 8, 768]
        node_attns = self.graph.cembatt[valid_node_ids]  # [num_nodes, 8]
        return node_embs, node_attns

    def get_label_emb_attn(self, label_ids: List[int]):
        """根据标签ID提取对应的label_embeddings和注意力掩码"""
        valid_label_ids = [idx for idx in label_ids if 0 <= idx < self.graph.GCOlabel.shape[0]]
        if not valid_label_ids:
            return torch.empty(0, 8, 768), torch.ones(0, 8)

        label_embs = self.graph.label_embeddings[valid_label_ids]  # [num_labels, 8, 768]
        label_attns = self.graph.label_attention_masks[valid_label_ids]  # [num_labels, 8]
        return label_embs, label_attns

    def get_neg_label_emb_attn(self, node_id: int):
        """
        根据节点ID提取其负样本标签的emb和attn
        新增：自适应调整负样本数量到self.neg_num
        - 多于neg_num：随机选neg_num个
        - 少于neg_num：循环填充
        """
        if node_id < 0 or node_id >= self.graph.num_nodes:
            # 返回符合neg_num维度的空张量
            return torch.empty(0, self.neg_num, 8, 768), torch.empty(0, self.neg_num, 8)

        # 1. 提取原始负标签ID
        raw_neg_label_ids = self.graph.node_neg_label_ids[node_id].tolist()  # [5,] 转为列表
        raw_neg_count = len(raw_neg_label_ids)

        # 2. 自适应调整负样本数量
        if raw_neg_count == 0:
            # 无负样本时，返回全空张量
            neg_label_ids = []
        elif raw_neg_count > self.neg_num:
            # 负样本过多：随机选取neg_num个
            neg_label_ids = random.sample(raw_neg_label_ids, self.neg_num)
        else:
            # 负样本不足：循环填充到neg_num个
            neg_label_ids = []
            while len(neg_label_ids) < self.neg_num:
                neg_label_ids += raw_neg_label_ids
            neg_label_ids = neg_label_ids[:self.neg_num]  # 截断到目标数量

        # 3. 提取调整后负样本的emb和attn
        neg_embs = []
        neg_attns = []
        for neg_id in neg_label_ids:
            emb, attn = self.get_label_emb_attn([neg_id])
            neg_embs.append(emb)
            neg_attns.append(attn)

        # 4. 堆叠为张量（形状：[neg_num, 1, 8, 768] 和 [neg_num, 1, 8]）
        if neg_embs:
            neg_embs = torch.stack(neg_embs)  # [neg_num, 1, 8, 768]
            neg_attns = torch.stack(neg_attns)  # [neg_num, 1, 8]
        else:
            # 无负样本时返回空张量
            neg_embs = torch.empty(0, self.neg_num, 8, 768)
            neg_attns = torch.empty(0, self.neg_num, 8)

        return neg_embs, neg_attns

    def create_one_example(self, node_ids: List[int]):
        """复刻原create_one_example：将节点ID转换为emb（兼容原tokenizer输出格式）"""
        emb, attn = self.get_node_emb_attn(node_ids)
        # 返回与原tokenizer.encode_plus兼容的字典格式
        return {
            "input_ids": emb,  # 核心输入：节点emb
            "attention_mask": attn  # 注意力掩码：节点attn
        }

    def __len__(self):
        return len(self.dataset)

    def process_fn(self, example, epoch, hashed_seed):
        # ======================
        # 1. 处理查询子图 x1
        # ======================
        x1_node_ids = example['x1']
        x1_node_ids=[x1_node_ids[0]]


        x1_emb, x1_attn = self.get_node_emb_attn(x1_node_ids)
        edge1 = torch.empty(2, 0, dtype=torch.long, device="cpu")

        HL_idx = self.HL[x1_node_ids[0]]
        #print(HL_idx)
        #print(HL_idx.shape)
        HL1 = self.graph.cemb[HL_idx][:, 0, :]
        #print(HL1)
        #print(HL1.shape)
        #import error

        HL2=torch.tensor([], device="cpu")

        # ======================
        # 2. 正样本：label_emb, label_attn
        # ======================
        label_ids = example['labels']
        pos_emb, pos_attn = self.get_label_emb_attn(label_ids)

        # ======================
        # 3. 负样本：neg_label_emb, neg_label_attn（已适配neg_num）
        # ======================
        center_node_id = x1_node_ids[0] if x1_node_ids else -1
        neg_embs, neg_attns = self.get_neg_label_emb_attn(center_node_id)

        # ======================
        # 4. 混合：正样本在前，负样本在后
        #    完全复刻你原来的 [1正 + N负] 结构
        # ======================
        x2_emb = [pos_emb]  # 第0位：正样本
        x2_attn = [pos_attn]

        # 把调整后的负样本逐个加入（确保数量=neg_num）
        for i in range(neg_embs.size(0)):
            x2_emb.append(neg_embs[i])
            x2_attn.append(neg_attns[i])

        # 校验长度（和你旧代码完全一样）

        assert len(x2_emb) == 1 + self.neg_num, f"x2_emb长度错误，预期{1 + self.neg_num}，实际{len(x2_emb)}"
        assert len(x2_attn) == 1 + self.neg_num, f"x2_attn长度错误，预期{1 + self.neg_num}，实际{len(x2_attn)}"

        # ======================
        # 5. 关键：每个 label 配一条空边 edge2
        #    图模型需要边结构，所以给空边
        # ======================
        edge2 = []
        for _ in x2_emb:
            empty_edge = torch.empty((2, 0), dtype=torch.long)  # 空边
            edge2.append(empty_edge)

        # ======================
        # 6. 按你要求的范式返回
        # ======================
        #print(x2_emb)
        #print(x2_emb[0].shape)

        #print(HL1.shape)
        #import error


        return {
            "x1_emb": x1_emb,
            "x1_attn": x1_attn,
            "edge1": edge1,

            "x2_emb": x2_emb,  # 混合后的 label emb：[1正 + N负]
            "x2_attn": x2_attn,
            "edge2": edge2,  # 每个 label 对应一条空边

            "HL1": HL1,
            "HL2": HL2,
            "GBATT": self.GBATT

        }

    def __getitem__(self, index):
        try:
            epoch = int(self.trainer.state.epoch) if (self.trainer and self.trainer.state.epoch is not None) else 0
            _hashed_seed = hash(self.trainer.args.seed) if self.trainer else hash(42)
            return self.process_fn(self.dataset[index], epoch, _hashed_seed)
        except Exception as e:
            print(f"处理索引{index}时出错: {str(e)}")
            # 兜底返回空张量，避免训练中断
            empty_emb = torch.empty(0, 8, 768)
            empty_attn = torch.empty(0, 8)
            empty_edge = torch.empty(2, 0, dtype=torch.long)
            return {
                "x1_emb": empty_emb,
                "x1_attn": empty_attn,
                "edge1": empty_edge,
                "x2_emb": [empty_emb] * (1 + self.neg_num),
                "x2_attn": [empty_attn] * (1 + self.neg_num),
                "edge2": [empty_edge] * (1 + self.neg_num),
            }



class EvalHnDataset(TrainHnDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(EvalHnDataset, self).__init__(tokenizer, data_args, None, cache_dir=cache_dir)
                
        self.data_files = [data_args.eval_path]
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.dataset = self.dataset.shuffle(seed=shuffle_seed) if shuffle_seed is not None else self.dataset
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.neg_num = data_args.hn_num

    def __getitem__(self, index):

        return self.process_fn(self.dataset[index], 0, None)


class EvalRerankDataset(Dataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, trainer: DenseTrainer = None, shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(EvalRerankDataset, self).__init__()

        self.data_files = [data_args.eval_path]
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer
        self.pos_rerank_num = data_args.pos_rerank_num
        self.neg_rerank_num = data_args.neg_rerank_num

    def create_one_example(self, text_encoding: List[int]):
        item = self.tokenizer.encode_plus(
            text_encoding,
            truncation='only_first',
            max_length=self.data_args.max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return item
    def create_some_example(self, text_encoding: List[int]):

        item = []
        for i in text_encoding:
            item.append(self.tokenizer.encode_plus(
                i,
                truncation='only_first',
                max_length=self.data_args.max_len,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            ))  # ['input_ids'])

        return item

    def __len__(self):  # __len__ is required by huggingface trainer
        count = len(self.dataset)
        return count

    def process_fn(self, example):
        #print(example)
        #print("这里是eval dataset")
        #return error
        encoded_query = self.create_some_example(example['x1'])
        #print(encoded_query)
        #return error
        #x1={'x':encoded_query,'edge':example['edge1']}
        group_positives = example['positives']
        group_negatives = example['negatives']
        mask_key = {'x2': [101,100,102]}

        if len(group_positives) >= self.pos_rerank_num:
            pos_mask = [1] * self.pos_rerank_num
            group_positives = group_positives[:self.pos_rerank_num]
        else:
            pos_mask = [1] * len(group_positives) + [0] * (self.pos_rerank_num - len(group_positives))
            group_positives = group_positives+[mask_key] * (self.pos_rerank_num - len(group_positives))
        if len(group_negatives) >= self.neg_rerank_num:
            neg_mask = [1] * self.neg_rerank_num
            group_negatives = group_negatives[:self.neg_rerank_num]
        else:
            neg_mask = [1] * len(group_negatives) + [0] * (self.neg_rerank_num - len(group_negatives))
            group_negatives = group_negatives + [mask_key] * (self.neg_rerank_num - len(group_negatives))
        encoded_pos_key = [self.create_one_example(pos_psg['x2']) for pos_psg in group_positives]
        encoded_neg_key = [self.create_one_example(neg_psg['x2']) for neg_psg in group_negatives]
        encoded_keys = encoded_pos_key + encoded_neg_key
        #print(encoded_keys)
        label_mask = pos_mask + neg_mask + [self.pos_rerank_num, self.neg_rerank_num]
        #print(label_mask,"这里是EVAL DATASET LABEL")
        #x2={'x':encoded_keys,'edge':torch.tensor([[],[]]).long()}
        return({'x1':encoded_query,'edge1':example['edge1'],'x2':encoded_keys,'edge2':torch.tensor([[],[]]),'label':label_mask})


    def __getitem__(self, index):
        return self.process_fn(self.dataset[index])


class TrainNCCDataset(Dataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, trainer: DenseTrainer = None, shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(TrainNCCDataset, self).__init__()
        self.data_files = [data_args.train_path] if data_args.train_dir is None else glob.glob(os.path.join(data_args.train_dir, "*.jsonl"))
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.dataset = self.dataset.shuffle(seed=shuffle_seed) if shuffle_seed is not None else self.dataset
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len
        self.trainer = trainer

    def create_one_example(self, text_encoding: List[int]):
        item = []
        for i in text_encoding:
            item.append(self.tokenizer.encode_plus(
            i,
            truncation='only_first',
            max_length=self.data_args.max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        ))#['input_ids'])
        #item = self.tokenizer.encode_plus(
        #    text_encoding,
        #    truncation='only_first',
        #    max_length=self.data_args.max_len,
        #    padding=False,
        #    return_attention_mask=False,
        #    return_token_type_ids=False,
        #)
        #print("item")
        #print(item)
        #print(type(item))
        #import error
        return item



    def __len__(self):  # __len__ is required by huggingface trainer
        count = len(self.dataset)
        return count

    def process_fn(self, example):
        # print("exam")
        # print(example)
        # return error
        encoded_x1 = self.create_one_example(example['x1'])
        #encoded_x2 = self.create_one_example(example['x2'])
        return {"x1": encoded_x1, 'edge1': torch.tensor([example['edge1'][0], example['edge1'][1]]), 'label':example['label']}


    def __getitem__(self, index):
        return self.process_fn(self.dataset[index])


class EvalNCCDataset(TrainNCCDataset):

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, shuffle_seed: int = None, cache_dir: str = None) -> None:
        super(EvalNCCDataset, self).__init__(tokenizer, data_args, None, cache_dir=cache_dir)

        self.data_files = [data_args.eval_path]
        self.dataset = load_dataset("json", data_files=self.data_files, streaming=False, cache_dir=cache_dir)["train"]
        self.dataset = self.dataset.shuffle(seed=shuffle_seed) if shuffle_seed is not None else self.dataset
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.max_len = data_args.max_len

    def __getitem__(self, index):

        return self.process_fn(self.dataset[index])
